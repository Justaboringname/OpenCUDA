"""CUDA 方言垫片(opencuda/layer1_cuda_dialect.py)的测试,分三部分:

1. 翻译规则:每条规则至少一个测试,直接看翻出来的文字。
2. 注释里的 CUDA 写法跑起来:每个 kernel 文件头部「等价的 CUDA 写法」那段代码,抽出来,经第 2 层 compile_cuda()
   翻译、编译,在 GPU 上跑,和同名的手写 MSL kernel 喂同样的输入,逐位比较全部 buffer。对照就从「靠读」变成了
   「跑过」。但它仍然没有被 nvcc 编译过:翻出来的代码是 Metal 编译器编的,只说明两份写法算的是同一件事。
3. 超出子集的写法:报 CudaDialectError,带行号,点名是哪个写法。先测 Metal 自己编得过、意思却变了的几种。
"""
import ast
import functools
import itertools
import operator
import os
import re

import numpy as np
import pytest

from opencuda import layer2_runtime as rt
from opencuda.layer1_cuda_dialect import CudaDialectError, translate

HEAD = translate("")   # 垫片加在开头的三行
UINT = rt.load_module("saxpy.metal").kernel("saxpy").params[0][1]   # 反射里 uint 的类型码(saxpy 的 n)


def msl(cuda):
    """翻译,去掉开头那三行,剩下的和输入逐行对齐。"""
    out = translate(cuda)
    assert out.startswith(HEAD)
    return out[len(HEAD):]


# ================================================================== 1. 翻译规则

SAXPY = """__global__ void saxpy(unsigned int n, float a, const float* x, float* y)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;   // 注释原样留着:__shared__、max、0.1
    if (i < n) y[i] = a * x[i] + y[i];
}"""


def test_kernel_signature():
    """规则 1~4:__global__ → kernel;指针 → device + buffer(i);标量 → constant 引用 + buffer(i);
    用到的内置变量按固定顺序加成 uint3 参数。函数体一个字不改,注释也原样留着。"""
    out = msl(SAXPY).split("\n")
    assert out[0] == ("kernel void saxpy(constant unsigned int& n [[buffer(0)]], constant float& a [[buffer(1)]], "
                      "device const float* x [[buffer(2)]], device float* y [[buffer(3)]], "
                      "uint3 threadIdx [[thread_position_in_threadgroup]], uint3 blockIdx [[threadgroup_position_in_grid]], "
                      "uint3 blockDim [[threads_per_threadgroup]])")
    assert out[1:] == SAXPY.split("\n")[1:]


def test_builtins_only_those_used():
    """gridDim → threadgroups_per_grid;只用到的才声明;没有参数时不加逗号;一个都没用就什么都不加;
    只在 #define 里用到的也算用到。"""
    assert msl("__global__ void f() { gridDim.x; }") == \
        "kernel void f(uint3 gridDim [[threadgroups_per_grid]]) { gridDim.x; }"
    assert msl("__global__ void f(float* y) { y[0] = 1.0f; }") == \
        "kernel void f(device float* y [[buffer(0)]]) { y[0] = 1.0f; }"
    out = msl("#define TID threadIdx.x\n__global__ void f(float* y) { y[TID] = 0.0f; }")
    assert out.split("\n")[1] == ("kernel void f(device float* y [[buffer(0)]], "
                                  "uint3 threadIdx [[thread_position_in_threadgroup]]) { y[TID] = 0.0f; }")


def test_multiline_params_keep_lines_and_comments():
    src = "__global__ void f(const float* x,   // 输入\n                  float* y /* 输出 */)\n{\n}"
    assert msl(src) == ("kernel void f(device const float* x [[buffer(0)]],   // 输入\n"
                        "                  device float* y [[buffer(1)]] /* 输出 */)\n{\n}")


def test_const_scalar_param():
    assert msl("__global__ void f(const int k, int* y) { y[0] = k; }") == \
        "kernel void f(constant const int& k [[buffer(0)]], device int* y [[buffer(1)]]) { y[0] = k; }"


def test_shared_and_syncthreads():
    """规则 5、6:__syncthreads() 换成说明 2 里的严格等价写法,括号里有空格也认。"""
    out = msl("__global__ void f(float* y)\n{\n    __shared__ float s[64];\n    s[0] = y[0];\n"
              "    __syncthreads ( );\n    y[1] = s[0];\n}")
    assert "    threadgroup float s[64];" in out.split("\n")
    assert "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);" in out.split("\n")


def test_device_function():
    """规则 7:__device__ 去掉;指针参数补 device,引用补 thread,按值的标量不动。"""
    src = "__device__ void g(const float* x, unsigned int n, float& m)\n{\n    m = x[n];\n}"
    assert msl(src) == "void g(device const float* x, unsigned int n, thread float& m)\n{\n    m = x[n];\n}"
    assert msl("__device__ float sq(float v) { return v * v; }") == "float sq(float v) { return v * v; }"


def test_pointers_in_bodies_get_device():
    """规则 7:局部指针、强制转换里的指针都补 device;&& 不是引用;乘号不受影响。"""
    out = msl("__global__ void f(float* y, unsigned int n)\n{\n    const float* p = y + n;\n"
              "    float *a = y, *b = (float*)p;\n    if (n > 0 && n < 9) y[0] = p[0] * b[0];\n}")
    lines = out.split("\n")
    assert lines[2] == "    device const float* p = y + n;"
    assert lines[3] == "    device float *a = y, *b = (device float*)p;"
    assert lines[4] == "    if (n > 0 && n < 9) y[0] = p[0] * b[0];"


def test_math_renames():
    """规则 8:六个函数去掉 f;别的带 f 的不改名(powf 交给 Metal 报错)。后加的 sinf、cosf 见下一个测试。"""
    out = msl("__device__ float g(float x) { return expf(x) + logf(x) + sqrtf(x) + fabsf(x)"
              " + fmaxf(x, 0.0f) + fminf(x, 1.0f) + powf(x, 2.0f); }")
    assert out == ("float g(float x) { return exp(x) + log(x) + sqrt(x) + fabs(x)"
                   " + fmax(x, 0.0f) + fmin(x, 1.0f) + powf(x, 2.0f); }")


def test_sin_cos():
    """规则 8 的 sinf、cosf(强化学习的 cartpole.metal 要用,2026-12-03 加的),和另外六个待遇一样:去掉 f;开头的 using
    引入它们;不许拿 sin、cos 当宏名、函数名;tanf 这样没列出的照旧交给 Metal 报错。在 GPU 上跑,和手写 MSL 的
    sin、cos(都是 metal_stdlib 的精确版)逐位相同,包括大的参数和 NaN、±∞。"""
    assert msl("__device__ float g(float x) { return sinf(x) * cosf(x) + tanf(x); }") == \
        "float g(float x) { return sin(x) * cos(x) + tanf(x); }"
    assert "using metal::sin;" in HEAD and "using metal::cos;" in HEAD
    rejects("#define sin(x) x\n", 1, "垫片自己要用")
    rejects("__device__ float cos(int k) { return 0.0f; }", 1, "垫片自己要用")
    body = ("{\n    for (unsigned int i = 0; i < 8; ++i) {\n"
            "        y[8 + i] = sinf(y[i]);\n        y[16 + i] = cosf(y[i]);\n    }\n}")
    cuda = rt.compile_cuda("__global__ void f(float* y)\n" + body, "sin cos")
    hand = rt.compile("#include <metal_stdlib>\nkernel void f(device float* y [[buffer(0)]])\n"
                      + body.replace("sinf", "metal::sin").replace("cosf", "metal::cos"), "sin cos")
    x = np.array([0.5, -2.0, 0.2094395, 100.0, 1e4, np.nan, np.inf, -np.inf], np.float32)
    got, want = (run_one_thread(m, np.concatenate([x, np.zeros(16, np.float32)])) for m in (cuda, hand))
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    x64 = x[:5].astype(np.float64)
    np.testing.assert_allclose(got[np.r_[8:13, 16:21]], np.concatenate([np.sin(x64), np.cos(x64)]), rtol=1e-6, atol=1e-6)
    assert np.isnan(got[np.r_[13:16, 21:24]]).all()   # NaN、±∞ 进去,NaN 出来


def test_define_kept_and_rewritten():
    """规则 9:#define 原样保留,其中的写法照样按规则改。"""
    assert msl("#define TILE 32\n#define SYNC __syncthreads()\n#define BIG \\\n    (TILE * 2)") == \
        ("#define TILE 32\n#define SYNC threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)\n"
         "#define BIG \\\n    (TILE * 2)")


def test_float_literals_with_f_pass():
    src = "__device__ float g() { return 1.0f + .5f + 1e-3f + 2.f + 0x1e5 + 7 + 1.5F + 0x1p-3f; }"
    assert msl(src) == src.replace("__device__ ", "")


def test_builtins_in_continued_define():
    """#define 的续行里用到的内置变量也算用到。"""
    out = msl("#define IDX \\\n    (blockIdx.x * blockDim.x + threadIdx.x)\n__global__ void f(float* y) { y[IDX] = 1.0f; }")
    assert out.split("\n")[2] == ("kernel void f(device float* y [[buffer(0)]], uint3 threadIdx [[thread_position_in_threadgroup]], "
                                  "uint3 blockIdx [[threadgroup_position_in_grid]], uint3 blockDim [[threads_per_threadgroup]])"
                                  " { y[IDX] = 1.0f; }")


def run_one_thread(module, values):
    """1 个线程跑 kernel f(float* y),返回跑完的 y。"""
    y = rt.to_device(np.array(values, np.float32))
    module.kernel("f").launch(1, 1, y)
    return rt.to_host(y, np.float32, len(values))


def test_user_function_named_like_an_msl_one():
    """翻出来的代码只用 using 引入规则 6、8 要的几个 metal 名字。CUDA 没有 sign,这里调的是用户自己的 sign(int):
    0.5 先截成 0,得 -10。要是写 using namespace metal,MSL 的 sign(float) 和它一起参加重载决议,参数不用转换,
    胜出,悄悄得 1(本机实测)。"""
    src = ("__device__ float sign(int v)\n{\n    return v > 0 ? 10.0f : -10.0f;\n}\n"
           "__global__ void f(float* y)\n{\n    y[0] = sign(y[1]);\n}")
    assert run_one_thread(rt.compile_cuda(src, "sign"), [0.0, 0.5])[0] == -10.0


def test_only_rule_8_math_functions():
    """数学函数只引入规则 8 的八个,别的 Metal 报 undeclared identifier,不会悄悄换成 MSL 的同名函数。"""
    with pytest.raises(rt.CompileError, match="undeclared identifier 'floor'"):
        rt.compile_cuda("__global__ void f(float* y)\n{\n    y[0] = floor(y[0]);\n}", "floor")


def test_metal_errors_use_cuda_line_numbers():
    """#line 1:翻出来的 MSL 编不过时(这里是没改名的 powf),Metal 报的行号就是 CUDA 源码的行号。"""
    src = "__global__ void f(float* y)\n{\n    y[0] = powf(y[0], 2.0f);\n}"
    with pytest.raises(rt.CompileError, match=r"program_source:3:\d+: error: use of undeclared identifier 'powf'"):
        rt.compile_cuda(src, "powf")


def test_compile_cuda_kernel_by_plain_name():
    """compile_cuda 翻译再编译;kernel 按原名取(NVRTC 要 extern "C" 或 nvrtcGetLoweredName),
    反射出来的参数名、类型、读写和手写的 saxpy.metal 一样。"""
    kernel = rt.compile_cuda(SAXPY, "saxpy").kernel("saxpy")
    assert kernel.params == rt.load_module("saxpy.metal").kernel("saxpy").params


# ================================================================== 2. 注释里的 CUDA 写法跑起来

KERNEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "opencuda", "layer1_kernels")
MARKER = "等价的 CUDA 写法"

# 抽不出来、或本来就只是示意的,写明原因。下面的 test_every_file_runs_or_is_skipped 断言表外的文件全都跑了。
SKIPPED = {
    "matmul_simdgroup.metal": "头部只有「最接近的」CUDA 写法(nvcuda::wmma),是 half 输入,和本文件的 float 运算数值上"
                              "本来就不等价;#include <mma.h> 和 wmma 也不在子集里(见 test_wmma_sketch_is_rejected)",
    "matmul_mpp.metal": "头部只有 cuBLASDx 的示意,只拼了描述 GEMM 的运算符,不是完整的 kernel;"
                        "float_to_half 的 CUDA 写法只有一行表达式 y[i] = __float2half(x[i]),也不是完整的 kernel",
    "half.metal": "混合精度的矩阵乘用 Metal 4 的 matmul2d 和 half 类型,CUDA 一侧没有对应的 kernel 写法(主机端的对应物"
                  "cublasGemmStridedBatchedEx 写在 layer3_half.matmul 里);同文件的 scale、linear_grad、float_to_half_x4 和只写 half 的"
                  "softmax、LayerNorm,以及第 7 版只存 half 的那几个(column_sum_h16*、linear_grad_relu16*、*_relu16_h16only、"
                  "*_y16、attention_tn_h16only)只在各自那一节的注释里写了 CUDA(用到 __half,不在子集里),没有逐位对过,"
                  "对拍在 tests/test_half.py",
    "adamw_multi.metal": "一次更新好几个参数的 AdamW:收一个按值传的结构体(装着每个参数的起点、偏差修正)和 7 组指针,方言子集"
                         "不收结构体参数,按参数造输入的测试也造不出合法的起点表;CUDA 一侧只在注释里说了写法,没有逐位对过,"
                         "和 adamw 逐位比的对拍在 tests/test_transformer.py",
}
# 片段里没有自己那条 <<<>>> 的 kernel,沿用同一文件里哪个 kernel 的发射参数(它们管的元素个数相同)
BORROWED_LAUNCH = {"mul": "add", "relu": "add", "relu_backward": "add", "fill": "add",
                   "softmax_xent_backward": "softmax_xent_forward",
                   "causal_softmax_backward": "causal_softmax_forward", "layernorm_backward": "layernorm_forward",
                   "greedy_actions": "sample_actions", "discounted_returns": "sample_actions",   # 强化学习
                   "weighted_xent_backward": "weighted_xent_forward"}
# 每个 kernel 试几组尺寸,都不整除各自的 block
N1 = [{"n": 1}, {"n": 1000}, {"n": 70001}]
RC = [{"rows": 37, "cols": 10}, {"rows": 300, "cols": 129}]
XENT = [{"rows": 37, "classes": 10}, {"rows": 300, "classes": 129}]
MNK = [{"M": 100, "N": 37, "K": 129}, {"M": 65, "N": 130, "K": 33}]
SIZES = dict.fromkeys(["saxpy", "add", "mul", "relu", "relu_backward", "fill", "reduce_sum"], N1)
SIZES.update(add_bias=RC, column_sum=RC + [{"rows": 1000, "cols": 3}], transpose=RC,
             softmax_xent_forward=XENT, softmax_xent_backward=XENT)
SIZES.update(dict.fromkeys(["matmul_uncoalesced", "matmul_naive", "matmul_smem", "matmul_reg1d", "matmul_reg2d"], MNK))
# GPT 的 kernel:bmm 的步长也是 uint 参数,也从这里取,一组不转置 A、转置 B,一组反过来;尺寸之积定了 buffer 长度,所以取小的
SIZES.update(dict.fromkeys(["causal_softmax_forward", "causal_softmax_backward", "layernorm_forward",
                            "layernorm_backward"], RC), adamw=N1,
             permute0213=[{"n0": 2, "n1": 7, "n2": 3, "n3": 5}, {"n0": 3, "n1": 64, "n2": 4, "n3": 33}],
             bmm=[{"batch": 3, "M": 13, "N": 7, "K": 9, "rs_a": 9, "cs_a": 1, "rs_b": 1, "cs_b": 9},
                  {"batch": 2, "M": 17, "N": 5, "K": 6, "rs_a": 1, "cs_a": 17, "rs_b": 5, "cs_b": 1}])
# 强化学习的 kernel:t 是第几步,要小于 steps;[n, steps] 的表和 [n, classes] 的 logits 都不超过尺寸之积
STEPS = [{"n": 37, "classes": 3, "steps": 10, "t": 9}, {"n": 300, "classes": 7, "steps": 5, "t": 1}]
SIZES.update(sample_actions=STEPS, greedy_actions=STEPS, weighted_xent_forward=XENT, weighted_xent_backward=XENT,
             **dict.fromkeys(["discounted_returns", "center_returns"], [{"n": 37, "steps": 10}, {"n": 300, "steps": 129}]))
# cartpole_step 的 actions 是 uint 指针,make_inputs 按 classes 造:取 2,即 0、1 两种动作,第 5、7 格放越界的 2 和
# 2^32 - 1(只有 1 往右推)。t 选得让这两格正好在第 t 列(5 = 0·7 + 5,7 = 1·5 + 2),不然 kernel 读不到它们。
# obs 要 4·n·steps 个元素,所以 t·classes ≥ 4
SIZES.update(cartpole_step=[{"n": 37, "steps": 7, "t": 5, "classes": 2}, {"n": 1000, "steps": 5, "t": 2, "classes": 2}])
FLOATS = {"a": np.float32(1.75), "value": np.float32(1.5), "scale": np.float32(0.125),   # float 标量按参数名取值
          "lr": np.float32(0.01), "beta1": np.float32(0.9), "beta2": np.float32(0.999), "eps": np.float32(1e-8),
          "weight_decay": np.float32(0.01), "bc1": np.float32(0.19), "bc2": np.float32(0.002),
          "discount": np.float32(0.9)}
WITH_SPECIALS = {"relu", "relu_backward", "softmax_xent_forward", "softmax_xent_backward",
                 "sample_actions", "weighted_xent_forward", "weighted_xent_backward"}   # 输入里掺 NaN 和 0


def cuda_snippet(filename, marker=MARKER):
    """文件头部注释(开头连续的 // 行)里 marker 那一行后面的代码,去掉每行的 '//   ' 前缀;找不到返回 None。
    代码行是 '//' 后面至少三个空格的行,中间的空 '//' 行照留,碰到正文(// 后面只有一个空格)就结束。"""
    with open(os.path.join(KERNEL_DIR, filename), encoding="utf-8") as f:
        header = list(itertools.takewhile(lambda line: line.startswith("//"), f.read().split("\n")))
    start = next((i for i, line in enumerate(header) if marker in line), None)
    if start is None:
        return None
    code = []
    for line in header[start + 1:]:
        if line.startswith("//   ") or line.rstrip() == "//":
            code.append(line[5:])
        elif code:
            break
    return "\n".join(code).strip("\n")


def device_part(snippet):
    """去掉主机端的行(dim3 声明、<<<>>> 发射),剩下的交给垫片。"""
    return "\n".join(line for line in snippet.split("\n") if "<<<" not in line and not line.lstrip().startswith("dim3 "))


SNIPPETS = {f: cuda_snippet(f) for f in sorted(os.listdir(KERNEL_DIR)) if f.endswith(".metal")}
KERNELS = [(f, k) for f, src in SNIPPETS.items() if src for k in re.findall(r"__global__\s+void\s+(\w+)", src)]


def c_eval(node, names):
    """按 C 的无符号整数算法求 <<<>>> 里的表达式(/ 已换成 //):只认整数、名字、+ - * / 和 dim3(...)。"""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.BinOp):
        ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}
        return ops[type(node.op)](c_eval(node.left, names), c_eval(node.right, names))
    if isinstance(node, ast.Call) and node.func.id == "dim3":
        return tuple(c_eval(arg, names) for arg in node.args)
    raise ValueError(f"看不懂 {ast.dump(node)}")


def launch_line(filename, kernel):
    """(grid 的写法, block 的写法):kernel<<<grid, block>>> 那一行,没有就按 BORROWED_LAUNCH 借。
    两者之间的逗号可能在 dim3(...) 里面,所以借 Python 的语法分析按顶层逗号拆。"""
    text = "(" + dict(re.findall(r"(\w+)<<<(.*?)>>>", SNIPPETS[filename]))[BORROWED_LAUNCH.get(kernel, kernel)] + ")"
    grid, block = ast.parse(text, mode="eval").body.elts
    return ast.get_source_segment(text, grid), ast.get_source_segment(text, block)


def c_int(text, names):
    """C 的无符号整数表达式求值:/ 是整除。"""
    return c_eval(ast.parse(text.replace("/", "//"), mode="eval").body, names)


def one_d_work(filename, kernel):
    """一维 kernel 的写法是 <<<(X + 255) / 256, 256>>>,返回 X;别的写法返回 None。"""
    grid, block = launch_line(filename, kernel)
    m = re.fullmatch(r"\((.+) \+ (\d+)\) / (\d+)", grid)
    return m.group(1) if m and m.group(3) == block and int(m.group(2)) == int(block) - 1 else None


def launch_config(filename, kernel, sizes, block=None):
    """片段里写的 grid、block,按尺寸求值。block 不为 None 时(一维 kernel 换个 block 再跑),grid 按它重算。"""
    names = dict(sizes)
    for var, args in re.findall(r"dim3\s+(\w+)\((.*)\);", SNIPPETS[filename]):
        names[var] = c_int(f"dim3({args})", names)
    grid, own_block = launch_line(filename, kernel)
    if block is None:
        return c_int(grid, names), c_int(own_block, names)
    work = c_int(one_d_work(filename, kernel), names)
    return (work + block - 1) // block, block


@functools.lru_cache(maxsize=None)
def cuda_module(filename):
    return rt.compile_cuda(device_part(SNIPPETS[filename]), f"{filename} 头部的 CUDA 写法")


def pointers(source, kernel):
    """source 里 kernel 参数表中指针参数的名字。反射分不出 constant float& 和 device const float*,只能看源码。"""
    params = re.search(rf"\bvoid\s+{kernel}\s*\((.*?)\)\s*\{{", re.sub(r"//.*", "", source), re.S).group(1)
    return [re.sub(r"\[\[.*?\]\]", "", p).split()[-1].lstrip("*") for p in params.split(",") if "*" in p]


def make_inputs(params, pointer_names, sizes, specials, seed):
    """按参数造输入:指针参数给数组,标量按名字从 sizes、FLOATS 里取。每块 buffer 都开「尺寸之积 + 1024」个元素,
    不管 kernel 实际用多少,输出也先填满随机数:两边谁写出了界、少写了、多写了,整块比较时都对不上。
    uint 指针(交叉熵的 labels,强化学习的 actions)都这样造:填 [0, classes),第 5、7 格放两个越界的,走 NaN 那条路。"""
    rng = np.random.default_rng(seed)
    length = int(np.prod(list(sizes.values()))) + 1024
    host = []
    for name, dtype, _ in params:
        if name not in pointer_names:
            host.append(np.uint32(sizes[name]) if dtype == UINT else FLOATS[name])
        elif dtype == UINT:
            labels = rng.integers(0, sizes["classes"], length).astype(np.uint32)
            labels[[5, 7]] = [sizes["classes"], 2**32 - 1]
            host.append(labels)
        else:
            x = rng.uniform(-1.0, 1.0, length).astype(np.float32)
            if specials:   # 各块 buffer 错开位置:x 和 dy 的 0 落在同一处,dx 怎么算都是 0,差别就被盖住了
                x[len(host)::97], x[len(host) + 1::89] = np.nan, 0.0
            host.append(x)
    return host


def run(kernel, host, grid, block):
    args = [rt.to_device(h) if isinstance(h, np.ndarray) else h for h in host]
    kernel.launch(grid, block, *args)
    return [rt.to_host(a, h.dtype, h.size).view(np.uint32) for a, h in zip(args, host) if isinstance(h, np.ndarray)]


RUNS = [pytest.param(f, k, s, b, id=f"{k}-{'-'.join(map(str, s.values()))}-block{b or '同注释'}")
        for f, k in KERNELS for s in SIZES.get(k, []) for b in [None] + ([96] if one_d_work(f, k) else [])]


@pytest.mark.parametrize("filename,name,sizes,block", RUNS)
def test_cuda_comment_matches_msl(filename, name, sizes, block):
    """注释里的 CUDA 写法翻译后和手写的 MSL kernel:参数(名字、类型、读写)一样;同样的输入、同样的 grid、block,
    跑完全部 buffer 逐位相同。两边的浮点运算一条对一条、顺序相同,所以要求逐位相等,不给容差。
    block 是 None 时用注释里 <<<>>> 写的;一维 kernel 再用 block = 96(不是 2 的幂)跑一遍。"""
    cuda, metal = cuda_module(filename).kernel(name), rt.load_module(filename).kernel(name)
    assert cuda.params == metal.params, f"{name}:注释里的参数表和 .metal 不一致"
    with open(os.path.join(KERNEL_DIR, filename), encoding="utf-8") as f:
        pointer_names = pointers(SNIPPETS[filename], name)
        assert pointer_names == pointers(f.read(), name), f"{name}:哪些参数是指针,注释和 .metal 不一致"
    as_written = block is None
    grid, block = launch_config(filename, name, sizes, block)
    host = make_inputs(metal.params, pointer_names, sizes, name in WITH_SPECIALS, seed=0)
    got, want = run(cuda, host, grid, block), run(metal, host, grid, block)
    for (pname, _, _), g, w in zip([p for p, h in zip(metal.params, host) if isinstance(h, np.ndarray)], got, want):
        np.testing.assert_array_equal(g, w, err_msg=f"{name} 的 {pname}:注释里的 CUDA 写法和 MSL 算得不一样")
    if as_written:
        check_launch(name, cuda, host, grid, block, got, sizes)


def check_launch(name, kernel, host, grid, block, got, sizes):
    """注释里 <<<>>> 写的 grid、block 本身对不对。上面两边用的是同一组发射参数,它写错了两边一起错,比不出来,所以另找参照:
    * grid 够不够大:每一维多发一个 block,多出来的线程应该什么都不做,结果逐位不变。
    * reduce_sum 的 grid 就是部分和的个数,多发会多写,改成和 numpy 比每个部分和。
    * 矩阵乘的 block 必须和 kernel 里的分块常量一致,写错了只会漏算、不报错:和 numpy 比 C。"""
    arrays = [h for h in host if isinstance(h, np.ndarray)]
    if name == "reduce_sum":
        n = sizes["n"]
        want = np.add.reduceat(arrays[0][:n].astype(np.float64), np.arange(0, n, block))
        np.testing.assert_allclose(got[1].view(np.float32)[:grid], want, rtol=1e-5, atol=1e-5)
        return
    bigger = tuple(g + 1 for g in grid) if isinstance(grid, tuple) else grid + 1
    for g, b in zip(got, run(kernel, host, bigger, block)):
        np.testing.assert_array_equal(g, b, err_msg=f"{name}:grid 每维多一个 block 结果就变了,注释里的 grid 不够大")
    if name.startswith("matmul_"):
        M, N, K = sizes["M"], sizes["N"], sizes["K"]
        A, B = arrays[0][:M * K].reshape(M, K), arrays[1][:K * N].reshape(K, N)
        with np.errstate(all="ignore"):   # 本机 numpy 的 Accelerate matmul 会报假的浮点警告,见 test_kernels
            want = A.astype(np.float64) @ B.astype(np.float64)
        np.testing.assert_allclose(got[2].view(np.float32)[:M * N].reshape(M, N), want,
                                   rtol=1e-5, atol=1e-5 * np.sqrt(K), err_msg=f"{name}:注释里的 block 和分块常量对不上?")


def test_every_file_runs_or_is_skipped():
    """跳过表以外的文件全都抽出了 CUDA 写法;每个文件里手写的 kernel 在注释里都有同名的 CUDA 写法,
    每个都有尺寸表,也都有发射参数(自己的,或者从同文件借的)。以后新加 kernel 而漏了对照,这里会失败。"""
    assert set(SKIPPED) <= set(SNIPPETS)
    for filename, src in SNIPPETS.items():
        assert (src is None) == (filename in SKIPPED), f"{filename}:要么头部有「{MARKER}」,要么写进跳过表"
        if src is not None:
            with open(os.path.join(KERNEL_DIR, filename), encoding="utf-8") as f:
                handwritten = set(re.findall(r"^kernel\s+void\s+(\w+)", f.read(), re.M))
            assert set(re.findall(r"__global__\s+void\s+(\w+)", src)) == handwritten, filename
    names = [k for _, k in KERNELS]
    assert set(SIZES) == set(names) and len(names) == len(set(names))
    for filename, name in KERNELS:
        own = re.search(rf"\b{name}<<<", SNIPPETS[filename]) is not None
        assert own != (name in BORROWED_LAUNCH), f"{name}:要么有自己的 <<<>>>,要么写进 BORROWED_LAUNCH"
        if not own:
            assert re.search(rf"\b{BORROWED_LAUNCH[name]}<<<", SNIPPETS[filename]), name
    assert len(RUNS) >= 2 * len(names)


def test_one_d_kernels_also_run_with_block_96():
    """哪些 kernel 认作一维、会多跑一遍 block = 96,钉住:分块的矩阵乘和二维的 transpose 不在内。"""
    assert {k for f, k in KERNELS if one_d_work(f, k)} == {
        "saxpy", "add", "mul", "relu", "relu_backward", "fill", "add_bias", "column_sum", "reduce_sum",
        "softmax_xent_forward", "softmax_xent_backward",
        "permute0213", "causal_softmax_forward", "causal_softmax_backward", "layernorm_forward",
        "layernorm_backward", "adamw",   # GPT
        "sample_actions", "greedy_actions", "discounted_returns", "center_returns",
        "weighted_xent_forward", "weighted_xent_backward", "cartpole_step"}   # 强化学习


def test_launch_lines_parse():
    """发射参数照 C 的整数除法算:(n + 255) / 256 在 n = 1000 时是 4,不是 4.9;dim3 声明也能解析。"""
    assert launch_config("saxpy.metal", "saxpy", {"n": 1000}) == (4, 256)
    assert launch_config("matmul_naive.metal", "matmul_naive", {"M": 100, "N": 37, "K": 1}) == ((3, 7), (16, 16))
    assert launch_config("matmul_uncoalesced.metal", "matmul_uncoalesced", {"M": 100, "N": 37, "K": 1}) == \
        ((4, 2), (32, 32))
    assert launch_config("elementwise.metal", "relu", {"n": 1000}, block=96) == (11, 96)


def test_wmma_sketch_is_rejected():
    """跳过表里的 wmma 示意确实翻译不了,而且报在第一个不支持的地方。哪天垫片支持了它,这里会提醒更新跳过表。"""
    with pytest.raises(CudaDialectError, match="#define") as info:
        translate(cuda_snippet("matmul_simdgroup.metal", "最接近的 CUDA 写法"))
    assert info.value.line == 1 and "#include <mma.h>" in str(info.value)


# ================================================================== 3. 超出子集

def rejects(src, line, *words):
    with pytest.raises(CudaDialectError) as info:
        translate(src)
    assert info.value.line == line, str(info.value)
    for word in words:
        assert word in str(info.value), str(info.value)
    return str(info.value)


KERNEL_OPEN = "__global__ void f(float* y, unsigned int n)\n{\n"


def test_rejects_double_literal():
    """Metal 编得过、意思变了:0.1 在 CUDA 里是 double。本机实测 MSL 把它当 float 编过去,不报错。
    十六进制的也一样:0x1.999999999999ap-4 就是 double 的 0.1。"""
    rejects(KERNEL_OPEN + "    y[0] = y[0] * 0.1;\n}", 3, "0.1", "double", "0.1f")
    rejects(KERNEL_OPEN + "    y[0] = 1e-3 + y[1];\n}", 3, "1e-3")
    rejects("#define EPS 2.\n", 1, "2.")
    rejects(KERNEL_OPEN + "    y[0] = y[0] * 0x1.999999999999ap-4;\n}", 3, "0x1.999999999999ap-4f")
    rejects(KERNEL_OPEN + "    y[0] = 0X1P-3;\n}", 3, "0X1P-3f")


@pytest.mark.parametrize("src,line,word", [
    # 拼接:垫片按词检查,## 和二合字母 %:%: 能在检查之后拼出 max、0.1 这样的词(本机实测都能编过)
    ("#define CAT(a, b) a##b\n" + KERNEL_OPEN + "    y[0] = CAT(ma, x)(y[0], 1.0f);\n}", 1, "拼出"),
    ("#define L(a, b) a##.##b\n" + KERNEL_OPEN + "    y[0] = y[0] * L(0, 1);\n}", 1, "拼出"),
    ("#define S(a) #a\n", 1, "拼出"),
    ("#define CAT(a, b) a%:%:b\n", 1, "拼出"),
    ("%:define TWO 2.0f\n", 1, "拼出"),
    # 续行:C/C++ 先拼行再分词,ma\ 换行 x 就是 max;\ 后面有空格时 clang 照样拼
    (KERNEL_OPEN + "    y[0] = ma\\\nx(y[0], 1.0f);\n}", 3, "续行"),
    (KERNEL_OPEN + "    y[0] = ma\\  \nx(y[0], 1.0f);\n}", 3, "续行"),
    (KERNEL_OPEN + "    y[0] = y[0] * 1\\\ne-1;\n}", 3, "续行"),
    ("#define M ma\\\nx\n", 1, "续行"),
    # 注释里行尾的 \:*\ 换行 / 就是 */,注释在这里就结束了,垫片却会一直空到下一个 */,把 0.1 藏起来
    (KERNEL_OPEN + "    y[0] = 1.0f; /* note *\\\n/ y[0] = y[0] * 0.1;\n    /* end */\n}", 3, "先拼行"),
    (KERNEL_OPEN + "    y[0] = 1.0f; // c \\\n    y[0] = 2.0f;\n}", 3, "先拼行"),
    # 三连符:Metal 编译器替换(见 test_metal_applies_trigraphs),CUDA 不支持
    (KERNEL_OPEN + "    y[0] = 1.0f; // why??/\n    y[0] = 2.0f;\n}", 3, "三连符"),
    (KERNEL_OPEN + "    y[0] = 1.0f; // what??!\n}", 3, "三连符"),
])
def test_rejects_what_the_checks_could_miss(src, line, word):
    """报错里要有这几个字,它们只出现在说明里,不在源码那一行里。"""
    rejects(src, line, word)


def test_metal_applies_trigraphs():
    """拒绝三连符的原因,绕过垫片直接交给 Metal:注释末尾的 ??/ 被换成 \\,下一行接进注释,y[0] 停在 1。
    CUDA 不支持三连符(编程指南 C++ Language Support:"Trigraphs are not supported on any platform"),
    下一行照常执行,得 2。"""
    module = rt.compile("#include <metal_stdlib>\nkernel void f(device float* y [[buffer(0)]])\n"
                        "{\n    y[0] = 1.0f; // ??/\n    y[0] = 2.0f;\n}", "trigraph")
    assert run_one_thread(module, [0.0])[0] == 1.0


def test_rejects_max_min_volatile():
    """Metal 编得过、意思变了:max/min 对 NaN 的规定不同;volatile 多半配合依赖 warp 隐式同步的写法。"""
    rejects(KERNEL_OPEN + "    y[0] = max(y[0], 0.0f);\n}", 3, "max", "fmaxf")
    rejects(KERNEL_OPEN + "    y[0] = min(y[0], 0.0f);\n}", 3, "min", "fminf")
    rejects(KERNEL_OPEN + "    volatile __shared__ float s[32];\n}", 3, "volatile")


def test_rejects_sizeof_and_assert():
    """Metal 编得过、意思变了:CUDA 的 uint3 是三个 unsigned 的结构,12 字节(编程指南向量类型对齐表);
    MSL 的 uint3 占 16 字节,本机 sizeof(threadIdx) 得 16。assert 在本机 Metal 上是空操作,CUDA 里失败会中止 kernel。"""
    rejects(KERNEL_OPEN + "    y[0] = sizeof(threadIdx);\n}", 3, "sizeof", "12")
    rejects(KERNEL_OPEN + "    y[0] = alignof(float);\n}", 3, "alignof", "16")
    rejects(KERNEL_OPEN + "    assert(n > 0);\n}", 3, "空操作")


def test_rejects_confusing_names():
    rejects(KERNEL_OPEN + "    y[0] = warpSize;\n}", 3, "warpSize")
    rejects(KERNEL_OPEN + "    float half = y[0];\n}", 3, "half", "类型名")
    rejects("__global__ void f(float* thread)\n{\n}", 1, "thread", "MSL 的关键字")
    rejects(KERNEL_OPEN + "    float vertex = y[0];\n}", 3, "vertex", "MSL 的关键字")


@pytest.mark.parametrize("src,line,word", [
    (KERNEL_OPEN + "    double d = y[0];\n}", 3, "double"),
    (KERNEL_OPEN + '    printf("%f", y[0]);\n}', 3, "printf"),
    (KERNEL_OPEN + "    y[0] = '0';\n}", 3, "字符串"),
    ('extern "C" __global__ void f() {}', 1, '按原名找 kernel'),
    ("template <typename T>\n__global__ void f(T* y) {}", 1, "template"),
    ("struct P { float x; };", 1, "struct"),
    ("class P {};", 1, "class"),
    ("using namespace nvcuda;", 1, "using"),
    ("#include <cuda_fp16.h>\n", 1, "#define"),
    ("#pragma unroll\n", 1, "#define"),
    (KERNEL_OPEN + "    #pragma unroll\n    for (unsigned int i = 0; i < 4; ++i) y[i] = 0.0f;\n}", 3, "#define"),
    ('#include "helpers.h"\n', 1, "#define"),
    ("__global__ void f(float* __restrict__ y) {}", 1, "__restrict__"),
    ("__constant__ float c[4];", 1, "__constant__"),
    ("__global__ void __launch_bounds__(256) f() {}", 1, "__launch_bounds__"),
    (KERNEL_OPEN + "    y[0] = __shfl_down_sync(0xffffffff, y[0], 1);\n}", 3, "__shfl_down_sync"),
    (KERNEL_OPEN + "    extern __shared__ float s[];\n}", 3, "extern"),
    ("__global__ void f(float* y) {}\nvoid host() { f<<<1, 32>>>(0); }", 2, "<<<"),
])
def test_rejects_outside_subset(src, line, word):
    rejects(src, line, word)


@pytest.mark.parametrize("src,line,words", [
    ("__device__ float g(float* y)\n{\n    __shared__ float s[4];\n    return s[0];\n}", 3, ["__device__", "__shared__"]),
    ("__device__ unsigned int tid()\n{\n    return threadIdx.x;\n}", 3, ["__device__", "threadIdx", "参数"]),
    ("__global__ void f(float& y) {}", 1, ["引用"]),
    ("__global__ void f(float4 v) {}", 1, ["float4"]),
    ("__global__ void f(size_t n) {}", 1, ["size_t"]),
    ("__global__ int f() { return 0; }", 1, ["int", "void"]),
    ("__device__ float* g(float* p) { return p; }", 1, ["顶层"]),
    ("int counter;", 1, ["顶层"]),
    ("float\nhost(float x) { return x; }", 1, ["顶层"]),
    ("__device__ float g(float x);", 1, ["没有函数体"]),
    ("__global__ void f(float* y)\n{\n    if (y) {\n}", 2, ["没有配对"]),
    ("__global__ void f(float* y) {}\n/* 没写完的注释", 2, ["/*"]),
    # 译文里垫片自己要用的名字:CUDA 里 #define log(msg) 碰不到 logf,译成 log 之后就被它换掉了
    ("#define log(msg)\n" + KERNEL_OPEN + "    y[0] = logf(y[0]);\n}", 1, ["垫片自己要用"]),
    ("__device__ float log(int level) { return 0.0f; }", 1, ["垫片自己要用"]),
    ("#define thread_position_in_threadgroup threadgroup_position_in_grid\n", 1, ["垫片自己要用"]),
])
def test_rejects_structure(src, line, words):
    rejects(src, line, *words)


def test_reports_the_earliest_problem():
    """不管是哪一步查出来的,报最靠前的那一个。"""
    rejects(KERNEL_OPEN + "    y[0] = 0.5;\n    y[1] = max(y[1], 0.0f);\n}\nint stray;", 3, "0.5")
    rejects("int stray;\n" + KERNEL_OPEN + "    y[0] = 0.5;\n}", 1, "顶层")


def test_error_type_and_line_attribute():
    with pytest.raises(ValueError) as info:   # CudaDialectError 是 ValueError
        translate("__global__ void f()\n{\n\n    double x;\n}")
    assert isinstance(info.value, CudaDialectError) and info.value.line == 4
    assert str(info.value).startswith("第 4 行:") and str(info.value).endswith("double x;")


def test_output_lines_align_with_input():
    """每个抽出来的 CUDA 片段翻译后行数不变,第 k 行对第 k 行(Metal 报错的行号能对上靠的就是这个)。"""
    for filename, src in SNIPPETS.items():
        if src:
            assert msl(device_part(src)).count("\n") == device_part(src).count("\n"), filename
