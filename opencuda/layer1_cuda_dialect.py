r"""第 1 层:CUDA 方言垫片。把一小块 CUDA C++ 子集翻成 MSL,由第 2 层 compile_cuda() 编译运行。

它不是兼容层(让 CUDA 程序跑在 Mac 上,CuMetal、mvcc 已经在做)。它只说明两件事:CUDA kernel 和
MSL kernel 写法上的差距很薄;差距就在下面这几处。每条规则后面的「表:…」指 layer1_kernels/README.md
对照表里的那一行。翻出来的代码由 Metal 编译器按 MSL 的语义编、在 Apple GPU 上跑,不是 nvcc 编的。

做法:先把注释换成等长的空格,在这份副本上找要改的地方,再把改动按位置落回原文。所以注释、空格、
换行都原样保留,只改非改不可的字,输出和输入逐行对齐。开头加三行:#include;用 using 只引入规则 6、8 要的
几个 metal 名字;#line 1,让 Metal 编译器报错时用的行号就是 CUDA 源码的行号。不写 using namespace metal:
那样 MSL 标准库里 CUDA 没有的函数(sign、clamp……)会和用户写的同名 __device__ 函数一起参加重载决议,
参数类型更贴近的那个胜出,意思悄悄变掉。

翻译规则:
1. __global__ void f(...) → kernel void f(...)。(表:__global__)
2. kernel 的指针参数 const float* x → device const float* x [[buffer(i)]]。(表:float* p)
3. kernel 的标量参数 unsigned int n → constant unsigned int& n [[buffer(i)]]。i 按参数顺序从 0 编,
   对上第 2 层 launch 的第 i 个参数。(表:按值传的标量参数)
4. 函数体(含 #define)用到 threadIdx、blockIdx、blockDim、gridDim 里的哪个,就在参数表末尾加一个同名的
   uint3 参数,属性依次是 thread_position_in_threadgroup、threadgroup_position_in_grid、
   threads_per_threadgroup、threadgroups_per_grid。CUDA 里它们本来就是三个 unsigned int 的 uint3 / dim3,
   所以 threadIdx.x 一个字不用改;都是 uint3,也满足说明 3 的「位置类属性同维」。blockDim 严格对应的是
   dispatch_threads_per_threadgroup,第 2 层只用 dispatchThreadgroups,两者相等(说明 1)。(表:threadIdx 等四行)
5. __shared__ → threadgroup。只许写在 __global__ 函数体里:MSL 不许在别处声明 threadgroup 变量。(表:__shared__)
6. __syncthreads() → threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup),说明 2 里的
   严格等价写法(手写的 kernel 只写 mem_threadgroup)。(表:__syncthreads)
7. __device__ 函数 → 普通函数。参数、局部变量、强制转换里 float、int、unsigned 的指针一律补 device,引用补
   thread,即指针都当成指向全局内存:指向 __shared__ 数组或局部数组的指针、绑在全局内存上的引用,Metal 编译时
   报类型错;别的类型的指针 Metal 报 explicit address space。
   __device__ 函数里不能直接用 threadIdx 这四个(MSL 里它们只是 kernel 的参数),要由 kernel 传进去。(表:__device__)
8. expf、logf、sqrtf、fabsf、fmaxf、fminf、sinf、cosf 去掉 f 后缀。数学函数只有这八个,别的(powf、floor……)Metal 报
   undeclared identifier。参数是整数时 MSL 的 float、half 两个版本一样匹配,Metal 报 ambiguous,先转成 float。(表:expf)
9. #define、局部数组原样保留。(表:#define、局部数组)

子集:顶层只能有 #define 和带函数体的 __global__、__device__ 函数。参数只能是 float、int、unsigned int、
unsigned 或指向它们的指针(__device__ 函数还可以是引用);返回值只能是 void 或这几种标量。

明确拒绝,抛 CudaDialectError(带行号和那一行原文):
* Metal 照样编得过、意思却变了的:不带 f 的小数常量(0.1、1e-3、0x1p-3 在 CUDA 里是 double,按 fp64 算;
  MSL 没有 double,同样的字被当成 float);max、min(CUDA 对 float 就是 fmaxf、fminf,MSL 的 max、min 对 NaN
  没有规定,见表:expf);volatile(常配合依赖 warp 隐式同步的老写法);sizeof、alignof(uint3 这类三分量向量,
  包括 threadIdx,CUDA 里大小 12、对齐 4,MSL 里都是 16);assert(本机 Metal 编成空操作,CUDA 里失败会中止 kernel)。
* 会让上面的检查看漏的:#define 里的 # 和 ##、二合字母 %: <% %>(拼出新的词,如 ma##x 就是 max);三连符
  ??/ 等(本机 Metal 编译器会替换,CUDA 不支持,注释末尾的 ??/ 会让 Metal 把下一行也当注释);行尾的 \ 续行,
  除非在 #define 里且前面有空格(\ 后面跟空格或 \r 的也拒绝,所以 Windows 换行的续行不行);注释里行尾的 \;
  宏或函数拿译文里垫片要用的名字(规则 8 的 exp、log……,threadgroup_barrier、uint3、buffer、四个位置属性名)
  当名字,比如 #define log(msg) 会把 logf 译成的 log 也换掉。
* Metal 会报错、但报得让人摸不着头脑的:warpSize;拿 MSL 的关键字当名字(device、thread、half、vertex……)。
* double、printf、字符串、模板、类、using 等 C++ 写法;extern(动态共享内存);#define 以外的预处理指令
  (如 #include <mma.h>);子集以外的双下划线关键字(__constant__、__restrict__、__shfl_sync……);
  主机端代码(<<<>>> 发射是第 2 层 Kernel.launch 的事)。
没列出的写法(原子操作、texture……)原样交给 Metal 编译器,编不过就报 CompileError。
已知不支持:给标量参数赋值(a *= 2.0f,CUDA 里合法)。规则 3 把它译成 constant 引用,Metal 报 const 错(行号对);指针参数可以重新赋值。

已知不保证(翻译保证调的是同一个运算,不保证结果逐位相同):
* 精度:CUDA 编程指南数学函数附录给 expf 2 ULP、logf 1 ULP,sqrtf 和除法 0 ULP;MSL 规范第 8 章另有一套上限,
  还允许非规格化数冲成 0、允许向零舍入。nvcc 默认允许乘加融合(--fmad),这里只许语句内融合(第 2 层 compile())。
* C++ 未定义的行为两边结果可能不同:移位位数 ≥ 32(MSL 规范规定只取低 5 位,本机 1u << 32 得 1;PTX 的 shl
  把位数截到 32,得 0)、有符号溢出、float 转整数越界。
* long:CUDA 里 4 或 8 字节,随主机平台;MSL 里 8 字节。
* 用户给 CUDA 数学函数名加的重载(比如 __device__ float floor(int)):译文里没有 CUDA 自带的 floor(float),
  原本调它的 floor(2.5f) 会改调用户的版本。
"""
import re


class CudaDialectError(ValueError):
    """CUDA 源码超出了子集。line 是出错的行号(从 1 起),消息里带那一行的原文。"""

    def __init__(self, source, pos, what):
        self.line = source.count("\n", 0, pos) + 1
        text = source.split("\n")[self.line - 1].strip()
        super().__init__(f"第 {self.line} 行:{what}\n    {text}")


class _Fail(Exception):   # 内部用,参数是 (位置, 说明);translate() 报最靠前的一个
    pass


_TYPE = r"(?:unsigned\s+int|unsigned|int|float)"
_PARAM = re.compile(rf"(?:const\s+)?({_TYPE})\s*([*&]?)\s*([A-Za-z_]\w*)")
_FUNC = re.compile(r"(__global__|__device__)\s+([\w\s]+?)\s*\b([A-Za-z_]\w*)\s*\(")
_SPACE = re.compile(r"\s*")
_DIRECTIVE = re.compile(r"^[ \t]*#(?:.*\\\n)*.*", re.M)   # 一整条预处理指令,含 \ 续行
_MATH = ("exp", "log", "sqrt", "fabs", "fmax", "fmin", "sin", "cos")     # 规则 8
_HEAD = "#include <metal_stdlib>\n" + " ".join(
    f"using metal::{name};" for name in _MATH + ("threadgroup_barrier", "mem_flags")) + "\n#line 1\n"
_RULES = [   # 函数体和 #define 里通用的改写:(模式, 换成什么)
    (re.compile(r"\b__shared__\b"), lambda m: "threadgroup"),                                     # 规则 5
    (re.compile(r"\b__syncthreads\s*\(\s*\)"),
     lambda m: "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)"),          # 规则 6
    (re.compile(rf"\b(?:const\s+)?{_TYPE}\s*\*"), lambda m: "device " + m.group()),              # 规则 7
    (re.compile(rf"\b(?:const\s+)?{_TYPE}\s*&(?!&)"), lambda m: "thread " + m.group()),
    (re.compile(rf"\b({'|'.join(_MATH)})f\b"), lambda m: m.group(1)),                             # 规则 8
]
_BUILTINS = {"threadIdx": "thread_position_in_threadgroup", "blockIdx": "threadgroup_position_in_grid",
             "blockDim": "threads_per_threadgroup", "gridDim": "threadgroups_per_grid"}
_KNOWN = {"__global__", "__device__", "__shared__", "__syncthreads"}
_RESERVED = set(_MATH) | _KNOWN | set(_BUILTINS) | set(_BUILTINS.values()) | {   # 译文里垫片自己要用的名字
    "metal", "threadgroup_barrier", "mem_flags", "mem_device", "mem_threadgroup", "uint3", "buffer"}
_FLOAT = re.compile(r"(?<![\w.])(?:0[xX][\da-fA-F.]*[pP][+-]?\d+|(?:\d+\.\d*|\.\d+|\d+(?=[eE][+-]?\d))"
                    r"(?:[eE][+-]?\d+)?)([fF]?)")
_HINTS = {
    "max": "CUDA 的 max 对 float 就是 fmaxf,MSL 的 max 对 NaN 没有规定。float 请写 fmaxf,整数写三目运算",
    "min": "CUDA 的 min 对 float 就是 fminf,MSL 的 min 对 NaN 没有规定。float 请写 fminf,整数写三目运算",
    "volatile": "volatile 常配合依赖 warp 隐式同步的老写法,不在子集里",
    "warpSize": "warp 级的写法不在子集里,对应关系见对照表 SIMD-group 那一行",
    "double": "Apple GPU 没有 fp64,请用 float",
    "printf": "printf 不在子集里",
    "extern": "extern __shared__(动态共享内存)不在子集里,第 2 层 launch 不绑 threadgroup 内存;"
              "extern \"C\" 不用写,Metal 按原名找 kernel",
    "half": "子集里没有 half(CUDA 的 __half,见对照表那一行);它在 MSL 里是类型名,也不能当变量名",
    "assert": "本机 Metal 把 assert 编成空操作,CUDA 里断言失败会中止 kernel",
}
_HINTS.update(dict.fromkeys(["sizeof", "alignof"],
                            "uint3 这类三分量向量(包括 threadIdx)CUDA 里大小 12、对齐 4,MSL 里都是 16,两边得数不同"))
_HINTS.update(dict.fromkeys(["device", "constant", "thread", "threadgroup", "kernel", "vertex", "fragment"],
                            "这是 MSL 的关键字,请换个名字"))
_HINTS.update(dict.fromkeys(["template", "typename", "class", "struct", "union", "using", "namespace",
                             "typedef", "new", "delete", "operator", "virtual", "goto", "asm"],
                            "模板、类和这类 C++ 写法不在子集里"))


def translate(cuda_source):
    """CUDA C++ 子集 → MSL 源码(含 #include <metal_stdlib>)。超出子集时抛 CudaDialectError。"""
    code, strings = _blank(cuda_source)
    edits, found = [], []
    for step in (_check_words, _walk):   # 每一步各自找第一个问题,报行号最小的;同一行先报前面步骤的
        try:
            step(code, edits)
        except _Fail as fail:
            found.append(fail.args)
    found += strings
    if found:
        raise CudaDialectError(cuda_source, *min(found, key=lambda f: code.count("\n", 0, f[0])))
    out = cuda_source
    for start, end, text in reversed(sorted(edits, key=lambda e: e[0])):   # 同一位置的几处插入保持先后顺序
        out = out[:start] + text + out[end:]
    return _HEAD + out


def _blank(source):
    """注释换成等长的空格(换行照留),之后在这份副本里找到的位置就是原文里的位置。
    字符串也换成空格,另外记一个问题;三连符、注释里行尾的 \\ 也记成问题。返回 (副本, 问题列表)。"""
    out, i = list(source), 0
    found = [(m.start(), "三连符(??/ 这类)不在子集里:Metal 编译器把 ??/ 换成 \\ 等字符,CUDA 不支持三连符,"
                         "两边读到的源码不一样") for m in re.finditer(r"\?\?[=/'()!<>-]", source)]
    while i < len(source):
        if source.startswith("//", i) or source.startswith("/*", i):
            block = source[i + 1] == "*"
            end = source.find("*/" if block else "\n", i + 2)
            if end < 0 and block:
                found.append((i, "/* 没有配对的 */"))
            end = len(source) if end < 0 else end + 2 * block
            splice = re.search(r"\\[ \t\r]*$", source[i:end], re.M)
            if splice:
                found.append((i + splice.start(), "注释里不许有行尾的 \\:C/C++ 先拼行再去注释,注释会接上下一行,"
                                                  "*\\ 换行 / 还会提前结束注释"))
        elif source[i] in "\"'":
            end = re.compile(r"""(["'])(?:\\.|(?!\1)[^\\\n])*\1?""").match(source, i).end()
            found.append((i, "字符串和字符常量不在子集里(extern \"C\" 也不用写:Metal 按原名找 kernel)"))
        else:
            i += 1
            continue
        out[i:end] = [c if c == "\n" else " " for c in source[i:end]]
        i = end
    return "".join(out), found


def _check_words(code, edits):
    """查名字、小数常量、预处理指令、# 和续行、<<<。名字不看 . 后面的成员名(threadIdx.x 的 x)和数字里的字母(1.0f 的 f)。"""
    found = []
    for m in re.finditer(r"(?<![\w.])[A-Za-z_]\w*", code):
        word = m.group()
        if word in _HINTS:
            found.append((m.start(), f"不支持 {word}:{_HINTS[word]}"))
        elif word.startswith("__") and word not in _KNOWN:
            found.append((m.start(), f"不支持 {word}:子集里的双下划线关键字只有 {'、'.join(sorted(_KNOWN))}"))
    for m in _FLOAT.finditer(code):
        if not m.group(1):
            found.append((m.start(), f"小数常量 {m.group()} 在 CUDA 里是 double,按 fp64 算;MSL 没有 double,"
                                      f"会悄悄当成 float。请写成 {m.group()}f"))
    for m in re.finditer(r"^[ \t]*#[ \t]*(\w*)[ \t]*(\w*)", code, re.M):   # 函数体里的也算
        if m.group(1) != "define":
            found.append((m.start(), "预处理指令只支持 #define"))
        elif m.group(2) in _RESERVED:
            found.append((m.start(2), f"#define 不能拿 {m.group(2)} 当名字:译文里垫片自己要用它,宏会把垫片写的也换掉"))
    spans = [m.span() for m in _DIRECTIVE.finditer(code)]
    starts = {code.index("#", a) for a, _ in spans}
    for m in re.finditer(r"#|%:|<%|%>|\\", code):   # 这些能在检查之后拼出新的词
        p = m.start()
        if m.group() != "\\" and p not in starts:
            found.append((p, "#、## 和二合字母 %:、<%、%> 不在子集里:它们能拼出新的词(ma##x 就是 max),垫片查不到"))
        elif m.group() == "\\" and not (code[p - 1:p] in (" ", "\t") and code[p + 1:p + 2] == "\n"
                                        and any(a <= p < b for a, b in spans)):
            found.append((p, "行尾的 \\ 续行只能用在 #define 里,前面要有空格:C/C++ 先拼行再分词,ma\\ 换行 x 就是 max"))
    if "<<<" in code:
        found.append((code.index("<<<"), "<<<>>> 是主机端的发射语句,不是 kernel 代码;发射用第 2 层的 Kernel.launch"))
    if found:
        raise _Fail(*min(found))


def _walk(code, edits):
    """按顶层结构走一遍:#define 行,或 __global__ / __device__ 函数。改动记进 edits:(起, 止, 新文字)。"""
    defines = "\n".join(_DIRECTIVE.findall(code))
    pos = _SPACE.match(code).end()
    while pos < len(code):
        if code[pos] == "#":   # 只会是 #define,别的指令 _check_words 已经报了
            end = re.compile(r"(?:.*\\\n)*.*").match(code, pos).end()   # 一整条指令,含 \ 续行
            _rewrite(code, pos, end, edits)
            pos = _SPACE.match(code, end).end()
            continue
        m = _FUNC.match(code, pos)
        if not m:
            raise _Fail(pos, "顶层只能有 #define 和带函数体的 __global__、__device__ 函数"
                             "(返回值只能是 void、float、int、unsigned int)")
        kind, ret, name = m.group(1), " ".join(m.group(2).split()), m.group(3)
        kernel = kind == "__global__"
        if name in _RESERVED:   # 比如 __device__ float log(int):logf(n) 译成 log(n) 后会改调它
            raise _Fail(m.start(3), f"函数不能叫 {name}:译文里垫片自己要用这个名字")
        if ret != "void" and (kernel or not re.fullmatch(_TYPE, ret)):
            raise _Fail(m.start(2), f"{name} 的返回类型 {ret} 不在子集里" + ("(__global__ 函数必须返回 void)" * kernel))
        close = _match(code, m.end() - 1, "(", ")")
        brace = _SPACE.match(code, close + 1).end()
        if code[brace:brace + 1] != "{":
            raise _Fail(brace, f"{name} 只有声明、没有函数体")
        end = _match(code, brace, "{", "}")
        body = code[brace:end]
        if kernel:   # 规则 1
            edits.append((m.start(1), m.end(1), "kernel"))
        else:        # 规则 7:去掉 __device__ 和它后面同一行的空格
            edits.append((m.start(1), re.compile(r"__device__[ \t]*").match(code, m.start(1)).end(), ""))
            for word in ["__shared__"] + list(_BUILTINS):
                hit = re.search(rf"\b{word}\b", body)
                if hit:
                    why = ("MSL 只许在 kernel 里声明 threadgroup 变量" if word == "__shared__" else
                           "MSL 里它只是 kernel 的参数,请从 kernel 当参数传进来")
                    raise _Fail(brace + hit.start(), f"__device__ 函数 {name} 里不能用 {word}:{why}")
        after = _params(code, m.end(), close, kernel, name, edits)
        used = [b for b in _BUILTINS if re.search(rf"\b{b}\b", body + defines)]
        if kernel and used:   # 规则 4
            extra = ", ".join(f"uint3 {b} [[{_BUILTINS[b]}]]" for b in used)
            edits.append((after, after, extra if after == m.end() else ", " + extra))
        _rewrite(code, brace, end, edits)
        pos = _SPACE.match(code, end + 1).end()


def _params(code, start, close, kernel, name, edits):
    """改参数表(规则 2、3、7),返回最后一个参数结尾的位置;没有参数时返回左括号后面的位置。"""
    after = start
    for chunk in re.finditer(r"[^,]+", code[start:close]) if code[start:close].strip() else ():
        core = chunk.group().strip()
        s = start + chunk.start() + len(chunk.group()) - len(chunk.group().lstrip())
        p = _PARAM.fullmatch(core)
        if not p:
            raise _Fail(s, f"{name} 的参数 {core} 不在子集里:只支持 float、int、unsigned int 和指向它们的指针")
        if kernel and p.group(2) == "&":
            raise _Fail(s, f"__global__ 函数 {name} 的参数不能是引用")
        if kernel:
            if p.group(2) == "*":
                edits.append((s, s, "device "))
            else:
                edits += [(s, s, "constant "), (s + p.end(1), s + p.end(1), "&")]
            slot = code.count(",", start, s)   # 前面有几个逗号,就是第几个参数
            edits.append((s + len(core), s + len(core), f" [[buffer({slot})]]"))
        elif p.group(2):
            edits.append((s, s, "device " if p.group(2) == "*" else "thread "))
        after = s + len(core)
    return after


def _rewrite(code, start, end, edits):
    """规则 5~8:在 [start, end) 里找出所有要改的地方。"""
    for pattern, replace in _RULES:
        edits += [(m.start(), m.end(), replace(m)) for m in pattern.finditer(code, start, end)]


def _match(code, pos, open_char, close_char):
    """pos 处是 open_char,返回和它配对的 close_char 的位置(注释已换成空格,不会数错)。"""
    depth = 0
    for i in range(pos, len(code)):
        depth += (code[i] == open_char) - (code[i] == close_char)
        if depth == 0:
            return i
    raise _Fail(pos, f"{open_char} 没有配对的 {close_char}")
