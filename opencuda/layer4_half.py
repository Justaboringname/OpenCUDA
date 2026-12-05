"""第 4 层:选矩阵乘的后端,以及混合精度(half 输入、按 float 累加、float32 输出)的 matmul 和 bmm。只调第 3 层。

开关是 set_matmul(name),默认 "naive"。name 取第 3 层 MATMUL_BACKENDS 里的名字(输入输出都是 float32,和以前一样,只是换个
kernel;其中 mpp_half 在后端里面每次把输入现转成 half),或者 "half"。它管第 4 层所有的矩阵乘:layer4_autograd.matmul(Linear、词嵌入的 one-hot 乘表)和
layer4_transformer.bmm(注意力)。那两个函数开头看一眼当前后端:是 "half" 就把前向和反向都交给这里的同名函数,
否则走原来的 float32 路径(bmm 的 float32 路径只有它自己那个朴素 kernel,不看后端名)。GPT 的 Linear 经
layer4_transformer.linear:"half" 模式下交给这里的 linear(融合的 epilogue,见下),否则照旧是 matmul 加 add_bias。

"half" 做的事:
* 矩阵乘的两个输入先转成 half,用 half.metal 里 Metal 4 的 matmul2d 乘,按 float 累加,输出 float32。其余运算
  (LayerNorm、softmax、加法、交叉熵、优化器)照旧全是 float32,参数和 .grad 也都存成 float32。
* 计算图里算出来的激活(运算的结果,建好以后不再变)的 half 副本只转一次,存在 Tensor._half 上:同一个激活喂给几个
  Linear(q、k、v),前向和反向也都用这一份;Tensor 被回收时它跟着回收。叶子(参数、输入数据)每次前向用时现转,副本
  不挂在叶子上:优化器会原地改参数,挂在叶子上的副本会过时。这次前向转好的那份由反向闭包捕获,反向直接用它
  (REUSE_HALF,见下),不再转一次;反向本来就该用前向那一刻的参数。no_grad() 里不建图,结果和叶子分不开,也每次现转。
  反向进来的梯度转一次,dA、dB 共用。
* 反向不做显式转置:dA = dC·Bᵀ、dB = Aᵀ·dC 用 matmul2d 的转置标志直接读同一份 half。
* 只有一组(n = 1)的 dB = Aᵀ·dC(Linear 和词嵌入的权重梯度)K = B·T 很长、输出块很少,K 能被 SPLIT_K(8)整除时
  拆成 8 段并行算再加起来(layer3_half.matmul 的 split)。注意力的 bmm(n > 1)、K 不整除时不拆;输出超过
  SPLIT_MAX_BLOCKS(48)个 64×64 的块时也不拆:块多了不拆也喂得饱 GPU,拆了只是多读写一遍部分和。2026-12-04 在
  M5 Max 上连发 40 次量「拆 8 段的时间 ÷ 不拆的时间」:K = 16384 时 4 块 0.18、36 块 0.57、64 块 0.75、96 到 144 块
  0.96 到 1.09;K = 8192 时 36 块 0.59、64 块 0.97、96 到 144 块 1.04 到 1.15;K = 4096 时 36 块 0.63、64 块 1.07、
  96 到 144 块 1.10 到 1.22。求和顺序变了,数值在末位上和不拆时不同。SPLIT_K = 1 就不拆(测试和量速度用)。
* Linear 的 epilogue(linear,由 layer4_transformer.linear 和 GPT 用):矩阵乘、加 bias、可选的残差、可选的 relu 合成一次
  launch(half.metal 的 linear_half*),输出要喂给下一个矩阵乘时(MLP 的 fc)同一个 kernel 顺手写出 half 副本,挂在结果的
  _half 上(结果在计算图里时才写,规矩同上:no_grad() 里的结果不挂)。数值和分开做逐位相同。反向:relu 的掩码改用输出
  (y > 0 当且仅当 relu 的输入 > 0,NaN 也一样被挡住),db 是梯度按列求和,残差那一路原样收到梯度。FUSE_EPILOGUE = False
  回到分开做(测试拿它逐位对比)。

反向少搬字节(2026-12-04 第 4 版,六个开关,默认全开;每个都能单独关掉,关掉就是原来的做法,开不开逐位相同):
GPT 的中、大配置卡在内存带宽上,少读写一遍激活大小的 buffer 就是提速;小配置两头都满,少一次 launch 也是提速。
* FUSE_GRAD:Linear 反向的第一遍一个 kernel 做完(layer3_half.linear_grad):读 grad(relu 时连同前向的输出 y),套掩码,
  写 half 的 g(给 dx、dW 两个矩阵乘),同时写出 db 第一轮的部分和。原来是 relu_backward 写一块 float 的 gz、to_half
  读它一遍、column_sum 再读它一遍。只有「relu 又带残差」时残差那一路才另写 float 的 gz(GPT 里没有这种层)。
* FOLD_UNSCALE:梯度缩放的 1/LOSS_SCALE 乘在产出参数梯度的那次求和的最后一轮(db、拆 K 的 dW、LayerNorm 的 dγ、dβ、
  位置表),不再每个参数单独 launch 一次 scale。只对整张图里只收到一份梯度的参数这样做:收到好几份的(同一个参数用了
  两次)先相加再乘,和以前一样,由 backward() 判断(layer4_autograd 的 unscale_for 提示)。加完再乘和以前「加完、写出、
  再 scale」是同一个乘法,逐位相同;不拆 K 的 dW(大配置的 fc、out)仍单独乘一次。
* REUSE_HALF:见上面「叶子每次前向用时现转」那条。
* FUSE_LN_GRAD:LayerNorm 反向不再写出 dy·x̂ 再交给 column_sum,dγ、dβ 的第一轮一个 kernel 一遍读 x、dy 现算
  (layer3_half.layer_norm_backward)。
* FAST_COLSUM:其余的按列求和用 layer3_half.column_sum(先把 16 行读进寄存器再按原来的顺序加,逐位相同,行少列少时快好几倍)。
  前两项打开时 GPT 里已经没剩多少给它做(第一轮都并掉了,最后一轮要乘 1/S 本来就用它),单独打开时才看得出来。
* ABSORB_ADD:残差连接汇合处,一个激活从两条路收到梯度时,原来 backward() 另发一次 add;现在交给后到的那个反向闭包,
  加法并进它自己的 kernel(layer4_autograd 的 pending 提示):LayerNorm 反向的 dx(layernorm_backward_dx_res),或者
  Linear 反向的 dx = dC·Wᵀ(q、k、v 共用一个输入,matmul2d 的 epilogue 里加上,matmul_half_nt_res)。
  加的顺序和 add(已有的, 新的) 一样,逐位相同。
两个提示(unscale_for、pending)只交给标过 hints 的反向闭包(with_hints;本文件的 bmm、linear,layer4_transformer 的
LayerNorm、位置嵌入),只在 "half" 模式下给;别的闭包、别的后端照旧。注意力节点(下一节)标的是 always:pending 总是给。

注意力合成一个节点(2026-12-04 第 5 版,五个开关,默认全开;每个都能单独关掉,关掉就是原来的做法,开不开逐位相同):
注意力那条路原来是十来个运算(q、k、v 三个 Linear、三次拆头、bmm、softmax、bmm、并头、输出投影),每个都把结果写成 float
的 Tensor,下一个再读、再转 half;L 配置每层光是打分矩阵就是 100 MB 一块。
* FUSE_ATTENTION:整段合成计算图里的一个节点(attention,由 layer4_transformer.fused_attention 建)。中间量不建 Tensor,
  只写下一步要的那一份:q、k、v 的 Linear 只写 half、留在 [B·T × C] 的排布里不拆头;注意力的矩阵乘直接在这个排布上按头
  取子矩阵(带行距的张量,见 half.metal 的「注意力合成一个节点」);softmax 写 float 的 P(反向要;第 7 版的 HALF_P 起不写)和 half
  的 P16;P16·V 只写
  half、直接写成并头之后的排布;反向的 dO 只写 half,dS 只写 half,dV、dQ、dK 直接写成 [B·T × C] 的 float。一次 permute
  都不发。各输入收到梯度的先后和不合并时一样(见 attention 的说明),所以连同参数的梯度逐位相同。
* LN_HALF_COPY:LayerNorm 的结果接着喂给矩阵乘时(ln1 → q、k、v,ln2 → fc,ln_f → head),同一个 kernel 顺手写 half 副本,
  挂在结果的 _half 上(和 linear 的 half_copy 同一套规矩:不进计算图时不写不挂)。
* FUSE_QKV:节点里 Wq、Wk、Wv、Wo 一次 launch 转 half,q、k、v 三个 Linear 一次 launch(grid 的第三维是第几个)。只少发 launch。
* FUSE_SCORES:打分 Q·Kᵀ 并进 softmax,反向的 dP = dO·Vᵀ 并进 softmax 的反向:打分矩阵和 dP 不写出去,沿列一块块现算
  (half.metal 的「打分并进 softmax」;按行求 max、求和的顺序照旧,所以逐位相同)。
* FUSE_DX:节点反向里 h 从 v、k、q 三路收到的梯度一个 kernel 加完(matmul_half_nt_sum3),不再一条链写读三遍。
后三个只在 FUSE_ATTENTION 开着时起作用(它们是节点内部的做法)。节点内部不看「反向少搬字节」那六个开关(它们不改变数值,
节点里一律用合并后的做法);SPLIT_K、SPLIT_MAX_BLOCKS 改变数值,照样起作用。

少发 launch(2026-12-04 第 6 版,两个开关,默认全开;每个都能单独关掉,关掉就是原来的做法,开不开逐位相同):
最小的配置(4096 行)受 launch 次数限制:主机每发一次要几微秒(录命令,攒满了还要 commit)。GPU 那一侧,同一个 command buffer
里连发 100 次极小的 kernel 时每次要 3 到 4 微秒(微基准);可是整步训练里少发几十次,GPU 忙的时间几乎没降,原因没查清,
所以这一版的收益主要在主机那一侧。
* COLSUM_ONE_LAUNCH:db、dγ、dβ 的按列求和原来是第一轮(并在 linear_grad、layernorm_param_grads 里)加第二轮(column_sum_scale)
  两次 launch;现在一个 threadgroup 管几列的全部段,部分和放 threadgroup 内存,第二轮在同一个 kernel 里做完(half.metal 的
  *_once)。分段、加法顺序、1/S 只乘在最后都没变。只在段数 2 到 16(行数 257 到 4096)时这样做:段数多了一组装不下全部段,
  要么读得不连续、要么 threadgroup 太少,中、大配置反而慢(依据见 layer3_half._make_once_plan),它们照旧两轮。
  注意力节点里的 linear_grad 也看它。
* BATCH_NODE_GRADS:注意力节点的反向里,v、k、q 三个 Linear 的第一遍(转 half、db)一次 launch,四个权重拆 K 之后的相加
  一次 launch(half.metal 的 *_x4)。每个数的算法不变;变的只是 Wo、Wv、Wk 的梯度交给 backward() 的先后,所以只在这几个参数
  都要梯度、各自只当一个角色时这样做(GPT 里总是),否则照旧逐个做。
另外 layer4_transformer 的 FUSE_ADAMW(AdamW 几个参数一次 launch)也是这一版的,开关在那个文件里。

只存 half 的中间量(2026-12-04 第 7 版,四个开关,默认全开;每个都能单独关掉,关掉就是原来的做法):
大配置每步绑定的字节里,还有几块 float 的中间量,读它的只有矩阵乘(矩阵乘本来就先把它转成 half),或者只是拿它当掩码、当 softmax
反向的 y。这一版把它们改成只存 half。**和前几版不同,打开会改变数值的末几位**:舍入成 half 的位置多了三处(下面每项写了差在哪);
四个全关时和第 6 版逐位相同。
* HALF_P:注意力节点的前向不写 float 的 softmax 权重 P(大配置每层 100 MB),softmax 的反向拿 half 的 P16 当 y
  (attention_softmax_backward_y16 / causal_softmax_backward_y16)。前向本来就拿 P16 乘 V,所以前向的数不变。
  差在:反向的 y 是舍入成 half 的(相对 2⁻¹¹)。y 一舍入,每行 Σ y 就不再正好是 1,dS = scale·y·(dP - Σ y·dP) 的每行和也不再正好是 0,
  这一点误差经 dQ = dS·K、dWk = hᵀ·dK 里 K、h 的公共分量放大:q、k 两路的梯度误差比别处大几倍(真实语料上训练时 ‖Δ‖/‖g‖ 最大
  约 3.5e-3,其余参数约 5e-4;随机数据上 q、k 的真梯度几乎全是相消剩下的,相对误差到 1e-1 量级)。
* FUSE_MLP:MLP(fc → relu → out 加残差)合成计算图里的一个节点(mlp,由 layer4_transformer.fused_mlp 建,规矩照注意力节点:
  parents 的顺序、各输入收到梯度的先后、hints == "always"、1/S 的并法),fc 的输出只写 half(大配置每层 100 MB 的 float 不写),
  反向里 relu 的掩码读这份 half。差在:掩码按 half(y) > 0 判断,不合并时按 y > 0,只在 0 < y ≤ 2⁻²⁵ 时不同(这些 y 舍入成 half 是 0,
  梯度被挡住)。这种格子很少(中、大配置初始化时一步各有 2、3 个),但一出现,它牵连的梯度(fc 的 bias 那一列、h 那一行,再往上游)
  就和不合并时不同。
* HALF_DC(FUSE_MLP 开着时才起作用):MLP 节点反向的 dc = g·Woutᵀ 不写 float(大配置每层 100 MB 写、100 MB 读),在矩阵乘的
  epilogue 里套掩码、只写 half(matmul_half_nt_relu16_h16only);fc 的 bias 梯度改由这份 half 按列求和(column_sum_half)。
  差在:fc 的 bias 梯度由舍入成 half 的梯度求和(每项相对 2⁻¹¹;落进 half 非规格化区的,绝对 2⁻²⁵/S);dW、dx 用的本来就是这份 half,不变。
* HALF_DQKV(FUSE_ATTENTION 开着时才起作用):注意力节点反向的 dV、dQ、dK 只写 half(attention_tn_h16only、attention_nn_h16only),
  它们只喂给 q、k、v 三个 Linear 的反向;q、k、v 的 bias 梯度由这三块 half 按列求和(BATCH_NODE_GRADS 时三块一次 launch,
  column_sum_half_x4,launch 次数不变)。差在:q、k、v 的 bias 梯度由舍入成 half 的梯度求和;其余不变。
按列求和的分段(每段 256 行)、加法顺序、1/S 只乘在最后一轮都照旧,所以 bias 梯度和「把那块 half 转回 float 再 column_sum」逐位相同。
下溢:这几块 half 本来就是 dW、dx 两个矩阵乘用的那一份(第 4 版起就只转一次),新多出来的读者只有 bias 的按列求和。2026-12-04 量的
(缩放 2¹⁴):真实语料上训练(中配置,第 0、500、2000 步),非零值里舍成 0 的最多 1.2e-3、落进 half 非规格化区的最多 6%;随机数据
训练 100 步之后(模型什么都没学到,q、k 的梯度几乎全是相消剩下的)大配置的 dQ 舍成 0 的到 15%、非规格化的 80% 以上。
怎么验证的:新 kernel 和「在同样位置舍入成 half」的参照逐位比、和 float64 按舍入推出来的界比;节点和「关着」比,只有上面说的那几个数
变了(等于同样位置舍入的参照,或者在按舍入推出来的界里),其余逐位相同;整个小 GPT 和 MLX(float64、同样位置舍入)比;真实语料
训练的验证 loss 和关着时差在 ±0.005 以内(见 tests/test_half.py 第 7 节和项目的说明文档)。
和 PyTorch 的对照(2026-12-04 对着 PyTorch 2.15 的 torch.amp 文档核过两张表):torch.autocast("cuda", dtype=torch.float16) 里
matmul、bmm、linear 在 "CUDA Ops that can autocast to float16" 表里(文档示例的注释:"produces float16 output"),所以这些运算
的输出、也就是反向要存的激活,整个是 half(这一句是推出来的);softmax 在 "CUDA Ops that can autocast to float32" 表里,在 float32
里算(输出、反向存的 y 是 float32,文档没明说,是推出来的)。这里比 autocast 存得更省的是 softmax 的权重(HALF_P),比它存得更费的
是块与块之间的残差流(仍是 float)。FlashAttention 不存 P、反向现算(这一条没有对着论文原文核);这里没有那样做(那样反向的 y 可以
和 float 的 P 逐位相同,代价是反向多算一遍 Q·Kᵀ;没试)。

和 PyTorch 的对照(2026-12-04 对着 PyTorch 2.15 的文档核过):
* torch.set_float32_matmul_precision("medium") 最像:也是全局开关,输入输出仍是 float32,文档说这时 "float32 matrix
  multiplications use the bfloat16 datatype (8 mantissa bits with 7 bits explicitly stored) for internal computations"。
  它用的是 bfloat16:指数范围和 float32 一样,最小正规数也和 float32 一样;这里用 half,尾数多 3 位,指数范围小得多,
  最小正规数只有 6.1e-5(见下面的梯度缩放)。
* torch.autocast("cuda", dtype=torch.float16) 也把 matmul、bmm、linear 换成 float16 算(文档的
  "CUDA Ops that can autocast to float16" 表),但这些运算输出 float16(文档的例子:"produces float16 output");
  这里输出 float32。它的 cache_enabled 缓存的是权重的转换(文档:"Whether the weight cache inside autocast should be
  enabled"),这里正好反过来:缓存激活,参数每次前向现转(那一份只留给同一次的反向用)。

梯度下溢和缩放:平均 loss 的梯度带 1/(B·T),half 的最小正规数是 6.1e-5。2026-12-04 实测(小 GPT,batch 64,上下文 64 / 128 / 256、
宽 128 / 192 / 384,B·T = 4096 / 8192 / 16384,真实语料,初始化时):不缩放的话,反向里送去转 half 的梯度 100% 落在 half 的非规格化区,
B·T = 16384 时一块梯度里最多 99.8% 的非零元素直接变成 0,参数梯度相对 float32 的误差 ‖Δ‖/‖g‖ 最大 0.92(8192 时 0.43,
4096 时 0.045)。所以 "half" 模式做静态缩放:backward() 从「loss 的梯度 = LOSS_SCALE」起步,参数拿到 .grad 时乘
1/LOSS_SCALE 换回来(layer4_autograd 里的挂钩;这一乘多半并进了产出梯度的求和,见上面的 FOLD_UNSCALE)。
反向里每个运算都对上游梯度是线性的,LOSS_SCALE 又是 2 的幂,所以
float32 的那些运算算出来的正好是不缩放时的 LOSS_SCALE 倍(不碰到 float32 的上下溢就逐位如此),只有转 half 的几处受益。
缩不缩放看调用 backward() 时的开关,不看建图时的:在 "half" 下建图、切回别的后端再 backward,就是不缩放的 half 反向。
缩放后初始化时的误差最大 3.8e-3,和 float32 自己对参数相对扰动 2⁻¹² 的敏感度(4.7e-3)同一量级。训练 300 步之后误差
最大 1.8e-2(上下文 256 那个在某一批数据上到 1.3),float32 对同样扰动的变化也一样大(1.9e-2、1.4):那时的梯度本身就病态,
不是下溢。取 2¹⁰ 时初始化的误差已经和 2¹⁴ 一样;取 2¹⁴ 不取更大,是给溢出留余量:缩放后转 half 的梯度绝对值实测最大 4.5。
这相当于 torch.amp.GradScaler("cuda", init_scale=LOSS_SCALE) 去掉动态的部分:GradScaler 的梯度里有 inf/NaN 时跳过这一步
(文档示例的注释:"otherwise, optimizer.step() is skipped"),再调整缩放("Updates the scale for next iteration");这里都不做。
溢出:绝对值 ≥ 65520 的数转成 half 是 ±inf,乘出来是 inf 或 NaN,这里不检查。梯度里一旦有 inf/NaN,AdamW 会把参数
写成 NaN,examples/tiny_gpt.py 的「loss 有限」检查要到下一步才报出来。LOSS_SCALE 是按 B·T 在 4096 到 16384 之间定的:
行数少得多(梯度大)时溢出的余量变小,行数多得多(强化学习一次两百万行)时可能仍会下溢,都没有试过。
"""
import math

from . import layer3_blas as blas
from . import layer3_half as lh

CHOICES = (*blas.MATMUL_BACKENDS, "half")
LOSS_SCALE = 2.0 ** 14
SPLIT_K = 8             # 权重梯度 Aᵀ·dC 的 K 拆成几段;1 就不拆。每次调用时读,改了立刻生效
SPLIT_MAX_BLOCKS = 48   # 输出超过这么多个 64×64 的块就不拆(依据见模块说明)。同上
FUSE_EPILOGUE = True    # half 模式下 Linear 走融合的 kernel;False 回到矩阵乘、add_bias、relu、add 分开做。同上
# 下面五个是 half 模式反向的几处合并(见模块说明「反向少搬字节」),每个都能单独关掉,关掉就回到原来的做法,
# 打开和关掉逐位相同(测试和量速度用)。同样是每次调用时读。
FUSE_GRAD = True        # Linear 反向的第一遍:relu 掩码、转 half、db 的第一轮一个 kernel 做完(layer3_half.linear_grad)
FOLD_UNSCALE = True     # 梯度缩放除回去那一乘并进产出参数梯度的求和(只对只收到一份梯度的参数),不再每个参数一次 scale
REUSE_HALF = True       # 反向直接用前向转好的 half 副本(参数的也是),不再给参数现转一次
FUSE_LN_GRAD = True     # LayerNorm 反向不写 dy·x̂,dγ、dβ 的第一轮一遍读 x、dy 现算(layer3_half.layer_norm_backward)
FAST_COLSUM = True      # 反向里其余的按列求和用先读后加的 kernel(layer3_half.column_sum,和 layer3_blas 的逐位相同)
ABSORB_ADD = True       # 残差汇合处梯度的相加并进 LayerNorm 反向的 dx、Linear 反向的 dx 矩阵乘,不再单独一次 add
# 第 5 版(注意力那条路少搬字节、少发 launch,见模块说明「注意力合成一个节点」),同样每个都能单独关掉、关掉就是原来的做法,
# 开不开逐位相同;每次调用时读。
FUSE_ATTENTION = True   # 整段注意力合成计算图里的一个节点(attention):不拆头并头、中间量只写需要的那一份(float 或 half)
LN_HALF_COPY = True     # LayerNorm 的结果接着喂给矩阵乘时,前向的 kernel 顺手写 half 副本(layer3_half.layer_norm)
FUSE_QKV = True         # 注意力节点里四个权重一次转 half、q、k、v 三个 Linear 一次 launch(只少发 launch,字节不变)
FUSE_SCORES = True      # 注意力节点里打分 Q·Kᵀ 并进 softmax、反向的 dP = dO·Vᵀ 并进 softmax 的反向:打分矩阵不写出去
FUSE_DX = True          # 注意力节点的反向里 h 从 v、k、q 三路收到的梯度一个 kernel 加完(matmul_half_nt_sum3),不再一条链写三遍
# 第 6 版(小配置受 launch 次数限制,少发 launch,见模块说明「少发 launch」),同样能单独关掉、关掉就是原来的做法,开不开逐位相同。
COLSUM_ONE_LAUNCH = True  # 按列求和(db、dγ、dβ、位置表)的后几轮并进第一轮那次 launch(段数 2 到 16 时,见 layer3_half.column_sum)
BATCH_NODE_GRADS = True   # 注意力节点的反向里 v、k、q 三个 db 一次 launch、四个权重拆 K 之后的相加一次 launch(见 attention)
# 第 7 版(只存 half 的中间量,见模块说明):四个开关,默认全开,每个都能单独关、关掉就是原来的做法。和前几版不同,打开会改变
# 数值的末几位(舍入成 half 的位置变多了);全关时和第 6 版逐位相同。HALF_P、HALF_DQKV 只在 FUSE_ATTENTION 开着时起作用,
# HALF_DC 只在 FUSE_MLP 开着时起作用。前向就决定了的(HALF_P、FUSE_MLP)在建图时读,反向里的(HALF_DQKV、HALF_DC)在反向时读。
HALF_P = True       # 注意力节点前向不写 float 的 softmax 权重 P,softmax 的反向拿 half 的 P16 当 y
FUSE_MLP = True     # MLP(fc → relu → out 加残差)合成计算图里的一个节点(mlp):fc 的输出只写 half,反向的 relu 掩码读这份 half
HALF_DC = True      # MLP 节点反向的 dc = g·Woutᵀ 在矩阵乘的 epilogue 里套掩码、只写 half;fc 的 bias 梯度由这份 half 按列求和
HALF_DQKV = True    # 注意力节点反向的 dV、dQ、dK 只写 half;q、k、v 的 bias 梯度由这几份 half 按列求和
_backend = "naive"


def set_matmul(name):
    """第 4 层的矩阵乘从此用 name 这个后端(见模块说明),返回之前的那个,方便换回去。"""
    global _backend
    if name not in CHOICES:
        raise ValueError(f"没有叫 {name!r} 的矩阵乘后端,有的是:{', '.join(CHOICES)}")
    previous, _backend = _backend, name
    return previous


def matmul_backend():
    return _backend


def loss_scale():
    """backward() 的起点:"half" 模式下是 LOSS_SCALE,否则是 1。"""
    return LOSS_SCALE if _backend == "half" else 1.0


def unscale(grad, n):
    """参数拿到梯度时除回 loss_scale(),返回新 buffer(grad 可能还被别处用着,不原地改)。不缩放时原样返回,不发 kernel。"""
    s = loss_scale()
    return grad if s == 1.0 else lh.scale(grad, n, 1.0 / s)


def folds_unscale():
    """backward() 这一次要不要把除回缩放的那一乘交给反向闭包(见 layer4_autograd.backward 和模块说明)。"""
    return FOLD_UNSCALE and loss_scale() != 1.0


def absorbs_adds():
    """backward() 这一次要不要把汇合处的梯度相加交给反向闭包(pending 参数,见 layer4_autograd.backward)。"""
    return ABSORB_ADD and _backend == "half"


def half_backward():
    """现在是不是 "half" 模式。layer4_transformer 的 LayerNorm、位置嵌入在反向时看它:是的话求和交给这里的 column_sum、
    layer_norm_backward(逐位相同,快一些,能把 1/S 乘进去),不是的话照旧。和缩不缩放一样,看的是 backward() 时的开关。"""
    return _backend == "half"


def _factor(unscale_for, i):
    """反向闭包的 unscale 参数(每个输入一项,None 或 1/S)取第 i 项;整个参数是 None(没要求)时也是 None。"""
    return None if unscale_for is None else unscale_for[i]


def unscaled(buf, n, factor):
    """factor 是 None 就原样返回,否则单独乘一次(这一路的乘法并不进别的 kernel 时用)。"""
    return buf if factor is None or buf is None else lh.scale(buf, n, factor)


def plus_pending(pending, i, own, n):
    """反向闭包的 pending 参数(每个输入一项:它已经收到的梯度,或 None)取第 i 项,加上自己算出的 own 再返回;
    并不进 kernel 的那几路用它,和 backward() 自己相加时一样是 add(已有的, 新的)。"""
    if pending is None or pending[i] is None or own is None:
        return own
    return blas.add(pending[i], own, n)


def column_sum(x, rows, cols, factor=None):
    """half 模式反向里的按列求和:要乘 factor(除回缩放)或 FAST_COLSUM 开着时用 layer3_half 的版本,否则照旧
    layer3_blas.column_sum。几种做法逐位相同(factor 为 None 时;给了 factor 就和「求和之后再 scale」逐位相同)。"""
    if factor is None and not FAST_COLSUM and not COLSUM_ONE_LAUNCH:
        return blas.column_sum(x, rows, cols)
    return lh.column_sum(x, rows, cols, 1.0 if factor is None else factor, FAST_COLSUM, once=COLSUM_ONE_LAUNCH)


def layer_norm_backward(x, gamma, mean, rstd, dy, rows, cols, unscale_for=None, pending=None):
    """half 模式下 LayerNorm 的反向(layer4_transformer.layer_norm 调):返回 (dx, dγ, dβ),和
    layer3_transformer.layer_norm_backward 逐位相同。unscale_for、pending 是闭包收到的提示(x、gamma、beta 各一项,见
    layer4_autograd.backward):gamma、beta 的 1/S 乘在各自求和的最后一轮;x 已经收到的梯度(残差汇合处)在算 dx 的
    kernel 里加上去。FUSE_LN_GRAD 时不写 dy·x̂(见 layer3_half.layer_norm_backward)。"""
    sg, sb = _factor(unscale_for, 1), _factor(unscale_for, 2)
    res = _factor(pending, 0)
    dx, dgamma, dbeta = lh.layer_norm_backward(x, gamma, mean, rstd, dy, rows, cols, 1.0 if sg is None else sg,
                                               1.0 if sb is None else sb, fuse=FUSE_LN_GRAD, fast=FAST_COLSUM,
                                               residual=res, once=COLSUM_ONE_LAUNCH)
    return (unscaled(dx, rows * cols, _factor(unscale_for, 0)), plus_pending(pending, 1, dgamma, cols),
            plus_pending(pending, 2, dbeta, cols))


def _half(t):
    """t 的 half 副本。计算图里算出来的 Tensor(有 _parents)第一次用到时转,连同转的是哪块 buffer 存在 t._half 上
    (t.buf 被整块换掉就重转);叶子和 no_grad() 里的结果每次现转、不存,它们的 buffer 可能被原地改。"""
    if t._half is not None and t._half[0] is t.buf:
        return t._half[1]
    converted = lh.to_half(t.buf, t.size)
    if t._parents:
        t._half = (t.buf, converted)
    return converted


def fuses_linear():
    """Linear 现在要不要走融合的 kernel:"half" 模式、而且 FUSE_EPILOGUE 开着。"""
    return _backend == "half" and FUSE_EPILOGUE


def fuses_attention():
    """注意力现在要不要合成一个节点(attention):融合的 Linear 开着(它的前提)、而且 FUSE_ATTENTION 开着。"""
    return fuses_linear() and FUSE_ATTENTION


def fuses_mlp():
    """MLP 现在要不要合成一个节点(mlp,第 7 版):融合的 Linear 开着(它的前提)、而且 FUSE_MLP 开着。"""
    return fuses_linear() and FUSE_MLP


def writes_ln_half():
    """LayerNorm 的前向要不要顺手写 half 副本:"half" 模式、而且 LN_HALF_COPY 开着(结果进不进计算图由调用方再看)。"""
    return _backend == "half" and LN_HALF_COPY


def _split_count(n, M, N, K):
    """n 组 M×N、K 项的 xᵀ·y 拆成几段(1 就是不拆):n = 1、K 能被 SPLIT_K 整除、结果不超过 SPLIT_MAX_BLOCKS 个 64×64 的块时拆。"""
    small = -(-M // 64) * -(-N // 64) <= SPLIT_MAX_BLOCKS
    return SPLIT_K if n == 1 and SPLIT_K > 1 and K % SPLIT_K == 0 and small else 1


def _transposed_times(x, y, n, M, N, K, factor=None, fast=None):
    """n 组 xᵀ·y:x 每组存成 K×M,y 存成 K×N,结果 M×N。n = 1、K 能被 SPLIT_K 整除、结果不超过 SPLIT_MAX_BLOCKS 个
    64×64 的块时拆 K(见模块说明)。factor 不是 None 时结果再乘 factor(除回缩放):拆了就乘在相加那一步,不拆就单独乘一次。
    fast 是相加那一步用不用先读后加的 kernel(不改变结果),None 时看 FAST_COLSUM。"""
    split = _split_count(n, M, N, K)
    if split == 1:
        return unscaled(lh.matmul(x, y, n, M, N, K, trans_a=True), M * N * n, factor)
    return lh.matmul(x, y, n, M, N, K, trans_a=True, split=split, scale=1.0 if factor is None else factor,
                     fast=FAST_COLSUM if fast is None else fast)


def with_hints(backward, always=False):
    """标记这个反向闭包认 backward() 给的两个提示(见 layer4_autograd.backward),backward(grad, unscale_for, pending):
    unscale_for[i] 不是 None 时,返回的第 i 个梯度必须已经乘过它;pending[i] 不是 None 时,返回的第 i 个梯度必须是
    pending[i] 加上自己算出的那份(add(pending[i], 自己的) 的顺序),或者 None(这一路没有梯度)。两个参数都可以整个是 None。
    always = True(注意力节点用):不管 ABSORB_ADD 开没开,pending 都交给它(它内部本来就一律把加法并进 kernel;不交的话,
    它只能先把自己那几份加完再交给 backward() 加到已有的上面,加法的结合顺序和不合并时不一样,末位会差)。"""
    backward.hints = "always" if always else True
    return backward


def bmm(a, b, n, M, N, K, transpose_b=False):
    """n 组 C = A·op(B):A 是 (n, M, K),B 是 (n, K, N),transpose_b 时 B 是 (n, N, K)、取它的转置。返回
    (结果 C 的 float32 buffer, 反向闭包),由 layer4_transformer.bmm 包成 Tensor;n = 1 就是 layer4_autograd.matmul。
    反向:C = A·B 时 dA = dC·Bᵀ、dB = Aᵀ·dC;C = A·Bᵀ 时 dA = dC·B、dB = dCᵀ·A。闭包只捕获输入 a、b 和前向用的两份 half
    副本(REUSE_HALF 时反向直接用它们,参数、one-hot 这些叶子也不再现转),不捕获结果。"""
    a16, b16 = _half(a), _half(b)

    def backward(grad, unscale_for=None, pending=None):
        g = lh.to_half(grad, n * M * N)   # 只转一次,dA、dB 共用
        reuse = REUSE_HALF                # 关掉时照旧在这里取 half 副本(叶子现转),要用到才取
        fa, fb = _factor(unscale_for, 0), _factor(unscale_for, 1)
        if transpose_b:
            da = lh.matmul(g, b16 if reuse else _half(b), n, M, K, N) if a.requires_grad else None
            db = _transposed_times(g, a16 if reuse else _half(a), n, N, K, M, fb) if b.requires_grad else None
        else:
            da = lh.matmul(g, b16 if reuse else _half(b), n, M, K, N, trans_b=True) if a.requires_grad else None
            db = _transposed_times(a16 if reuse else _half(a), g, n, K, N, M, fb) if b.requires_grad else None
        return plus_pending(pending, 0, unscaled(da, n * M * K, fa), n * M * K), plus_pending(pending, 1, db, n * K * N)
    return lh.matmul(a16, b16, n, M, N, K, trans_b=transpose_b), with_hints(backward)


def linear(x, W, b, M, N, K, relu=False, residual=None, half_out=False):
    """融合的 Linear:relu(x·W + b + residual),x 是 [M×K]、W 是 [K×N]、b 是 [N]、residual 是 [M×N] 或 None,都是 Tensor。
    一次 launch(layer3_half.linear)。返回 (结果的 float32 buffer, 它的 half 副本或 None, 反向闭包),由
    layer4_transformer.linear 包成 Tensor;half_out 由调用方定(结果会进计算图、又要喂给下一个矩阵乘时才要)。
    反向闭包收到 grad,按 (residual,) x、W、b 的顺序返回梯度:
      gz = relu 时 grad·[y > 0](y 是前向的输出,闭包捕获的是它的 buffer,不是结果 Tensor,所以不成环),否则就是 grad;
      residual 的梯度 = gz;db = gz 按列求和;gz 转一次 half,dx = gz·Wᵀ,dW = xᵀ·gz(K 长时拆 K)。
      FUSE_GRAD 时前三样(掩码、转 half、db 的第一轮)一个 kernel 一遍做完(layer3_half.linear_grad);dx、dW 用前向转好的
      x、W 的 half 副本(REUSE_HALF,闭包捕获它们)。unscale_for 给了的话,W、b(以及是叶子的 x、residual)的梯度乘上
      各自那一项再返回:db、拆 K 的 dW 乘在求和的最后一轮,其余单独乘一次。pending 给了的话(残差汇合处:x 已经从别的
      Linear 收到了梯度,比如 q、k、v 共用一个输入),dx 在矩阵乘的 epilogue 里加上 x 已有的那份(matmul_half_nt_res)。
    和分开做(matmul、add_bias、relu、add 各自的反向)算的是同样的数,逐位相同;几个开关开不开也逐位相同。"""
    x16, w16 = _half(x), _half(W)
    out, out16 = lh.linear(x16, w16, M, N, K, bias=b.buf, residual=None if residual is None else residual.buf,
                           relu=relu, half_out=half_out)
    first = 0 if residual is None else 1   # x 在 parents 里的位置:(residual,) x、W、b

    def backward(grad, unscale_for=None, pending=None):
        fx, fw, fb = (_factor(unscale_for, first + i) for i in range(3))
        px = _factor(pending, first)       # x 已经收到的梯度
        need_res = residual is not None and residual.requires_grad
        fused = FUSE_GRAD and b.requires_grad
        if fused:
            g, gz, db = lh.linear_grad(grad, M, N, y=out if relu else None, write_gz=relu and need_res,
                                       scale=1.0 if fb is None else fb, fast=FAST_COLSUM, once=COLSUM_ONE_LAUNCH)
            gz = gz if relu else grad   # 不带 relu 时残差那一路的梯度就是 grad 本身
        else:
            gz = blas.relu_backward(grad, out, M * N) if relu else grad
            g = lh.to_half(gz, M * N)   # 只转一次,dx、dW 共用
        reuse = REUSE_HALF   # 关掉时照旧在这里取 half 副本(参数现转),要用到才取
        dx = None
        if x.requires_grad:   # px 不是 None 时 x 不是缩放的叶子(那种只有一条边),两样不会同时出现
            dx = unscaled(lh.matmul(g, w16 if reuse else _half(W), 1, M, K, N, trans_b=True, residual=px), M * K, fx)
        dW = _transposed_times(x16 if reuse else _half(x), g, 1, K, N, M, fw) if W.requires_grad else None
        if not fused:
            db = column_sum(gz, M, N, fb) if b.requires_grad else None
        grads = (dx, plus_pending(pending, first + 1, dW, K * N), plus_pending(pending, first + 2, db, N))
        if residual is None:
            return grads
        return (plus_pending(pending, 0, unscaled(gz if need_res else None, M * N, _factor(unscale_for, 0)), M * N),) + grads
    return out, out16, with_hints(backward)


def matmul(a, b, M, N, K):
    """a[M×K] @ b[K×N],返回 (结果 buffer, 反向闭包),由 layer4_autograd.matmul 包成 Tensor。"""
    return bmm(a, b, 1, M, N, K)


def layer_norm(x, gamma, beta, rows, cols):
    """LayerNorm 前向顺手写 half 副本(LN_HALF_COPY,由 layer4_transformer.layer_norm 调):返回 (y, mean, rstd, y16),
    前三样和 layer3_transformer.layer_norm 逐位相同,y16 和 to_half(y) 逐位相同(layer3_half.layer_norm)。"""
    return lh.layer_norm(x, gamma, beta, rows, cols)


def attention(h, residual, params, batch, heads, parents, records):
    """整段注意力合成一个节点(FUSE_ATTENTION,由 layer4_transformer.fused_attention 调;见模块说明「注意力合成一个节点」):
        out = residual + (softmax(Q·Kᵀ/√D, 因果)·V)·Wo + bo,Q = h·Wq + bq,K、V 同理,按 heads 个头分开算。
    params = (Wq, bq, Wk, bk, Wv, bv, Wo, bo),都是 Tensor;residual 可以是 None。parents 是去重之后的输入(调用方按
    (residual,) h、Wq、bq、Wk、bk、Wv、bv、Wo、bo 的顺序去掉重复的),records 是这个节点进不进计算图。
    返回 (结果的 float32 buffer, 反向闭包或 None),由调用方包成 Tensor。

    前向(n = B·H 组):h 的 half 副本(LayerNorm 顺手写的,或者这里现转)喂给 q、k、v 三个 Linear,结果只写 half、留在 [B·T × C]
    → 打分 S = Q·Kᵀ(float,(n, T, T))→ 因果 softmax 写 float 的 P(反向要用;不进计算图时、第 7 版 HALF_P 开着时不写)和 half 的
    P16 → O = P16·V,
    只写 half、直接写成并头之后的排布 → 输出投影加 bias、加残差(和 linear 同一个 kernel)。参数每次前向现转(规矩同 _half;
    FUSE_QKV 时四个一次转、三个 Linear 一次 launch)。FUSE_SCORES 时打分不写出去,并进 softmax(attention_softmax)。

    反向(grad 是结果收到的梯度):
      输出投影:g_o = half(grad)、dbo(linear_grad),dWo = Oᵀ·g_o(_transposed_times,拆不拆 K 照 SPLIT_K),残差收到 grad;
      dO = g_o·Woᵀ 只写 half(并头之后的排布);dP = dO·Vᵀ;dS = softmax 的反向,只写 half(FUSE_SCORES 时 dP 不写出去;
      HALF_P 时 softmax 反向的 y 是 P16);dV = P16ᵀ·dO,dQ = dS·K,dK = dSᵀ·Q,都直接写成 [B·T × C] 的 float(各自 Linear 的反向
      要 float,db 是按列和;HALF_DQKV 时只写 half,db 由这份 half 按列求和);
      v、k、q 三个 Linear 的反向依次做(和原来计算图倒着走时的顺序一样):g = half(d)、db,dW = h16ᵀ·g,
      h 的梯度 dh = ((已有的 + g_v·Wvᵀ) + g_k·Wkᵀ) + g_q·Wqᵀ:FUSE_DX 时一个 kernel 加完(matmul_half_nt_sum3),
      否则一路一路接着加(加法并进矩阵乘的 epilogue,matmul_half_nt_res)。
      BATCH_NODE_GRADS(第 6 版)时 dV、dK、dQ 先都算出来,三个的 g、db 一次 launch(linear_grad_x4),四个权重的拆 K 部分和
      留到最后一次加完(column_sum_x4);只在 Wq、bq、Wk、bk、Wv、bv、Wo 都要梯度、各只当一个角色时这样做,交出去的先后变了
      也不影响任何一个 Tensor 收到的梯度。
    和不合并(q、k、v、拆头、bmm、softmax、bmm、并头、proj 各自一个运算)比:第 7 版的 HALF_P、HALF_DQKV 关着时,每个 kernel 算的
    是同样的数,加法的先后也一样,逐位相同;开着时差在 softmax 反向的 y 舍入成了 half、q/k/v 的 bias 梯度由舍入成 half 的梯度求和
    (见模块说明「只存 half 的中间量」),其余照旧。HALF_P 在建图时读(前向写不写 float 的 P 由它定,反向跟着走)。
    不合并时各输入收到梯度的先后是 residual、Wo、bo,然后 v 的 Linear(h、Wv、bv)、k 的、q 的;这里按同样的先后加(同一个 Tensor
    当了好几个角色时也一样,比如 residual 就是 h),每个 Tensor 从 pending(它已经收到的)加起。
    backward() 的两个提示(with_hints,always=True:pending 总是交过来):unscale_for 的 1/S,只当了一个角色的输入并进产出它的
    那次运算(和 linear 一样:db、拆 K 的 dW 乘在求和的最后一轮,其余单独乘),当了几个角色的先加完再单独乘一次。
    节点内部一律用合并后的做法,不看 FUSE_GRAD 等六个开关(它们不改变数值);SPLIT_K、SPLIT_MAX_BLOCKS 照样起作用。
    闭包只捕获输入和前向留下的 half 副本、P、P16,不捕获结果。"""
    Wq, bq, Wk, bk, Wv, bv, Wo, bo = params
    rows, C = h.shape
    T, D, n = rows // batch, C // heads, batch * heads
    size = rows * C
    scale = 1.0 / math.sqrt(D)

    def wants(*ts):
        return any(t.requires_grad for t in ts)
    need_q, need_k, need_v = wants(h, Wq, bq), wants(h, Wk, bk), wants(h, Wv, bv)   # 不合并时 q、k、v 要不要梯度
    need_p = records and (need_q or need_k)            # softmax 的输出 P 要不要梯度(要的话前向留 float 的 P)
    need_o = need_p or (records and need_v)            # 并头之后的 O 要不要梯度(输出投影要不要算 dx)
    half_p = HALF_P   # 建图时读:前向留不留 float 的 P 由它定,反向跟着这时的决定走(建图之后再改开关不影响这张图)
    keep_p = need_p and not half_p                     # HALF_P 时 float 的 P 一律不写,softmax 的反向拿 P16 当 y
    h16 = _half(h)
    weights = (Wq, Wk, Wv, Wo)
    if FUSE_QKV and not any(W._parents for W in weights):   # 四个都是叶子(GPT 里总是):一次 launch 转完,不缓存
        wq16, wk16, wv16, wo16 = lh.to_half_x4([W.buf for W in weights], C * C)
        q16, k16, v16 = lh.linear_x3(h16, (wq16, wk16, wv16), (bq.buf, bk.buf, bv.buf), rows, C, C)
    else:
        wq16, wk16, wv16, wo16 = (_half(W) for W in weights)
        q16, k16, v16 = (lh.linear(h16, w16, rows, C, C, bias=b.buf, float_out=False)[1]
                         for w16, b in ((wq16, bq), (wk16, bk), (wv16, bv)))
    if FUSE_SCORES:
        p, p16 = lh.attention_softmax(q16, k16, batch, heads, T, D, scale, keep_float=keep_p)
    else:
        scores = lh.attention_scores(q16, k16, batch, heads, T, D)
        p, p16 = lh.causal_softmax(scores, n * T, T, scale, keep_float=keep_p)
        del scores
    o16 = lh.attention_mix(p16, v16, batch, heads, T, D, half_out=True)
    out, _ = lh.linear(o16, wo16, rows, C, C, bias=bo.buf, residual=None if residual is None else residual.buf)
    if not records:
        return out, None
    index = {id(t): i for i, t in enumerate(parents)}
    roles = {}   # 每个输入当了几个角色(h 算三个:v、k、q 三路的 dx 各一份)
    for t in ((residual,) if residual is not None else ()) + (h, h, h) + tuple(params):
        roles[id(t)] = roles.get(id(t), 0) + 1

    def backward(grad, unscale_for=None, pending=None):
        acc = {}       # 每个输入到目前为止的梯度(按 id):从 pending 起,按不合并时的先后加上每一份
        folded = set()  # 1/S 已经并进产出它的那次运算的输入
        for i, t in enumerate(parents):
            if _factor(pending, i) is not None:
                acc[id(t)] = pending[i]
        half_dqkv = HALF_DQKV   # 第 7 版:dV、dK、dQ 只写 half,v、k、q 的 db 由 half 按列求和

        def factor(t):
            """t 只当了一个角色、之前也没收到梯度时,1/S 交给产出它的那次运算(返回它);否则 None,最后再乘。"""
            f = _factor(unscale_for, index[id(t)])
            if f is None or roles[id(t)] != 1 or id(t) in acc:
                return None
            folded.add(id(t))
            return f

        def put(t, buf):   # add(已有的, 新的),和 backward() 自己相加的顺序一样
            if buf is not None:
                acc[id(t)] = buf if id(t) not in acc else blas.add(acc[id(t)], buf, t.size)

        def linear_grad(d, b):   # Linear 反向的第一遍:g = half(d),b 要梯度时顺手出 db(layer3_half.linear_grad)
            if not b.requires_grad:
                return lh.to_half(d, size), None
            f = factor(b)
            g16, _, db = lh.linear_grad(d, rows, C, scale=1.0 if f is None else f, fast=True, once=COLSUM_ONE_LAUNCH)
            return g16, db

        def half_bias_grad(g16, b):   # 第 7 版:梯度只存了 half,b 的梯度由这份 half 按列求和(1/S 照旧乘在最后一轮)
            if not b.requires_grad:
                return None
            f = factor(b)
            return lh.column_sum_half(g16, rows, C, 1.0 if f is None else f, once=COLSUM_ONE_LAUNCH)

        # 三路都在、h 要梯度、h 又不是哪个参数时(GPT 里总是),dh 的三次加法一个 kernel 做完(FUSE_DX);否则一路一路接着加。
        # 两种做法加法的先后一样((已有的 + v) + k) + q,逐位相同。
        chained = not (FUSE_DX and need_v and need_k and need_q and h.requires_grad and all(t is not h for t in params))
        # BATCH_NODE_GRADS(第 6 版):v、k、q 三个 Linear 的第一遍(转 half、db)一次 launch(layer3_half.linear_grad_x4),
        # 四个权重拆 K 之后的相加留到最后一次 launch(column_sum_x4)。每个数算法不变;变的只是 Wo、Wv、Wk 的梯度交出去的先后,
        # 所以只在这 7 个参数都要梯度、各自只当一个角色时这样做(当了几个角色的,梯度要按原来的先后加,见 put)。GPT 里总是。
        batched = (BATCH_NODE_GRADS and not chained and need_o
                   and all(t.requires_grad and roles[id(t)] == 1 for t in (Wq, bq, Wk, bk, Wv, bv, Wo)))
        split = _split_count(1, C, C, rows) if batched else 1   # 四个权重梯度形状一样,拆不拆一样
        parts_w = []   # 拆 K 之后还没相加的 (W, 部分和, 1/S 或 None)
        # 1. 输出投影(不合并时最先处理的那个 Linear):残差、Wo、bo
        go16 = dbo = None
        if need_o or Wo.requires_grad or bo.requires_grad:
            go16, dbo = linear_grad(grad, bo)
        if residual is not None and residual.requires_grad:
            put(residual, unscaled(grad, size, factor(residual)))
        if Wo.requires_grad:
            if split > 1:
                parts_w.append((Wo, lh.matmul(o16, go16, split, C, C, rows // split, trans_a=True), factor(Wo)))
            else:
                put(Wo, _transposed_times(o16, go16, 1, C, C, rows, factor(Wo), fast=True))
        put(bo, dbo)
        # 2. 注意力本身,再依次是 v、k、q 三个 Linear 的反向
        if need_o:
            do16 = lh.matmul(go16, wo16, 1, rows, C, C, trans_b=True, half_out=True)
            ds16 = None
            y = p16 if half_p else p   # softmax 反向的 y:HALF_P 时是舍入成 half 的权重(前向没写 float 的 P)
            if need_p and FUSE_SCORES:
                ds16 = lh.attention_softmax_backward(do16, v16, y, batch, heads, T, D, scale, y_half=half_p)
            elif need_p:
                dp = lh.attention_scores(do16, v16, batch, heads, T, D)
                ds16 = lh.causal_softmax_backward(y, dp, n * T, T, scale, y_half=half_p)
                del dp
            gs = []
            three = ((need_v, p16, do16, True, Wv, bv, wv16), (need_k, ds16, q16, True, Wk, bk, wk16),
                     (need_q, ds16, k16, False, Wq, bq, wq16))
            if batched:   # dV、dK、dQ 先都算出来,三个 Linear 的第一遍一次做完
                if half_dqkv:   # 第 7 版:dV、dK、dQ 只写 half,三个 db 由这三块 half 一次按列求和(launch 次数和原来一样)
                    g16s = [lh.attention_mix(a16, b16, batch, heads, T, D, trans_a=trans_a, half_out=True)
                            for _, a16, b16, trans_a, _, _, _ in three]
                    fs = [factor(b) for _, _, _, _, _, b, _ in three]
                    firsts = list(zip(g16s, lh.column_sum_half_x4(g16s, rows, C, [1.0 if f is None else f for f in fs],
                                                                  once=COLSUM_ONE_LAUNCH)))
                    del g16s
                else:
                    ds = [lh.attention_mix(a16, b16, batch, heads, T, D, trans_a=trans_a) for _, a16, b16, trans_a, _, _, _ in three]
                    fs = [factor(b) for _, _, _, _, _, b, _ in three]
                    firsts = lh.linear_grad_x4(ds, rows, C, [1.0 if f is None else f for f in fs], once=COLSUM_ONE_LAUNCH)
                    del ds
                for (_, _, _, _, W, b, w16), (g16, db) in zip(three, firsts):
                    gs.append((g16, w16))
                    if split > 1:
                        parts_w.append((W, lh.matmul(h16, g16, split, C, C, rows // split, trans_a=True), factor(W)))
                    else:
                        put(W, _transposed_times(h16, g16, 1, C, C, rows, factor(W), fast=True))
                    put(b, db)
            else:
                for need, a16, b16, trans_a, W, b, w16 in three:
                    if not need:
                        continue
                    if half_dqkv:   # 第 7 版:dV、dK、dQ 只写 half,db 由这份 half 按列求和
                        g16 = lh.attention_mix(a16, b16, batch, heads, T, D, trans_a=trans_a, half_out=True)
                        db = half_bias_grad(g16, b)
                    else:
                        d = lh.attention_mix(a16, b16, batch, heads, T, D, trans_a=trans_a)   # dV、dK、dQ,float [B·T × C]
                        g16, db = linear_grad(d, b)
                        del d
                    gs.append((g16, w16))
                    if h.requires_grad and chained:   # dh 接着加:matmul2d 的 epilogue 里加上 h 已有的梯度
                        acc[id(h)] = lh.matmul(g16, w16, 1, rows, C, C, trans_b=True, residual=acc.get(id(h)))
                    if W.requires_grad:
                        put(W, _transposed_times(h16, g16, 1, C, C, rows, factor(W), fast=True))
                    put(b, db)
            if not chained:
                acc[id(h)] = lh.matmul_nt_sum3([g for g, _ in gs], [w for _, w in gs], rows, C, C, residual=acc.get(id(h)))
        if parts_w:   # 四个权重的拆 K 部分和一次加完(和各自单独 column_sum 逐位相同,1/S 乘在这一轮)
            sums = lh.column_sum_x4([part for _, part, _ in parts_w], split, C * C,
                                    [1.0 if f is None else f for _, _, f in parts_w])
            for (W, _, _), dW in zip(parts_w, sums):
                put(W, dW)
        grads = []
        for i, t in enumerate(parents):
            g = acc.get(id(t))
            f = _factor(unscale_for, i)
            if g is not None and f is not None and id(t) not in folded:
                g = lh.scale(g, t.size, f)
            grads.append(g)
        return tuple(grads)
    return out, with_hints(backward, always=True)


def mlp(h, residual, params, parents, records):
    """MLP 合成一个节点(FUSE_MLP,第 7 版,由 layer4_transformer.fused_mlp 调;见模块说明「只存 half 的中间量」):
        out = residual + relu(h·W1 + b1)·W2 + b2
    params = (W1, b1, W2, b2),都是 Tensor;residual 可以是 None。parents 是去重之后的输入(调用方按 (residual,) h、W1、b1、W2、b2
    的顺序去掉重复的),records 是这个节点进不进计算图。返回 (结果的 float32 buffer, 反向闭包或 None),由调用方包成 Tensor。

    前向:h 的 half 副本(LayerNorm 顺手写的,或者这里现转),W1、W2 每次现转(规矩同 _half);fc 一次 launch,只写 half 的
    a16 = half(relu(h·W1 + b1))(linear_half_bias_relu_h16only;不合并时 fc 写 float 的输出外加这份 half 副本,float 那份只给反向
    当 relu 的掩码);out 加 bias、加残差(linear_half_bias_res),写 float。和不合并时的前向逐位相同(out 本来就拿 fc 的 half 副本乘),
    no_grad() 里也是(不合并时 no_grad() 里 fc 写 float、out 再把它转 half,数一样)。

    反向(grad 是结果收到的梯度),各输入收到梯度的先后照不合并时倒着走的顺序:先 out 那个 Linear(residual、W2、b2),再 fc(h、W1、b1):
      out:g16 = half(grad)、db2(linear_grad),dW2 = a16ᵀ·g16(_transposed_times,拆不拆 K 照 SPLIT_K),residual 收到 grad;
      fc:relu 的掩码一律是 a16 > 0(float 的输出没写)。HALF_DC 时 dc = g16·W2ᵀ 在矩阵乘的 epilogue 里套掩码、只写 half 的
        gz16(matmul_half_nt_relu16_h16only),db1 = gz16 按列求和(column_sum_half);关掉时照不合并的写法,dc 写成 float,
        linear_grad(…, y=a16, y_half=True) 套掩码、转 half、出 db1。dh = gz16·W1ᵀ(h 已经收到梯度时在 epilogue 里加上,
        matmul_half_nt_res),dW1 = h16ᵀ·gz16。
    和不合并(fc、out 两个融合的 Linear)比,数值上差两处,其余每个数逐位相同:
      * relu 的掩码是 half(y) > 0,不合并时是 y > 0:只在 0 < y ≤ 2⁻²⁵ 时不同(这些 y 舍入成 half 是 0,梯度被挡住;不合并时放行)。
      * HALF_DC 时 db1 由舍入成 half 的梯度(就是喂给 dW1、dh 的那份 gz16)求和,不合并时由 float 的梯度求和;每项差一次 half 舍入
        (相对 2⁻¹¹,非规格化区绝对 2⁻²⁵/S),分段和加法顺序不变。
    backward() 的两个提示照 attention:with_hints 标 always(pending 总是交过来),1/S 只当一个角色的输入并进产出它的那次运算,
    当了几个角色的先加完再单独乘。节点内部一律用前向转好的 half 副本(不看 REUSE_HALF)、不看 FUSE_GRAD 等六个开关(它们不改变数值);
    SPLIT_K、SPLIT_MAX_BLOCKS、COLSUM_ONE_LAUNCH 照样起作用。闭包只捕获输入和前向留下的 half 副本,不捕获结果。"""
    W1, b1, W2, b2 = params
    M, C = h.shape
    H = W1.shape[1]
    h16 = _half(h)
    w1_16, w2_16 = _half(W1), _half(W2)
    _, a16 = lh.linear(h16, w1_16, M, H, C, bias=b1.buf, relu=True, float_out=False)
    out, _ = lh.linear(a16, w2_16, M, C, H, bias=b2.buf, residual=None if residual is None else residual.buf)
    if not records:
        return out, None
    index = {id(t): i for i, t in enumerate(parents)}
    roles = {}   # 每个输入当了几个角色
    for t in ((residual,) if residual is not None else ()) + (h,) + tuple(params):
        roles[id(t)] = roles.get(id(t), 0) + 1
    need_a = h.requires_grad or W1.requires_grad or b1.requires_grad   # fc 那一路要不要梯度(不合并时 fc 的输出要不要梯度)
    size = M * C

    def backward(grad, unscale_for=None, pending=None):
        acc = {}        # 每个输入到目前为止的梯度(按 id):从 pending 起,按不合并时的先后加上每一份
        folded = set()  # 1/S 已经并进产出它的那次运算的输入
        for i, t in enumerate(parents):
            if _factor(pending, i) is not None:
                acc[id(t)] = pending[i]

        def factor(t):
            """t 只当了一个角色、之前也没收到梯度时,1/S 交给产出它的那次运算(返回它);否则 None,最后再乘。"""
            f = _factor(unscale_for, index[id(t)])
            if f is None or roles[id(t)] != 1 or id(t) in acc:
                return None
            folded.add(id(t))
            return f

        def put(t, buf):   # add(已有的, 新的),和 backward() 自己相加的顺序一样
            if buf is not None:
                acc[id(t)] = buf if id(t) not in acc else blas.add(acc[id(t)], buf, t.size)

        # 1. out(不合并时最先处理的那个 Linear):residual、W2、b2
        g16 = db2 = None
        if need_a or W2.requires_grad or b2.requires_grad:
            if b2.requires_grad:
                f = factor(b2)
                g16, _, db2 = lh.linear_grad(grad, M, C, scale=1.0 if f is None else f, fast=True, once=COLSUM_ONE_LAUNCH)
            else:
                g16 = lh.to_half(grad, size)
        if residual is not None and residual.requires_grad:
            put(residual, unscaled(grad, size, factor(residual)))
        if W2.requires_grad:
            put(W2, _transposed_times(a16, g16, 1, H, C, M, factor(W2), fast=True))
        put(b2, db2)
        # 2. fc:h、W1、b1
        if need_a:
            f = factor(b1) if b1.requires_grad else None
            s1 = 1.0 if f is None else f
            if HALF_DC:   # 第 7 版:dc 只写 half(掩码在 epilogue 里套),db1 由这份 half 按列求和
                gz16 = lh.matmul(g16, w2_16, 1, M, H, C, trans_b=True, half_out=True, relu_y16=a16)
                db1 = lh.column_sum_half(gz16, M, H, s1, once=COLSUM_ONE_LAUNCH) if b1.requires_grad else None
            else:         # dc 写成 float,再套掩码、转 half、出 db1(和不合并时一样,只是掩码读 half)
                dc = lh.matmul(g16, w2_16, 1, M, H, C, trans_b=True)
                gz16, _, db1 = lh.linear_grad(dc, M, H, y=a16, y_half=True, scale=s1, fast=True, once=COLSUM_ONE_LAUNCH)
                del dc
                db1 = db1 if b1.requires_grad else None
            if h.requires_grad:   # h 已经收到梯度时加法并进矩阵乘的 epilogue(add(已有的, 新的) 的顺序)
                prior = acc.get(id(h))
                if prior is None:
                    acc[id(h)] = unscaled(lh.matmul(gz16, w1_16, 1, M, C, H, trans_b=True), size, factor(h))
                else:
                    acc[id(h)] = lh.matmul(gz16, w1_16, 1, M, C, H, trans_b=True, residual=prior)
            if W1.requires_grad:
                put(W1, _transposed_times(h16, gz16, 1, C, H, M, factor(W1), fast=True))
            put(b1, db1)
        grads = []
        for i, t in enumerate(parents):
            g = acc.get(id(t))
            f = _factor(unscale_for, i)
            if g is not None and f is not None and id(t) not in folded:
                g = lh.scale(g, t.size, f)
            grads.append(g)
        return tuple(grads)
    return out, with_hints(backward, always=True)
