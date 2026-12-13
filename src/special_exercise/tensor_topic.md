# 面向 DeepSeek-V2-Lite 推理源码阅读的 PyTorch Tensor 高频操作

参考链接：https://docs.pytorch.org/docs/2.15/tensor_view.html (Tensor 视图)

[https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html) (view() 函数doc)

**预计至少 8 小时，可分次完成。** 每节先读预测题，再跑一次，在 [练习脚本](tensor_topic.py) 的 `# 练习 N` 处动手。能独立解释结果再继续，不按时长判断完成。示例断言不依赖个人练习。第 2、4 节会捕获预期错误，看到「验证通过」即可继续。

**复习索引**

| 需要查什么 | 语法与操作 |
|---|---|
| [1 · 内存寻址与布局](#内存寻址与布局) | `shape`、`ndim`、`numel()`、`dtype`、`device`、`element_size()`、`stride()`、`storage_offset()`、`data_ptr()`、`is_contiguous()` |
| [2 · 维度变换与复制](#维度变换与复制) | `view(*shape)`、`-1`、`reshape`、`transpose`、`permute`、`contiguous`、元组解包、`try/except/else` |

```bash
cd /home/zhutao/ai_coach_llm
source data/.venv-nf4/bin/activate
python src/special_exercise/tensor_topic.py --section 1
# 全部运行：python src/special_exercise/tensor_topic.py
```

下文行号指本机 Transformers 4.57.6 的 [模型实现](../../data/.venv-nf4/lib/python3.12/site-packages/transformers/models/deepseek_v2/modeling_deepseek_v2.py)；「入口」指 [run_nf4_chat.py](../run_nf4_chat.py)。入口选择 eager；练习只用 CPU 普通稠密 Tensor，不模拟 NF4 权重存储。

**先给轴命名，再读 dim。** B 批次、S 序列长度、C 隐藏宽度、H 头数、D 每头 Q/K 宽度、Dv 每头 V 宽度、W 词表大小。负轴号加上 `ndim` 就是正轴号。

| 当前布局 | dim=0 | dim=1 | dim=-2 | dim=-1 |
|---|---|---|---|---|
| IDs `[B,S]` | B | S | B | S |
| 隐藏状态 `[B,S,C]` | B | S | S | C |
| Q `[B,H,L,D]` | B | H | 查询位置 L | D |
| 分数 `[B,H,L,T]` | B | H | 查询位置 L | 键位置 T |

`dim` 的动作由 API 决定：`sum` 沿该轴累加，`cat` 沿该轴接长，`softmax` 沿该轴归一化且不改形状。`view(-1)` 的 -1 是推断长度，索引 `[-1]` 是取末项，都不是轴号。

## 1 · 从窗口地址看内存布局

[查阅：内存寻址与布局](#内存寻址与布局)

**先猜：** `int32_t x[3][4]` 按行填入 0…11，截取 `window = x[1:, 1:3]`。窗口第二行首元素离原数组起点几字节？离窗口首地址呢？

**场景与运行：** 在入口 52、67 行和模型 511 行观察 IDs 与 Embedding 时，先区分类型、位置和布局。运行 `python src/special_exercise/tensor_topic.py --section 1`，在 `layout()` 比较 `[3,4] → [2,2]`。这是布局探针，不是模型自己在读指针。

- `shape` 给出各轴边界，`ndim` 是轴数，`numel()` 是逻辑元素数。`dtype`、`device` 说明如何解释数据、数据在哪；`element_size()` 是单元素字节数。
- C 行优先矩阵中向下走一行跨 4 个元素，向右走一列跨 1 个。窗口没有重新分配行，故仍有原来的行距。`stride()` 与 `storage_offset()` 都以**元素**为单位。
- `is_contiguous()` 检查默认布局是否紧凑，不检查是否独占存储。逻辑字节数 `numel()*element_size()` 不一定等于访问跨度。

```c
// base 是 storage 起点，按字节寻址。先确认 0 <= i[k] < shape[k]。
long offset = storage_offset;
for (int k = 0; k < ndim; ++k) offset += i[k] * stride[k];
uint8_t *addr = base + offset * element_size;
```

**易错：** `data_ptr()` 已经指向当前视图的首元素，不能再加一次 `storage_offset()`。比较同时存活的非空 Tensor 的 `untyped_storage().data_ptr()` 能检查本例是否共用底层分配；共用不一定表示访问范围重叠。只比同一轮的地址差。

**动手 1：** 改看 `window[1,1]`。手算存储下标和两种字节偏移，再改 `row, col` 并用地址断言验证。

## 2 · 换轴和搬数据是两件事

[查阅：维度变换与复制](#维度变换与复制)

**先猜：** `[[0,1,2],[3,4,5]]` 转置后按逻辑行遍历，存储下标之间的增量恒定吗？把原矩阵首元素改成 99，哪些结果一起变？

**场景与运行：** `python src/special_exercise/tensor_topic.py --section 2`，观察 `dimensions()`。模型 357–374 行拆头；246–269、402–403 行将输出换轴、合头并投影。

| 操作 | shape / stride | 实际发生什么 |
|---|---|---|
| 原矩阵 | `[2,3] / (3,1)` | 一行三个元素 |
| `transpose(0,1)` | `[3,2] / (1,3)` | 交换两轴大小和步长，原存储未重排 |
| 转置后 `contiguous()` | `[3,2] / (2,1)` | 按新的逻辑行序复制；已满足布局时可直接返回自身 |

`view` 改形状必须能用原存储和新步长表达。例如两个非单例相邻轴合并时需满足 `stride[i] == size[i+1] * stride[i+1]`。本例转置后不能用一个固定步长走完，所以 `t.view(-1)` 报错。需要明确复制边界时用 `t.contiguous().view(-1)`；允许库选择时用 `reshape`，兼容就能共享，不兼容则复制。观察地址后再看写入实验，不要从 API 名猜是否复制。

```text
[B,S,H*D] → [B,S,H,D] → [B,H,S,D]    # 每个头独立拿到 S 行
 [1,3,4]     [1,3,2,2]    [1,2,3,2]
[B,H,S,Dv] → [B,S,H,Dv] → [B,S,H*Dv] # 同一位置的头放在一起
```

`transpose(1,2)` 交换两个轴，`permute(0,2,1,3)` 列出全部旧轴的新顺序。示例用 Dv=D 的连续 `result` 模拟内核输出；真实 V 不必与 Q 等宽。

**易错：** `reshape` 不替你交换轴。**动手 2：** 把 `result` 直接改成 `projection.shape`，和 `merged` 比较第一个位置的四个数，指出混进了哪个位置的数据。

## 3 · ID、隐藏向量与 Logits

**先猜：** `ids=[[2,0,2]]` 查 `[5,3]` 表，哪两行相同？对 `[1,3,5]` 的 logits，`-1` 和 `-1:` 哪个会保留三维？

**场景与运行：** `python src/special_exercise/tensor_topic.py --section 3`，看 `indexing()`。模型 483、511 行的 Embedding 把 `[B,S]` 映射到 `[B,S,C]`。示例 `table[ids]` 等价于逐个 ID 取一整行，整数数组高级索引产生新结果，不是说模型显式这样写。

- `[B,S,W]` 上 `x[:, -1, :] → [B,W]`，`x[:, -1:, :] → [B,1,W]`。前者 `unsqueeze(1)` 插入长度 1 的轴；后者 `squeeze(1)` 删除它。基本切片仍共享存储。
- `x[..., :n]` 保留所有前导轴，末轴取前 n 项（此处是词表列，不是前 n 个 Token）。
- 模型 615–616 行在 `lm_head` **之前**选择隐藏位置，再从 C 投影到 W。整数 `logits_to_keep=0` 保留全部，1 仅末位置；调试时看实际传参，不能由输入长度断定 logits 长度。
- 入口 85 行的 `out[0, ids.shape[1]:]` 在生成**之后**取第 0 条，从输入宽度开始读到末尾：`[B,S+新增数] → [新增数]`。这里是 ID，不是分数。

**易错：** 裸 `squeeze()` 还会删掉大小为 1 的 batch。**动手 3：** 改写生成结果切片，保留所有 batch，示例应得到二维的新增 ID。

## 4 · 每行一个均方值

**先猜：** `[2,3] * [2]` 会按行缩放吗？`bias` 改一个数后，`expand` 和 `repeat` 的第二行谁会变？

**场景与运行：** `python src/special_exercise/tensor_topic.py --section 4`，看 `broadcasting()`。从右向左对齐，缺轴视为 1；对应长度必须相同或一方为 1。`[2,3] + [1,3] → [2,3]` 等价于：

```c
for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
        y[i][j] = x[i][j] + bias[0][j]; // 每行都读同一行 bias
```

`expand` 把扩展轴步长设为 0，多个逻辑位置指向同一地址，不要当独立行写；`repeat` 复制数据。模型 188–191 行 RMSNorm 用 FP32 平方后沿 C 求均值，`[B,S,C] → [B,S,1]`，再广播乘回原形状。本例省掉 B 和学习权重，用 `sum / C` 交叉检查 `mean`。

**易错：** 去掉末轴后 `[2]` 对齐的是 3，不是 2；如果恰好是方阵，可能不报错却缩放了列。`keepdim=True` 让归约轴保留为 1。**动手 4：** 不重算均值，把 `wrong` 变成可按行广播的形式，与 `ms` 比较。

## 5 · 用最后一行验证 Decode

**先猜：** 已有三个历史 Token，当前查询位于绝对位置 3。它能看几个键？如果用一个左上对齐的 1×4 下三角矩阵作允许掩码，会错在哪里？

**场景与运行：** `python src/special_exercise/tensor_topic.py --section 5`。在 `attention()` 比较 `a*a` 与 `a@a` 的左上角：前者对应元素相乘，后者行与列点积。`@` 与 `torch.matmul` 对这里的输入等价。三维 `[H,L,D] @ [H,D,T]` 相当于循环 H；四维再套一层 B，前导轴可广播，最后两轴做矩阵乘。

```text
Q [B,H,L,D] @ K.transpose(-2,-1) [B,H,D,T] → Scores [B,H,L,T]
每个 (b,h,i,j) 对 D 个特征做点积；i 是查询位置，j 是键位置。
缩放 → masked_fill(禁用处, -inf) → softmax(dim=-1) → P [B,H,L,T]
P @ V [B,H,T,Dv] → [B,H,L,Dv]  # 沿 T 汇总各键对应的值
```

固定一个查询，候选键在最后一轴，所以对 T 归一化。检查每行和为 1、未来位置概率为 0。示例取 B=1、H=2、D=2、Dv=3，省略前两轴后：

| 阶段 | Q | K / V | Scores、二维 Mask、P 的末两轴 | 输出 |
|---|---|---|---|---|
| Prefill | 3×2 | 3×2 / 3×3 | 3×3 | 3×3 |
| Decode | 1×2 | 4×2 / 4×3 | 1×4 | 1×3 |

**易错：** `causal_attention()` 假定查询是键序列的后缀，用 `T-L+i` 作为绝对位置。二维布尔 Mask 广播到各头，True 表示屏蔽。模型 246–269 行 eager 路径是加性掩码、FP32 softmax；这里直接切随机 K/V 模拟已有历史，不做 MLA 投影、RoPE 或缓存管理。

**动手 5：** 用同一组随机数算完整四位置的输出，保留查询轴取末行，用 `assert_close` 和 `decode` 对照。

## 6 · 拆特征，接时间

**先猜：** 拆出来的 RoPE 部分首指针相比原 Q 前进多少个元素？追加一个 Token 时哪个轴增长？

**场景与运行：** `python src/special_exercise/tensor_topic.py --section 6`，看 `split_and_cache()`。模型 357–374 行对每头 Query 分段，Lite 的 `[B,H,S,192]` 沿 `-1` 拆为 128 非旋转和 64 RoPE。`torch.split` 返回视图；此处不做旋转，直接 `cat` 验证重建，值相同但存储不同。

模型 379 行调用缓存更新，514 行按条件创建 `DynamicCache`。教学中分别沿 `-2` 追加 K、V：`[1,2,3,2] + [1,2,1,2] → [1,2,4,2]`。这里的加号表示拼接。每次 `cat` 会重新物化结果，不代表所有缓存都复制历史。

**易错：** `stack` 要求同形且新建轴；两个 `[1,2,1,2]` 在轴 0 堆叠得到 `[2,1,2,1,2]`，不能代替时间追加。**动手 6：** 从 `keys` 保留最近两个位置，验证它们分别来自旧尾和新增项。

## 7 · 选词和选专家

**先猜：** 第一行 Router 原始分数为 `[0,4,1,2,3,7,5,6]`。最大的两个数和它们的列号分别是什么？softmax 后哪些量变了？

**场景与运行：** `python src/special_exercise/tensor_topic.py --section 7`，看 `selection()`。入口 72–83 行用贪心生成；例子忽略生成时的分数处理器，末位置 `[B,W]` 经 `argmax(-1)` 得到 `[B]` 词表 ID。

模型 66–90 行路由把 Token 展平后打分、softmax、选专家。教学用两个 Token、8 个专家、Top-2：`[2,8] → values [2,2], indices [2,2]`。前者是所选概率，后者是专家列号。按行读取 `selected[i,j] = probabilities[i,indices[i,j]]` 就是此处的 `gather`，输出跟索引同形。

**易错：** 不要用专家编号索引 Token 行。`gather` 是验证手段，不是断言真实分发如此实现；模型 117–156 行还有计数、排序、专家计算和加权汇总。**动手 7：** 用同一份 `indices` 回读 softmax 前的 `router`，核对两行结果。

## 验收：关掉输出，能否独立解释？

1. 给定窗口的 shape、stride、offset 和元素宽度，能否算出合法坐标的字节地址？
2. 为什么转置后打印顺序变了，却不需要搬数据？用哪两个证据验证？
3. 哪个步长条件阻止展平？何时需要 `contiguous()`，何时能省？
4. 为什么拆头后要换 S、H？直接合并为什么可能形状对、值错？
5. 为什么 `Q @ K.transpose(-2,-1)` 消去 D，留下 L、T？
6. 为什么 `softmax(-1)` 对键位置操作？Decode 时一行有几列？
7. 如何取最后位置的 logits，并按需要保留序列轴？与截取生成 ID 有何不同？
8. 如何用 `topk` 选专家，用 `gather` 回读并证明编号对应正确？

## 选读：回到下一次真实断点（不计时）

入口 67 行观测的是输入长度。以已有的 21 → 1 前向记录为线索，在模型 511、615–616 行分别记录 IDs、Embedding、投影前切片和 logits 的 shape、dtype、device。若首轮 IDs 是 `[1,21]`，Embedding 应为 `[1,21,C]`；若只投影末位置，则 logits 为 `[1,1,W]`。这是条件预测，不是本次 CPU 脚本测得的模型结果。

## Python 语法与 PyTorch Tensor 操作详解

### 内存寻址与布局

| 写法 | 读法 | 单位与用途 |
|---|---|---|
| `x.shape`、`x.ndim` | 属性：各轴长度、轴数 | 确定坐标范围；`len(x.shape) == x.ndim` |
| `x.dtype`、`x.device` | 属性：元素类型、设备 | 决定如何解释数据、在哪里访问 |
| `x.numel()`、`x.element_size()` | 方法：逻辑元素数、单元素大小 | 元素、字节/元素；相乘得到逻辑字节数 |
| `x.stride()`、`x.stride(k)` | 全部步长、沿轴 k 前进一步的跨度 | 元素，不是字节；其余坐标保持不变 |
| `x.storage_offset()` | 从存储起点到视图首元素的偏移 | 元素 |
| `x.untyped_storage().data_ptr()` | 脚本的 `base(x)`，底层存储起点 | 字节地址 |
| `x.data_ptr()` | 当前视图首元素地址 | 已计入 `storage_offset()` |
| `x.is_contiguous()` | 默认内存格式下是否连续 | 与是否独占存储无关 |

**属性和方法。** `x.shape` 直接取值；`x.stride` 是绑定到 x 的方法，`x.stride()` 才返回步长元组。`x.stride(0)` 只取其中第 0 项。这里的 0 是轴号，不是第 0 行的地址。

**先选起点，再算偏移。** 对普通非空稠密 Tensor，设 `E = x.element_size()`，合法坐标为 `i`。下面两个式子计算同一个字节地址：

```text
relative = Σ i[k] × x.stride(k)                  # 相对视图首元素，单位：元素
addr = base(x) + (x.storage_offset() + relative) × E
     = x.data_ptr() + relative × E                # 不再加 storage_offset
```

若 C 指针已经是 `int32_t *`，下标运算会自动乘元素宽度；只有按字节地址计算时才显式乘 E。

**窗口的行距为什么还是 4？** `layout()` 的原数组每行 4 个 `int32`。`window = x[1:, 1:3]` 只改变可见范围，没有搬动下一行。窗口的 `shape=(2,2)`，但 `stride=(4,1)`，首元素在存储下标 5。

| 访问位置 | 存储下标 | 距存储起点 | 距窗口首地址 |
|---|---|---|---|
| `window[0,0]` | 5 | 20 B | 0 B |
| `window[1,0]` | 5 + 1×4 + 0×1 = 9 | 36 B | 16 B |

四个逻辑元素共 16 B，但从下标 5 到 10 的覆盖范围是 24 B，中间隔着两项。若从窗口首地址直接连续复制 16 B，会读到下标 5、6、7、8，而不是 5、6、9、10。比较 `base` 能看出本例共享分配；比较 `data_ptr()` 只能看出起点是否相同。

官方参考：[Tensor 属性与方法](https://docs.pytorch.org/docs/stable/tensors.html) · [stride](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.stride.html) · [storage_offset](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.storage_offset.html) · [data_ptr](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.data_ptr.html)

### 维度变换与复制

| 写法 | 参数与维度变化 | 普通稠密 Tensor 的存储行为 |
|---|---|---|
| `x.view(*shape)` | 每个尺寸指定一个目标轴；最多一个 `-1` 用于推算长度 | 必须共享，布局不兼容就报错 |
| `x.reshape(*shape)` | 同样指定目标形状，按当前逻辑顺序取元素 | 可以共享，也可以复制，不应依赖哪一种 |
| `x.transpose(i,j)` | 交换轴 i、j 的长度与步长 | 共享存储 |
| `x.permute(0,2,1,3)` | 依次列出每个新轴取自哪个旧轴 | 共享存储，四维时此例等价于交换轴 1、2 |
| `x.contiguous()` | 保留形状和坐标对应的值，得到默认连续布局 | 已连续则返回自身，否则复制 |

**`-1` 指的是长度还是轴？** 签名里的 `*shape` 表示可传多个尺寸；调用时 `x.view(3, -1)` 对 12 个元素推算出 `(3,4)`。`view(-1)` 只指定一个目标轴，因此请求展平。相比之下，`stride(-1)` 的参数是轴号，表示查询末轴步长。推算出长度并不保证能创建视图。

**从寻址判断能否展平。** 一维视图需要满足 `offset(i) = start + i × stride`。只看元素数或连续性都不足以解释以下差异：

| 来源 | 按逻辑顺序访问的存储下标 | `view(-1)` |
|---|---|---|
| 连续的 `[2,3]` | 0、1、2、3、4、5 | 步长 1 |
| 上一行的转置 | 0、3、1、4、2、5 | 增量交替为 +3、−2，失败 |
| `[3,4]` 原矩阵隔列取值 `x[:, ::2]` | 0、2、4、6、8、10 | 非连续，但步长固定为 2，成功 |

`dimensions()` 中改写 `x[0,0]` 后，转置视图和原矩阵的展平视图一起变；已连续化的转置副本和转置后 `reshape(-1)` 的副本不变。`assert_close` 比较结果，默认不检查步长，也不能证明共享存储。

**拆头与合头：追踪同一个 Token。** 这里从 Query 投影结果开始，不是 Embedding 查表。取 B=1、S=3、H=2、D=2。A、B、C 在存储列中表示三块不同的分配。

| 结果 | 轴语义与 shape | stride | 存储 |
|---|---|---|---|
| `projection` | `[B,S,H*D]` `(1,3,4)` | `(12,4,1)` | A |
| `split`：拆头 | `[B,S,H,D]` `(1,3,2,2)` | `(12,4,2,1)` | A |
| `q`：交换 S、H | `[B,H,S,D]` `(1,2,3,2)` | `(12,2,4,1)` | A |
| `result`：模拟紧凑输出 | `[B,H,S,D]` `(1,2,3,2)` | `(12,6,2,1)` | B，第一次复制 |
| `restored`：换回 S、H | `[B,S,H,D]` `(1,3,2,2)` | `(12,2,6,1)` | B |
| `restored.contiguous()` | `[B,S,H,D]` `(1,3,2,2)` | `(12,4,2,1)` | C，第二次复制 |
| `merged`：合头 | `[B,S,H*D]` `(1,3,4)` | `(12,4,1)` | C |

`result` 中同一头的各个位置相邻。直接改变形状会把同一头的相邻 Token 分到一组；合头需要的是同一 Token 的不同头。先把 H 移到 D 旁边，再检查能否合并：`restored` 的 H 步长为 6，而紧接两个 D 元素只需跨 2，所以本例必须重排。先换轴再 `reshape` 也能完成这次复制。

这里第一次复制是为了模拟内核输出。若直接令 `result = q`，两次换轴抵消，第二次 `contiguous()` 也无需复制。真实 Attention 中间有计算，不能据此删去模型操作。

**读懂练习里的 Python 控制流。**

| 写法 | 执行规则 |
|---|---|
| `for name, tensor in pairs:` | 每轮把一对值解包到两个变量；只有缩进更深的语句属于循环体 |
| 与 `for` 同级的 `try:` | 循环正常结束后执行一次，不会捕获此前循环里的异常 |
| `except RuntimeError as error:` | 捕获该 `try` 内匹配的异常，把异常对象绑定到 `error` |
| `else:` | 属于这条 `try`；尝试正常完成才进入。本例预期展平失败，所以成功时反而抛出 `AssertionError` |

官方参考：[view](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html) · [reshape](https://docs.pytorch.org/docs/stable/generated/torch.reshape.html) · [transpose](https://docs.pytorch.org/docs/stable/generated/torch.transpose.html) · [permute](https://docs.pytorch.org/docs/stable/generated/torch.permute.html) · [contiguous](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.contiguous.html) · [Python 复合语句](https://docs.python.org/zh-cn/3/reference/compound_stmts.html)

### 3 · 索引与查表

### 4 · 广播与归约

### 5 · Attention

### 6 · 拆分与拼接

### 7 · Token 与专家选择

## 参考答案（做完再展开）

1 · 两个起点

窗口起点为元素 5，`[1,0]` 在 9，距原点 36 B、距窗口 16 B。改成 `row, col = 1, 1` 后下标为 `5+4+1=10`，距两处分别 40 B、20 B。



2 · 形状正确但顺序错误

转置遍历 0,3,1,4,2,5，增量不恒定。改写后 `t`、`alias` 跟着变，`packed`、`flat` 不变。

```python
bad = result.reshape(projection.shape)
assert bad[0, 0].tolist() == [0, 1, 4, 5]  # 头 0 的位置 0、1
assert merged[0, 0].tolist() == [0, 1, 2, 3]  # 位置 0 的两个头
```



3 · 保留 batch

查表位置 0、2 相同。`-1:` 留下长度 1，`-1` 去轴。

```python
new_ids = out[:, ids.shape[1]:]
assert new_ids.tolist() == [[4, 1]]
```



4 · 让末轴广播

`[2]` 对不上末轴 3。只有 `expanded` 跟随原 bias 改变。

```python
fixed = wrong.unsqueeze(-1)  # [2,1]
torch.testing.assert_close(fixed, ms)
```



5 · 四个键都可见

左上对齐只留下第 0 列。绝对位置 3 可以读取 0…3，完整计算最后一行也如此。

```python
full = causal_attention(q, k, v)
torch.testing.assert_close(full[:, :, -1:, :], decode)
```



6 · 末两项

RoPE 起点前进 128 个元素；增长的是倒数第二轴。

```python
recent = keys[..., -2:, :]
torch.testing.assert_close(recent[..., :1, :], old_k[..., -1:, :])
torch.testing.assert_close(recent[..., 1:, :], new_k)
```



7 · 分数和编号

第一行列号为 5、7。此例 softmax 改变数值但不改变排列。

```python
raw = router.gather(-1, indices)
assert raw.tolist() == [[7., 6.], [8., 7.]]
```
