# DeepSeek-V2-Lite 学习计划

> 目标：通过工程实践、源码阅读和 AI 辅助开发，深入理解现代 LLM 的架构及推理过程，并最终独立实现一个简化版的 DeepSeek-V2-Lite 推理框架。

- **项目类型**：个人 LLM 架构学习项目
- **核心模型**：DeepSeek-V2-Lite-Chat
- **主要开发语言**：Python
- **核心计算框架**：PyTorch
- **学习方式**：源码阅读 + 实际运行 + 算法实现 + 差分测试
- **预计周期**：第一阶段 2～3 周，整体初步计划 3～4 个月
- **性能优化目标**：暂不以底层算子优化为目标，重点理解算法、数据流、Tensor Shape 和计算量级

---

## 1. 项目背景与学习目标

### 1.1 背景

本项目希望以 DeepSeek-V2-Lite 为起点，系统学习现代大语言模型（LLM）的架构和推理过程。

学习者具备约 20 年软件工程经验，主要背景为网络软件、Linux 内核、驱动、DPDK 和高性能网络应用开发。

对 Python 有一定基础，但不是 Python 专家；对 Transformer 和 LLM 已有初步了解，目前正在学习 DeepSeek 系列模型的内部架构。

本项目不以成为深度学习算法专家、CUDA 算子开发专家为目标，而是希望通过工程实践掌握 LLM 的核心架构和推理原理。

### 1.2 核心目标

最终希望具备以下能力：

1. 能够理解现代 LLM 的整体架构和推理流程。
2. 能够阅读模型源码，理解各个模块的调用关系和计算过程。
3. 能够理解核心算法的数学原理、输入输出和 Tensor Shape。
4. 能够估算核心算法的计算量级和显存占用。
5. 能够使用 PyTorch 独立实现 LLM 的核心算法。
6. 能够利用原始模型权重，构建一个简化版推理框架。
7. 能够通过差分测试验证自己的实现与参考实现的一致性。
8. 能够进一步理解 GPU 计算、显存、KV Cache、Batch 和网络传输对推理性能的影响。

### 1.3 学习原则

遵循以下原则：

- 先完整运行模型，再深入研究内部架构。
- 先建立完整的推理心智模型，再深入每个算法。
- 先理解算法和 Tensor Shape，再考虑性能优化。
- 使用 PyTorch Eager 作为主要算法实现方式。
- 使用 Transformers 作为参考实现。
- 不以 CUDA Kernel、Triton 或算子融合为当前学习目标。
- 使用 AI 辅助源码阅读、算法分析、代码实现和测试。
- 所有重要技术结论都通过实验或源码验证。
- 学习笔记由本人维护，AI 负责技术审查和纠错。

---

## 2. 硬件与开发环境原则

机器配置会随主机、容器、驱动和软件环境变化，不能作为学习目标的固定前提。本机和远端环境的具体实测结果及未确认事项统一记录在 [docs/test_env.md](docs/test_env.md)；该文件是带日期的环境快照，切换环境或升级驱动后必须重新检查，不能沿用旧结果。

### 2.1 环境使用原则

- 先核对当前可见的 CPU、内存、磁盘、GPU、驱动、Python 和 PyTorch 状态，再决定运行方式。
- 先做源码阅读、算法推导和小型随机 Tensor 实验；只有满足当前实验资源要求后，才运行量化模型或完整模型。
- GPU 任务必须实际验证设备、驱动、显存和 PyTorch 计算可用性；不能只根据设备名称或历史配置推断。
- 软件版本以当前机器的兼容性为准，在隔离环境中安装并记录版本，不为追求文档中的固定版本而破坏已有环境。
- 远端服务器是可选的参考算力来源；只有重新核验远端可访问性、GPU 和软件环境后，才将其用于 BF16 基线或性能测量。

### 2.2 按资源能力安排任务

| 任务 | 环境要求与安排 |
|---|---|
| 源码阅读、数学推导、Shape 分析 | 不依赖 GPU，可在当前可用开发环境完成 |
| 核心算法单元测试 | 先用小型随机 Tensor；CPU 即可验证功能，GPU 可用后再比较设备执行 |
| 量化模型推理 | 先确认 GPU/后端可用，再按实际可用显存和模型格式选择量化方案；资源不足时改用合适的远端环境或暂缓，不将某个固定 GPU 型号作为前提 |
| BF16 参考推理与完整模型差分 | 使用经核验且资源足够的 GPU 环境；先以短上下文、Batch Size 1 评估显存，再逐步扩展 |
| Prefill / Decode 与吞吐性能测试 | 在固定且记录完整的设备、软件、模型和输入条件下开展；结果只对该环境快照有效 |

### 2.3 环境与实验记录

每次重要实验应记录对应环境快照、模型 revision、Tokenizer、软件版本、精度、输入和关键运行参数。环境变化只影响任务顺序和可运行规模，不改变本计划的学习目标、算法范围及差分测试原则。

---

## 3. 模型选择

### 3.1 第一阶段选择 DeepSeek-V2-Lite-Chat

官方模型：

- [DeepSeek-V2-Lite-Chat](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat)
- [DeepSeek-V2-Lite Base](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite)
- [DeepSeek-V2 官方 GitHub](https://github.com/deepseek-ai/DeepSeek-V2)
- [DeepSeek-V2 技术论文](https://arxiv.org/abs/2405.04434)

优先选择 Chat 版本。

原因：

1. 可以直接使用中文对话进行实验。
2. 可以学习 Chat Template。
3. 可以观察对话中的特殊 Token。
4. 便于验证 Tokenizer、Prefill、Decode 和输出过程。

Base 版本作为后续补充，用于研究原始 next-token prediction。

第一阶段不同时维护两个模型基线。

### 3.2 DeepSeek-V2-Lite 主要架构参数

以下是学习时需要重点关注的参数，实际实验以固定版本的 `config.json` 为准。

| 参数 | 配置 |
|---|---:|
| 总参数量 | 约 15.7B |
| 每 Token 激活参数 | 约 2.4B |
| Transformer 层数 | 27 |
| Hidden Size | 2048 |
| Attention Heads | 16 |
| Head Dimension | 128 |
| KV Latent Dimension | 512 |
| Decoupled Q/K Head Dimension | 64 |
| Routed Experts | 64 |
| 每 Token 激活 Routed Experts | 6 |
| Shared Experts | 2 |
| Expert Intermediate Size | 1408 |
| 最大上下文长度 | 32K |

特别注意：

- 第一层使用 Dense FFN。
- 后续层使用 MoE。
- 使用 MLA（Multi-Head Latent Attention）。
- V2-Lite 的 Query 没有使用低秩压缩。
- KV 使用低秩压缩。
- MoE 包含 Shared Experts 和 Routed Experts。

这些特征是本项目重点学习的内容。

---

## 4. 技术路线

### 4.1 主要技术选型

| 技术 | 用途 | 优先级 |
|---|---|---|
| Python | 选择当前 PyTorch / Transformers 组合支持的版本 | 必须 |
| PyTorch Eager | 算法实现 | 必须 |
| Hugging Face Transformers | 参考模型实现 | 必须 |
| llama.cpp | 在设备、后端和显存条件适合时运行量化模型 | 可选 |
| GGUF | 量化模型格式之一，是否采用按实际运行路径决定 | 可选 |
| Accelerate | 模型加载和设备管理；按参考实现需要选用 | 按需 |
| Jupyter | 算法实验和可视化 | 推荐 |
| SGLang | 后续推理性能研究 | 后期 |
| vLLM | 后续推理性能研究 | 后期 |
| Triton / CUDA | 底层算子研究 | 暂不安排 |

### 4.2 为什么选择 PyTorch Eager？

PyTorch Eager 允许逐步执行 Tensor 运算，适合学习和调试。

例如：

```python
def forward(self, x):
    # x: [batch, seq_len, hidden_size]

    q = self.wq(x)
    compressed_kv = self.wkv(x)

    print("x:", x.shape)
    print("q:", q.shape)
    print("compressed_kv:", compressed_kv.shape)

    # 后续进行 RoPE、Attention 等计算
```

可以直接观察：

- 矩阵乘法的输入和输出。
- Head 拆分过程。
- Tensor 维度变化。
- RoPE 的输入输出。
- KV Cache 的结构。

当前阶段不需要自己编写 CUDA Kernel。

### 4.3 Transformers 的定位

Transformers 是参考实现，不是自己的学习框架。

项目采用两套实现：

1. 官方 Transformers 实现：作为 Reference Implementation。
2. 自己编写的 PyTorch 实现：用于理解算法和验证架构。

最终通过差分测试比较两套实现。

---

## 5. 总体学习路线

整个学习项目划分为四个阶段。

### 阶段一：跑通完整推理，建立整体心智模型

预计时间：2～3 周。

目标：

最终在经核验且资源适配的计算环境中完整运行 DeepSeek-V2-Lite，理解从 Prompt 输入到最终生成 Token 的整个过程。当前可用环境不足时，先推进源码和小型实验；完整推理仍是本阶段目标，但不假定必须在某一台固定机器上完成。

主要任务：

1. 在当前可用计算环境中配置兼容的 Python 与 PyTorch；先完成最小框架验证。
2. 环境满足模型推理要求后，选择合适的量化模型运行路径；资源不满足时使用已核验的替代环境或暂缓。
3. 只有远端参考环境经独立验证后，才运行 BF16 参考模型。
4. 理解 Tokenizer。
5. 理解 Chat Template。
6. 观察 Token ID。
7. 观察 Embedding 输出。
8. 观察 Transformer Layers。
9. 观察最终 Logits。
10. 理解 Prefill 和 Decode。
11. 理解 KV Cache。

交付成果：

- 经核验的模型运行环境快照，或对当前资源阻塞项的记录。
- 一张完整的模型推理流程图。
- 一份模型配置参数记录。
- 一份核心 Tensor Shape 记录。
- 一份 Prefill / Decode 过程说明。

验收标准：

能够独立解释：

```text
User Prompt
    |
    v
Chat Template
    |
    v
Tokenizer
    |
    v
Token IDs
    |
    v
Embedding
    |
    v
Transformer Layers
    |
    +-- MLA
    |
    +-- MoE / FFN
    |
    +-- Residual
    |
    +-- RMSNorm
    |
    v
Final Norm
    |
    v
LM Head
    |
    v
Logits
    |
    v
Sampling / Greedy Decoding
    |
    v
Next Token
    |
    v
Decode Loop
```

### 阶段二：阅读源码，自己实现核心算法

预计时间：4～6 周。

核心目标：

不再只观察模型运行，而是开始自己实现模型内部算法。

重点算法：

| 算法 | 学习内容 |
|---|---|
| RMSNorm | 归一化计算 |
| RoPE | 旋转位置编码 |
| MLA | 低秩 KV 表示、Attention 计算 |
| Causal Attention | 因果注意力 |
| DeepSeekMoE | Expert 选择和计算 |
| Router | Top-K 路由和权重 |
| SwiGLU | FFN 激活计算 |
| Residual Connection | 残差连接 |
| KV Cache | 缓存数据结构 |
| Sampling | Token 选择策略 |

每个算法统一采用以下学习模板：

1. 算法解决什么问题？
2. 输入 Tensor 是什么？
3. 输入和输出的 Shape 是什么？
4. 数学公式是什么？
5. 具体计算过程是什么？
6. 计算量级是多少？
7. 对应源码在哪里？
8. 如何用 PyTorch 实现？
9. 如何验证自己的实现？

交付成果：

- 核心算法的独立 PyTorch 实现。
- 对应的单元测试。
- 每个算法的 Shape 和计算量分析。
- 对应官方源码的位置和调用关系。

### 阶段三：实现自己的简化推理框架

预计时间：3～5 周。

目标：

使用官方模型权重，完成自己的简化版 DeepSeek-V2-Lite 推理。

建议模块：

```text
my_llm/
    |
    +-- config.py
    |
    +-- tokenizer.py
    |
    +-- embedding.py
    |
    +-- layers/
    |      |
    |      +-- rms_norm.py
    |      +-- rope.py
    |      +-- mla.py
    |      +-- moe.py
    |      +-- decoder_layer.py
    |
    +-- model.py
    |
    +-- kv_cache.py
    |
    +-- generation.py
    |
    +-- tests/
```

主要任务：

1. 实现 Embedding。
2. 实现 Transformer Layer。
3. 实现 MLA。
4. 实现 MoE。
5. 实现 Residual 和 RMSNorm。
6. 实现模型前向计算。
7. 加载原始模型权重。
8. 实现 Prefill。
9. 实现 KV Cache。
10. 实现 Decode。
11. 实现 Greedy Decoding。
12. 与官方模型逐层对比。

初期不要求：

- 高并发。
- Continuous Batching。
- CUDA Kernel。
- Tensor Parallel。
- Pipeline Parallel。
- 分布式 Expert Parallel。

交付成果：

一个能够加载 DeepSeek-V2-Lite 原始权重，并完成基本推理的简化框架。

### 阶段四：性能分析和现代模型扩展

预计时间：3～4 周起步，后续持续学习。

主要研究内容：

- GPU 显存占用。
- 权重存储和带宽。
- Prefill 性能。
- Decode 性能。
- KV Cache 占用。
- Batch Size 对吞吐量的影响。
- MoE Expert 分布。
- Expert Load Balance。
- Continuous Batching。
- GPU 计算和网络传输。
- SGLang / vLLM 推理架构。

随后学习：

1. DeepSeek-V3。
2. DeepSeek-V4.1 Flash。
3. GLM-5.3。

学习重点从基础 Transformer 转向不同模型的架构创新、推理调度和性能优化。

---

## 6. 推理正确性验证方案

本项目不依赖固定自然语言输出作为主要正确性判断标准。

语言模型是概率模型，即使使用 Greedy Decoding，也不能保证任意 Prompt 产生预先指定的自然语言输出。

推荐采用 Differential Testing（差分测试）。

### 6.1 算法单元测试

单独验证：

- RMSNorm。
- RoPE。
- MLA。
- Attention。
- MoE。
- KV Cache。

使用随机输入、小型 Tensor 和人工构造的权重。

检查：

- Tensor Shape。
- 数据类型。
- 数值。
- 边界条件。

### 6.2 模型差分测试

使用同一份权重、相同输入和相同计算精度。

分别执行：

- 官方 Transformers 实现。
- 自己的 PyTorch 实现。

比较：

| 对象 | 验证内容 |
|---|---|
| Embedding | 输出数值 |
| Q Projection | 输出数值 |
| KV Compression | 输出数值 |
| RoPE | 输出数值 |
| Attention | 输出数值 |
| MoE | 输出数值 |
| Residual | 输出数值 |
| Layer Output | 输出数值 |
| Final Logits | 输出数值 |

示例：

```python
torch.testing.assert_close(
    reference_output,
    my_output,
    rtol=1e-3,
    atol=1e-4
)
```

具体容差需要根据数据类型、计算顺序和实现方式调整。

### 6.3 端到端测试

固定：

- 模型版本。
- Tokenizer。
- Prompt Token IDs。
- Chat Template。
- 数据类型。
- Attention Mask。
- Greedy Decoding。

比较两套实现的：

- Final Logits。
- 每一步预测的 Token。
- 最终生成结果。

注意：Logits 接近不代表 Argmax 一定相同。如果最大两个 Logits 非常接近，微小数值误差也可能改变最终 Token。

### 6.4 小模型验证

在完整 16B 模型验证之前，先建立一个小型测试模型：

- 2 层 Transformer。
- Hidden Size = 16。
- 2 个 Attention Heads。
- 4 个 Experts。

使用人工构造的权重和输入，先验证核心算法的正确性。

这样能够降低调试复杂度。

---

## 7. 第一阶段详细执行计划

第一阶段是整个项目的基础，优先完成以下里程碑。

### M1：核验当前环境，建立可复现的最小运行链路

- [ ] 按 [docs/test_env.md](docs/test_env.md) 的复查建议采集当前环境快照；环境变化时更新快照。
- [ ] 确认本次使用的 GPU 型号、显存、驱动状态和可用计算后端；无法确认时，不将 GPU 推理列为当前必做项。
- [ ] 选择当前系统支持的 Python 版本，在独立 Virtual Environment 中安装依赖；不要求为了计划而固定使用 Python 3.11。
- [ ] 根据实测设备和驱动选择匹配的 PyTorch 与计算后端。
- [ ] 验证 PyTorch 导入；若 GPU 可用，再用最小张量运算确认实际 GPU 执行。
- [ ] 若 GPU 条件尚未满足，先完成源码阅读及小型 CPU / 随机 Tensor 实验，暂缓完整模型下载与推理。
- [ ] GPU 验证通过后，根据可用显存选择量化推理方案；若本机资源不满足，先核验可用的远端计算环境，或继续做不依赖完整模型的算法学习。
- [ ] 在确认资源足够且运行路径可行后，再固定模型 revision、Tokenizer 和软件版本，并尝试完成中文对话。
- [ ] 如使用远端 BF16 参考环境，单独记录并验证该环境的 GPU、显存、软件版本和访问状态。

验收标准：

有一份准确标注“已确认 / 未确认”的环境快照；完成当前环境支持的最小 PyTorch 验证。GPU 或模型推理暂不可用时，明确记录阻塞项和可继续开展的 CPU/源码学习任务，不把未验证的模型运行写成已完成，也不因此阻塞后续不依赖 GPU 的学习。

### M2：理解 Tokenizer 和模型输入输出

- [ ] 阅读 Tokenizer 文件。
- [ ] 理解词表。
- [ ] 理解 Token ID。
- [ ] 理解 Chat Template。
- [ ] 打印完整 Prompt Token IDs。
- [ ] 理解 Embedding。
- [ ] 打印 Embedding Shape。
- [ ] 理解 LM Head。
- [ ] 打印 Logits Shape。
- [ ] 理解 Greedy Decoding。

验收标准：

能够解释输入文本如何变成 Token ID，最终如何产生下一个 Token。

### M3：理解 Transformer 内部结构

- [ ] 阅读 config.json。
- [ ] 阅读 modeling_deepseek.py。
- [ ] 定位模型入口。
- [ ] 定位 Transformer Layer。
- [ ] 理解 27 层结构。
- [ ] 区分 Dense FFN 和 MoE。
- [ ] 定位 MLA。
- [ ] 定位 Router 和 Expert。
- [ ] 观察每层 Hidden States。
- [ ] 记录主要 Tensor Shape。

验收标准：

能够画出完整的 Transformer Layer 内部结构图，并解释各个模块的职责。

### M4：理解 Prefill、Decode 和 KV Cache

- [ ] 研究 Prefill。
- [ ] 研究 Decode。
- [ ] 理解 Causal Attention Mask。
- [ ] 理解 KV Cache 的作用。
- [ ] 观察 Prefill 阶段的 Tensor Shape。
- [ ] 观察 Decode 阶段的 Tensor Shape。
- [ ] 观察每轮生成的 Token。
- [ ] 记录 KV Cache 的结构和大小。
- [ ] 对比 Prefill 和 Decode 的计算过程。

验收标准：

能够完整解释一次推理请求的生命周期，包括 Prefill、Decode 和结束条件。

---

## 8. 源码阅读顺序

优先阅读官方 DeepSeek-V2 模型源码，不从整个 Transformers 项目开始。

参考：

https://github.com/deepseek-ai/DeepSeek-V2

重点文件：

| 文件 | 内容 |
|---|---|
| configuration_deepseek.py | 模型配置 |
| modeling_deepseek.py | 模型核心实现 |
| config.json | 模型超参数 |
| Tokenizer 文件 | 词表和 Tokenizer |
| Generation Config | 生成参数 |

建议阅读顺序：

1. DeepseekV2ForCausalLM：模型最外层入口。
2. DeepseekV2Model：Embedding 和 Transformer 层组织。
3. DeepseekV2DecoderLayer：单层结构。
4. DeepseekV2Attention：MLA。
5. DeepseekV2MoE：MoE 和 Expert。
6. DeepseekV2RMSNorm：归一化。
7. Rotary Embedding：RoPE。

具体类名和代码组织以固定版本的源码为准。

特别关注：

- `q_lora_rank` 配置。
- KV Latent Dimension。
- Attention Head Dimension。
- RoPE 作用的位置。
- MoE Expert 的选择方式。
- KV Cache 的存储方式。

---

## 9. 学习笔记管理

笔记由本人手动维护，不依赖公司账户。

笔记工具暂时未决定，考虑：

- 语雀个人空间。
- 飞书个人空间。
- Markdown 文件作为可迁移备份。

核心原则：

笔记内容归个人，工具只是载体。

每个算法的笔记建议包含：

1. 算法目的。
2. 数学原理。
3. 输入输出。
4. Tensor Shape。
5. 计算量级。
6. 源码位置。
7. 实现代码。
8. 实验结果。
9. 容易出错的地方。
10. 尚未理解的问题。

### AI 的协作职责

AI 负责：

- 引导学习。
- 解释数学公式。
- 分析源码。
- 辅助 PyTorch 实现。
- 设计测试用例。
- 审查学习笔记。
- 检查 Tensor Shape。
- 检查计算过程。
- 帮助分析实验结果。

本人负责：

- 实际运行代码。
- 阅读源码。
- 独立思考和推导。
- 手动整理笔记。
- 验证实验结果。
- 决定是否接受 AI 给出的技术结论。

### 笔记审查原则

AI 审查笔记时重点检查：

- 数学公式是否正确。
- Tensor Shape 是否正确。
- 算法执行顺序是否正确。
- Prefill 和 Decode 是否混淆。
- KV Cache 是否理解正确。
- MoE Router 和 Expert 是否理解正确。
- 理论优化和实际实现是否混淆。

审查时指出具体错误和原因，不只是直接重写整篇笔记。

---

## 10. 第一个实际任务

本机环境核验、PyTorch CUDA 张量验证和现有量化模型推理参考均已完成，不把下载完整 BF16 权重作为后续小型算法实验的前置条件。

验证结果和复跑命令记录在 [docs/test_env.md](docs/test_env.md)：PyTorch 安装在隔离环境 `data/.venv`，CUDA runtime 为 13.0；RTX 5080 上 FP32/BF16 小矩阵乘法通过。已有 Q4_K_M GGUF 也已由 llama.cpp 在本机 CUDA 上跑通短上下文生成。

下一步可以从输入与生成流程观察、Tokenizer 和 Shape 记录开始，再进入独立 PyTorch 随机 Tensor 算法实现。完整权重差分验证仍需另行评估原始权重格式、内存占用和参考环境；目前不需要额外下载模型权重。

环境变化或需要更新快照时，先执行只读检查：

```bash
uname -a
lsb_release -a
lscpu
free -h
df -h / /home
lspci -nnk
nvidia-smi
python3 --version
python3 -c 'import importlib.util; print("PyTorch installed:", importlib.util.find_spec("torch") is not None)'
```

本机已完成的检查点：

1. 已确认 RTX 5080、16 GiB 显存、驱动和 CUDA 设备可用。
2. 已在独立 Python 环境安装兼容的 PyTorch，并通过实际 FP32/BF16 GPU 张量运算验证。
3. 已用现有 GGUF 在 llama.cpp 上完成全层 CUDA 短上下文生成验证；没有为此额外下载模型权重。
4. 已将环境快照、验证结果和复跑命令记录到 `docs/test_env.md`。

明日可从 M2 的 Tokenizer、Prompt/Chat Template 和模型输入输出观察开始；小型算法实验可在本机 CPU/GPU 上推进。

### 当前项目状态

| 项目 | 状态 |
|---|---|
| 学习目标确定 | 已完成 |
| 环境快照记录 | 已完成（当前快照见 `docs/test_env.md`；切换环境后重查） |
| 当前 GPU / CUDA 可用性 | 已确认（RTX 5080 / 16 GiB；PyTorch FP32、BF16 张量运算通过） |
| 模型选择 | 已确定 Chat 优先 |
| 技术路线 | 已确定 PyTorch Eager |
| 差分测试方案 | 已确定 |
| Python / PyTorch 环境 | 已在 `data/.venv` 安装 PyTorch `2.14.1+cu130`；CUDA 冒烟测试通过 |
| 量化模型运行 | 已使用本机 Q4_K_M GGUF 在 RTX 5080 上完成 4096 token 上下文短提示推理 |
| 远端 BF16 参考环境 | 未核验，需确认后再安排 |
| 推理流程分析 | 待完成 |

---

## 11. 项目最终验收目标

本项目的最终目标不是重新训练 DeepSeek-V2-Lite，也不是实现一个高性能生产级推理引擎。

而是：

> 能够理解 DeepSeek-V2-Lite 的核心架构，能够从零实现一个使用原始模型权重的简化推理引擎，并且能够通过差分测试证明自己的实现与参考实现基本一致。

完成后，应当能够：

1. 解释完整 LLM 推理流程。
2. 阅读并理解 DeepSeek-V2-Lite 核心源码。
3. 独立实现核心算法。
4. 理解核心算法的数学计算和 Tensor Shape。
5. 加载原始模型权重。
6. 完成 Prefill 和 Decode。
7. 实现 KV Cache。
8. 完成模型差分测试。
9. 分析基本的 GPU 显存和计算性能。

以此为基础，继续学习 DeepSeek-V3、DeepSeek-V4.1 Flash 和 GLM-5.3 等模型。

这些后续模型的学习重点将放在架构创新、推理优化、计算调度和网络通信上，而不必重新学习 Transformer 的基础知识。

---

**项目核心原则：先理解，再实现；先正确，再优化。**
