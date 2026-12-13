# DeepSeek-V2-Lite 学习进度

**续学位置：阶段一（P1）→ 第 7 项「观察 Embedding 输出」（进行中）。** 学习者报告已完成主要任务第 1–6 项；其中第 3 项有远端环境核验前提，是否按条件跳过或已实跑待确认。

[长期路线与验收标准](deepseek_v2_lite_plan.md) · [环境快照与复跑命令](docs/test_env.md) · [协作约定](AGENTS.md)

## 里程碑与证据

| 里程碑 | 实验或产物 | 学习者已复验 | 学习者已掌握 |
|---|---|---|---|
| P1-M1：PyTorch CUDA | **AI 已实测**：[验证脚本](data/verify-pytorch-cuda.py)在 RTX 5080 上执行 FP32、BF16 小矩阵乘法，FP32 与 CPU 参考比对通过。 | 未记录 | 未记录 |
| P1-M1：量化模型推理 | **AI 已实测**：[Q4_K_M GGUF / llama.cpp](data/run-deepseek.sh)和[NF4 社区权重 / Transformers](data/run_nf4_chat.py)均完成中文短提示生成；NF4 为 8 个新 token，前向长度 `[21,1,1,1,1,1,1,1]`，峰值 8.25 GiB。细节、模型 revision 和实际源码路径见[源码实验记录](docs/deepSeek_V2_Lite_transformer.md)。 | 已复跑 NF4 短提示 | 未记录 |
| P1-M2：Tokenizer 和输入输出 | 学习者报告完成第 4–6 项：理解 Tokenizer、Chat Template 并观察 Token ID；第 7 项 Embedding 调试进行中。Logits 尚未记录观察结果。 | 已报告观察 Token ID，未附具体输出 | 已报告理解 Tokenizer 与 Chat Template；M2 整体验收未记录 |
| P1-M3 / M4：层内结构、Prefill 与 Decode | 尚无已记录的结构图、逐步 Shape 或 KV Cache 实验。 | 未记录 | 未记录 |

「未记录」不是判定没学过。学习者报告亲自复跑后才标记复验；独立解释或完成相应里程碑验收后，再根据学习者反馈记录掌握情况。

## 下次第一步

先从 [12 月 13 日 Tensor 布局与索引日志](journal/2026-12-13_P1-M2_Tensor布局与索引.md#下次第一步)复制第 4 节纯文本预测题发给学习者，不给答案。比较 `expand` 与 `repeat` 的形状、步长、元素数、存储共享、连续性及修改原张量后的读数，再对照重复 ID 查表复验，后续学习广播与 RMSNorm。

学习者已预测第 1–3 节，补充合头代码及断言，`squeeze` / `unsqueeze` 9 题全对；重复 ID 的输出是否联动仍待复验。AI 此前跑通七节 CPU 示例，不代表最新改稿已重测或学习者已全部复验。第 4–7 节未完成学习，P1-M2 仍在进行中。

### 专项练习后回到模型主线

已阅读并注释 [`src/run_nf4_chat.py`](src/run_nf4_chat.py) 的前向钩子、推理模式和生成参数，见 [12 月 12 日阅读记录](journal/2026-12-12_P1-M2_NF4推理入口与生成控制.md)。接续 [12 月 11 日交接](journal/2026-12-11_P1-M2_NF4推理脚本跟踪.md)，从 `generate()` 进入首次前向，先记录 Embedding 的输入 IDs 和输出张量的 `shape`、`dtype`、`device`，再追到 `lm_head` 和 Logits，最后与下一次单 token 前向对照。

## 已知限制

- **AI 已实测（AWQ 数值检查未通过）**：原生 wheel 加载失败后，改用 AutoAWQ Triton，在 RTX 5080 上执行了 4-bit GEMM；与 CPU FP32 参考比较有 2/1024 项超出设定容差。未下载 AWQ 权重。详见[实验记录](docs/deepSeek_V2_Lite_transformer.md)。
- NF4 路线完成短提示单卡生成，但尚未验证长上下文、完整数值差分和 RoPE 告警影响；社区量化权重非官方发布。

- 备用源：已从本机 Linux 无代理访问 ModelScope 的 Chat、Base 文件列表及 `config.json`。没有逐文件核对两站内容，也没有测试大权重下载；需要小文件时见[计划 §3.1](deepseek_v2_lite_plan.md#31-第一阶段选择-deepseek-v2-lite-chat)。
- 完整 BF16 原始权重推理、与同权重参考实现的逐层差分均未验证，远端 GPU 也未核验。这些不是 M2 或小型随机 Tensor 实验的阻塞项。

**日志关联：**

- [2026-12-06 · P1-M1 环境验证与项目记录结构](journal/2026-12-06_P1-M1_环境验证与项目记录结构.md)：整理此前已有的 PyTorch CUDA、GGUF 推理和 ModelScope 可达性证据，并记录项目协作规则。该日志不代表学习者已独立复验或掌握相关原理。
- [2026-12-08 · P1-M1 NF4 Transformers 推理与源码跟踪](journal/2026-12-08_P1-M1_NF4推理与源码跟踪.md)：记录 AWQ 探测、NF4 真实模型短提示推理、学习者复跑证据及 Prefill/Decode 观察结果。
- [2026-12-10 · P1-M2 Tokenizer 与 Embedding 跟踪](journal/2026-12-10_P1-M2_Tokenizer与Embedding跟踪.md)：记录阶段一第 1–6 项的完成反馈和第 7 项的调试进展。
