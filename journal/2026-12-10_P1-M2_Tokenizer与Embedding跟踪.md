# 2026-12-10 · P1-M2 Tokenizer 与 Embedding 跟踪

## 阶段一第 1–6 项完成反馈

- 学习者报告已完成阶段一主要任务第 1–6 项。第 1–2 项（Python/PyTorch 环境验证、量化模型推理）的既有证据见 [12 月 8 日记录](2026-12-08_P1-M1_NF4推理与源码跟踪.md)；第 3 项是有前置条件的远端 BF16 参考运行，本次未说明是按条件跳过还是已实跑，暂不记为已验证。
- 第 4–6 项：学习者报告已理解 Tokenizer、Chat Template，并已观察 Token ID；完成了[心智模型笔记](../notes/心智模型.md)的 Tokenizer 章节。本次未提供具体的 Token ID 输出。
- AI 审查了笔记第 15–21 行，并解释了 `assistant` 是消息角色、模型是回复的生成者。这是答疑记录，不是独立验收证据。

## 第 7 项：观察 Embedding 输出（进行中）

学习者正在用 Python 调试器自行跟踪 [`src/run_nf4_chat.py`](../src/run_nf4_chat.py) 的推理流程，观察 Embedding 输出。本次未记录实际输出的形状、数据类型或设备。

**下次第一步：** 接着在首次前向（Prefill）的 Embedding 前后记录输入 Token IDs 和输出张量的形状、`dtype`、`device`，对照输入的序列长度和输出的隐藏维度。
