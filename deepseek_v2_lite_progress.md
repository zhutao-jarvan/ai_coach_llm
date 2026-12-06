# DeepSeek-V2-Lite 学习进度

**续学位置：阶段一（P1）→ M2「理解 Tokenizer 和模型输入输出」。** 本机的 GPU 张量计算和量化模型生成均已实测，不需要为 M2 重新下载模型权重。

[长期路线与验收标准](deepseek_v2_lite_plan.md) · [环境快照与复跑命令](docs/test_env.md) · [协作约定](AGENTS.md)

## 里程碑与证据

| 里程碑 | 实验或产物 | 学习者已复验 | 学习者已掌握 |
|---|---|---|---|
| P1-M1：PyTorch CUDA | **AI 已实测**：[验证脚本](data/verify-pytorch-cuda.py)在 RTX 5080 上执行 FP32、BF16 小矩阵乘法，FP32 与 CPU 参考比对通过。 | 未记录 | 未记录 |
| P1-M1：量化模型推理 | **AI 已实测**：[推理入口](data/run-deepseek.sh)用现有 Q4_K_M GGUF 完成中文短提示生成；`-c 4096` 是上下文容量，日志显示 28/28 层使用 CUDA。 | 未记录 | 未记录 |
| P1-M2：Tokenizer 和输入输出 | 下一项。已有生成结果不是对 Chat Template、Token IDs 或 Logits 的学习验收。 | 未记录 | 未记录 |
| P1-M3 / M4：层内结构、Prefill 与 Decode | 尚无已记录的结构图、逐步 Shape 或 KV Cache 实验。 | 未记录 | 未记录 |

「未记录」不是判定没学过。学习者报告亲自复跑后才标记复验；独立解释或完成相应里程碑验收后，再根据学习者反馈记录掌握情况。

## 下次第一步

固定 Chat 版和同一句输入（例如「2 加 2 等于几？」），对照**用户原文 → 套用 Chat Template 后的文本 → 完整 Token IDs**，记下实际提示 Token 数。第一次实验只需能指出哪些标记或文字由模板加入，不要求同时实现 Attention。留存输入、Tokenizer 来源和 revision，方便下次复跑。

## 已知限制

- 备用源：已从本机 Linux 无代理访问 ModelScope 的 Chat、Base 文件列表及 `config.json`。没有逐文件核对两站内容，也没有测试大权重下载；需要小文件时见[计划 §3.1](deepseek_v2_lite_plan.md#31-第一阶段选择-deepseek-v2-lite-chat)。
- 完整 BF16 原始权重推理、与同权重参考实现的逐层差分均未验证，远端 GPU 也未核验。这些不是 M2 或小型随机 Tensor 实验的阻塞项。

**日志关联：**

- [2026-12-06 · P1-M1 环境验证与项目记录结构](journal/2026-12-06_P1-M1_环境验证与项目记录结构.md)：整理此前已有的 PyTorch CUDA、GGUF 推理和 ModelScope 可达性证据，并记录项目协作规则。该日志不代表学习者已独立复验或掌握相关原理。
