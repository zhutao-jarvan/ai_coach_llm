# DeepSeek-V2-Lite 学习进度

**续学位置：阶段一（P1）→ M2「理解 Tokenizer 和模型输入输出」。** 本机的 GPU 张量计算和量化模型生成均已实测，不需要为 M2 重新下载模型权重。

[长期路线与验收标准](deepseek_v2_lite_plan.md) · [环境快照与复跑命令](docs/test_env.md) · [协作约定](AGENTS.md)

## 里程碑与证据

| 里程碑 | 实验或产物 | 学习者已复验 | 学习者已掌握 |
|---|---|---|---|
| P1-M1：PyTorch CUDA | **AI 已实测**：[验证脚本](data/verify-pytorch-cuda.py)在 RTX 5080 上执行 FP32、BF16 小矩阵乘法，FP32 与 CPU 参考比对通过。 | 未记录 | 未记录 |
| P1-M1：量化模型推理 | **AI 已实测**：[Q4_K_M GGUF / llama.cpp](data/run-deepseek.sh)和[NF4 社区权重 / Transformers](data/run_nf4_chat.py)均完成中文短提示生成；NF4 为 8 个新 token，前向长度 `[21,1,1,1,1,1,1,1]`，峰值 8.25 GiB。细节、模型 revision 和实际源码路径见[源码实验记录](docs/deepSeek_V2_Lite_transformer.md)。 | 已复跑 NF4 短提示 | 未记录 |
| P1-M2：Tokenizer 和输入输出 | 下一项。已有生成结果不是对 Chat Template、Token IDs 或 Logits 的学习验收。 | 未记录 | 未记录 |
| P1-M3 / M4：层内结构、Prefill 与 Decode | 尚无已记录的结构图、逐步 Shape 或 KV Cache 实验。 | 未记录 | 未记录 |

「未记录」不是判定没学过。学习者报告亲自复跑后才标记复验；独立解释或完成相应里程碑验收后，再根据学习者反馈记录掌握情况。

## 下次第一步

使用 NF4 固定版本和 `data/run_nf4_chat.py`，先检查并记录 RoPE 配置告警中的整数到浮点类型转换是否影响配置值；随后在 `transformers/models/deepseek_v2/modeling_deepseek_v2.py` 上设置断点，按 21-token Prefill → 单 token cached Decode 跟踪 hidden states、MLA/KV cache shape 和 logits。AI 已实测的冒烟生成不代表学习者已复验或掌握；学习者复跑后再更新对应状态。

## 已知限制

- **AI 已实测（AWQ 数值检查未通过）**：原生 wheel 加载失败后，改用 AutoAWQ Triton，在 RTX 5080 上执行了 4-bit GEMM；与 CPU FP32 参考比较有 2/1024 项超出设定容差。未下载 AWQ 权重。详见[实验记录](docs/deepSeek_V2_Lite_transformer.md)。
- NF4 路线完成短提示单卡生成，但尚未验证长上下文、完整数值差分和 RoPE 告警影响；社区量化权重非官方发布。

- 备用源：已从本机 Linux 无代理访问 ModelScope 的 Chat、Base 文件列表及 `config.json`。没有逐文件核对两站内容，也没有测试大权重下载；需要小文件时见[计划 §3.1](deepseek_v2_lite_plan.md#31-第一阶段选择-deepseek-v2-lite-chat)。
- 完整 BF16 原始权重推理、与同权重参考实现的逐层差分均未验证，远端 GPU 也未核验。这些不是 M2 或小型随机 Tensor 实验的阻塞项。

**日志关联：**

- [2026-12-06 · P1-M1 环境验证与项目记录结构](journal/2026-12-06_P1-M1_环境验证与项目记录结构.md)：整理此前已有的 PyTorch CUDA、GGUF 推理和 ModelScope 可达性证据，并记录项目协作规则。该日志不代表学习者已独立复验或掌握相关原理。
- [2026-12-08 · P1-M1 NF4 Transformers 推理与源码跟踪](journal/2026-12-08_P1-M1_NF4推理与源码跟踪.md)：记录 AWQ 探测、NF4 真实模型短提示推理、学习者复跑证据及 Prefill/Decode 观察结果。
