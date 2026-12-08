# DeepSeek-V2-Lite-Chat：Transformers 量化推理

目标：在 RTX 5080 上寻找可由 Hugging Face Transformers 原生模型实现运行的量化 DeepSeek-V2-Lite-Chat。AWQ 和 NF4 两条候选路线分别记录；当前已在 NF4 社区权重上验证真实短提示推理。系统基线见[环境快照](test_env.md)。

## RTX 5080 算子验证：阻塞在扩展加载

AI 实测：驱动 `595.112.07`，计算能力 `12.0`，PyTorch `2.14.1+cu130`。独立环境 `data/.venv-awq` 安装了 PyPI 的 `autoawq-kernels==0.0.9`（CPython 3.12 Linux wheel），只在验证进程中复用 `data/.venv` 的 PyTorch，没有修改原环境的依赖。

从项目根目录复现已观察到的加载失败：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(data/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" data/.venv-awq/bin/python -c 'import torch; print(torch.cuda.get_device_name(), torch.__version__, flush=True); import awq_ext; print(awq_ext.gemm_forward_cuda)'
```

`awq_ext` 动态加载报 `undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_ib`。此 wheel 与当前 PyTorch 的二进制接口不匹配；尚未启动 GPU kernel，不能判断 5080 是否支持该算子。未下载模型分片，未固定模型 revision，未执行整模型生成。

## 备用路线：bitsandbytes NF4（真实模型推理已通过）

在完全独立的 `data/.venv-nf4` 中使用 `bitsandbytes==0.50.2`、`transformers==4.57.6`、`accelerate==1.16.0`，只从 `data/.venv` 复用已装 PyTorch `2.14.1+cu130`。NF4 算子的小矩阵验证在 RTX 5080 上通过；权重使用 `slowfastai/DeepSeek-V2-Lite-Chat-bnb-4bit` 固定 revision `b69f6fb6121eaa0f214245e54e730ff983681ed6`，配置为 NF4、双重量化、BF16 计算。Hub 原站不可达，使用 `HF_ENDPOINT=https://hf-mirror.com` 下载。目标目录：`data/models/deepseek-v2-lite-chat-nf4`；两个 Safetensors 分片大小分别为 5,000,837,278 与 3,739,910,132 字节，均已落盘。实际生成命令：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/data/.venv/lib/python3.12/site-packages" data/.venv-nf4/bin/python -u data/run_nf4_chat.py
```

**AI 已实测**：未使用 `trust_remote_code`，`AutoModelForCausalLM` 解析到 Transformers 自带的 `transformers/models/deepseek_v2/modeling_deepseek_v2.py`。实际执行源码位于 `data/.venv-nf4/lib/python3.12/site-packages/transformers/models/deepseek_v2/modeling_deepseek_v2.py`，包版本为 `4.57.6`，上游 tag [v4.57.6](https://github.com/huggingface/transformers/tree/v4.57.6)。本地安装包是已执行源码；GitHub 连接在尝试本地 tag checkout 时无响应，因此 `data/transformers-src` 的完整 Git checkout 和 commit SHA 尚未取得。模型在 RTX 5080 单卡加载成功，无 CPU offload。提示为“2 加 2 等于几？只回答数字。”；生成文本为 `2 + 2 = 4`，峰值 allocated VRAM 为 8.25 GiB。前向输入长度为 `[21, 1, 1, 1, 1, 1, 1, 1]`：21-token 提示走 Prefill，后续每次一个 token 走有缓存 Decode。模型仓库中的 RoPE 整数配置在 Transformers 4.57.6 输出类型告警，但运行成功；后续应确认加载配置的实际值与预期，并避免在尚未核对前将长上下文支持视为通过。以上是一次短提示冒烟验证，不是完整精度、长上下文或学习者复验结论。可在 `data/run_nf4_chat.py` 的模型前向处设断点跟踪。

## Triton 路径：算子已执行，数值检查未通过

在同一隔离环境安装 `autoawq==0.2.9`（`--no-deps`），直接调用其随包发布的 Triton GEMM，不经过前述原生扩展或模型加载器。将上方复跑命令中的 `-c 'import torch; ...'` 替换为 `data/probe_awq_triton.py` 即可复跑。

固定种子 42；FP16 输入 `[8,256]`，4-bit 权重 `[256,128]`，每 64 个输入通道一组，使用非零 zero point 和每组 scale。CUDA 已同步，输出与独立 CPU FP32 参考在 `rtol=0.002, atol=0.02` 下有 2/1024 项超界，失败项最大绝对误差 0.03310。未放宽阈值，未下载模型。下次先用同一权重单独验证解包，再检验分块累加精度；此次结果不能归因为硬件不支持，也不代表 Transformers 整模型通过。
