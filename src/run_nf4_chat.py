from pathlib import Path
import inspect
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 解析模型文件路径
root = Path(__file__).resolve().parent / '../data/models/deepseek-v2-lite-chat-nf4'

# transformaer 库的 AutoTokenizer 会:
#   - 解析 deepseek-v2-lite-chat-nf4/tokenizer_config.json
#      - "tokenizer_class": "LlamaTokenizerFast" --> transformers.models.llama.tokenization_llama_fast.LlamaTokenizerFast
# AutoTokenizer.from_pretrained(...)
#   → 读取 tokenizer 配置，选中 LlamaTokenizerFast
#   → tokenizer_class 指向 LlamaTokenizerFast 这个类（还没有实例）
#   → 调用 tokenizer_class.from_pretrained(...)
#   → 加载流程内部执行 cls(*init_inputs, **init_kwargs)，创建实例
#   → 把实例逐层返回，最后赋值给 tok
tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)

# 从模型文件中解析模型类型 model 和 模型信息 info
# AutoModelForCausalLM 的基类：_BaseAutoModelClass in file: transformers/models/auto/auto_factory.py
# model -> transformers.models.deepseek_v2.modeling_deepseek_v2.DeepseekV2ForCausalLM
#    函数返回前会调用类 DeepseekV2ForCausalLM 的构造函数 __init__，传递参数 DeepseekV2Config 对象
#           DeepseekV2Config 对象定义位于：deepseek_v2/configuration_deepseek_v2.py 中
#       - 创建 DeepseekV2Model 对象：
#          - layers = DeepseekV2DecoderLayer * config.num_hidden_layers
#          - norm   = DeepseekV2RMSNorm
#          - rotary_emb = DeepseekV2RotaryEmbedding
#       - lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
#       DeepseekV2ForCausalLM.lm_head 成员的作用是什么我不知道，等后续在完善吧
#       
#       调用 _load_pretrained_model 加载模型？ -> transformers/modeling_utils.py
# info 表示模型加载状态 -> loading_info in file transformers/modeling_utils.py:5175, 
model, info = AutoModelForCausalLM.from_pretrained(root, device_map={'': 0}, dtype=torch.bfloat16, attn_implementation='eager', trust_remote_code=False, local_files_only=True, output_loading_info=True)

# 断言 missing_keys 和 unexpected_keys 都必须是空的
# 如果断言失败：构造字典输出 '哪些权重没对上'
assert not info['missing_keys'] and not info['unexpected_keys'], {k:v[:5] for k,v in info.items() if v}

# 断言模型的每一个参数都在 CUDA GPU 上；只要发现一个参数不在 CUDA 上，就报错，不继续推理。
# 语法：
#   - model.parameters()：遍历模型的参数，例如各层的权重。
#   - p.is_cuda for p in model.parameters() ：判断每一个参数的 is_cuda 都为真
#   - all(...): 只有遇到一个 False 就返回 False，只有全部为真才返回 True
assert all(p.is_cuda for p in model.parameters())

print('model source:', inspect.getfile(type(model)))
# 创建一条消息列表，列表中当前只有一个字典对象
messages = [{'role': 'user', 'content': '2 加 2 等于几？只回答数字。'}]

# apply_chat_template 方法位于：PreTrainedTokenizerBase.apply_chat_template
ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_tensors='pt').to('cuda')
print("Input token ids: ", ids)

# 创建一个空的列表
lengths = []
# 注册了一个前向钩子：以后每次模型开始一次前向计算，它都会先记录这次输入追加了多少个 token
# lambda 语句解释：'lambda m,a,kw: lengths.append(kw['input_ids'].shape[-1])'
#        - 注册的匿名 hook 函数支持 3个参数:
#           - m 类型 model -> DeepseekV2ForCausalLM 的变量
#           - a 类型 args（位置参数元组）
#           - kwargs（关键字参数字典）
#        - kw['input_ids'].shape[-1]:
#           - kw['input_ids'] 是一个 [batch, seq] 的 tensor, tensor.shape 返回张量的
#                   形状，如果是矩阵，就返回 [总行数(batch), 总列数(seq)], BTW: 此处的
#                   batch 为 1， 实际推理中可能 > 1, seq 初始值为 21 (21个token输入), [-1] 表示取最后一个元素
model.register_forward_pre_hook(lambda m,a,kw: lengths.append(kw['input_ids'].shape[-1]), with_kwargs=True)

# inference_mode() 表示当前是推理模式
# with 块表示进入的时候设置为推理模式，代码块执行完退出推理模式
#    语句表示：块内的运算不构建反向传播图，
with torch.inference_mode():
    # 模型推理：传入输入张量，返回生成的输出张量
    # 详细参数解释：
    #   - ids: 输入 token ids 张量，形状 [batch, seq_len]
    #   - attention_mask=torch.ones_like(ids): 注意力 Padding Mask，此次形状与 ids 相同，1 表示该位置参与注意力计算
    #       - torch.ones_like(ids) 表示创建一个与 ids 具有相同 Shape、dtype 和 device，且所有元素都是 1 的 Tensor。
    #       - 如果输入 'input_ids' batch > 1 ，就需要在较短的 input id 的左侧补充 pad，并告诉模型计算 attention 的时候忽略 pad
    #   - do_sample=False: 贪心解码（每次选概率最大的 token），False 表示不使用采样
    #   - min_new_tokens=2: 在生成数量达到 2 之前，禁止选择 EOS Token
    #   - max_new_tokens=8: 最多生成 8 个新 token
    #   - use_cache=True: 使用 KV cache 加速生成
    out = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, min_new_tokens=2, max_new_tokens=8, use_cache=True)

print('forward lengths:', lengths, 'new IDs:', out[0,ids.shape[1]:].tolist(), 'answer:', tok.decode(out[0,ids.shape[1]:], skip_special_tokens=True), 'peak GiB:', torch.cuda.max_memory_allocated()/2**30)
