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
#
model, info = AutoModelForCausalLM.from_pretrained(root, device_map={'': 0}, dtype=torch.bfloat16, attn_implementation='eager', trust_remote_code=False, local_files_only=True, output_loading_info=True)

assert not info['missing_keys'] and not info['unexpected_keys'], {k:v[:5] for k,v in info.items() if v}
assert all(p.is_cuda for p in model.parameters())

print('model source:', inspect.getfile(type(model)))
# 创建一条消息列表，列表中当前只有一个字典对象
messages = [{'role': 'user', 'content': '2 加 2 等于几？只回答数字。'}]

# apply_chat_template 方法位于：PreTrainedTokenizerBase.apply_chat_template
ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_tensors='pt').to('cuda')
print("Input token ids: ", ids)

# 创建一个空的列表
lengths = []
model.register_forward_pre_hook(lambda m,a,kw: lengths.append(kw['input_ids'].shape[-1]), with_kwargs=True)

with torch.inference_mode():
    out = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, min_new_tokens=2, max_new_tokens=8, use_cache=True)

print('forward lengths:', lengths, 'new IDs:', out[0,ids.shape[1]:].tolist(), 'answer:', tok.decode(out[0,ids.shape[1]:], skip_special_tokens=True), 'peak GiB:', torch.cuda.max_memory_allocated()/2**30)
