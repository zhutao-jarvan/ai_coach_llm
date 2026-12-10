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
messages = [{'role': 'user', 'content': '2 加 2 等于几？只回答数字。'}]

text = messages[0]["content"]
org_ids = tok.encode(text, add_special_tokens=False)
print("Original token IDs:", org_ids)
print("Token decode:", tok.decode(org_ids))

# apply_chat_template 方法位于：PreTrainedTokenizerBase.apply_chat_template
ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_tensors='pt').to('cuda')
print("Token IDs: ", ids)
print("Decoded Token IDs:", tok.decode(ids[0], skip_special_tokens=True))
