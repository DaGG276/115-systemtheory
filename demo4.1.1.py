import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen3-0.6B"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("使用裝置:", device)

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
print("模型載入完成")

messages = [{"role": "user", "content": "你好，請用一句話自我介紹。"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(device)
out = model.generate(inputs.input_ids, max_new_tokens=500)
print(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))