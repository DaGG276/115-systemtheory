import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen3-0.6B"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id).to(device)

def generate(prompt, **gen_kwargs):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    out = model.generate(inputs.input_ids, max_new_tokens=500, **gen_kwargs)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

prompt = "請用一段話介紹什麼是大語言模型。"

for label, T in [("低溫 0.2", 0.2), ("中溫 0.7", 0.7), ("高溫 1.4", 1.4)]:
    print(f"--- {label} ---")
    print(generate(prompt, do_sample=True, temperature=T, top_k=50))
    print()
    