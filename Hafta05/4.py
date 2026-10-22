from transformers import pipeline

uret = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")
mesajlar = [{"role": "user", "content": "Transformer mimarisi nedir."}]
cikti = uret(mesajlar, max_new_tokens=80, do_sample=True, temperature=0.7)
print("=====================")
print(cikti)
print("=====================")
print(cikti[0]["generated_text"][-1]["content"])