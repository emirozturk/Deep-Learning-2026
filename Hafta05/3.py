from transformers import pipeline

fill_mask = pipeline("fill-mask", model="dbmdz/bert-base-turkish-uncased")

text = "bugün [MASK] çok güzel." 

print()
for pred in fill_mask(text):
    print(f"{pred['token_str']:15} {pred['score']:.4f}")
