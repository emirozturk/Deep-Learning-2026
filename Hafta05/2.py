from sentence_transformers import SentenceTransformer
 
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
 
cumleler = ["Kargom hızlı geldi.",
            "Siparişim teslim edildi.",
            "Bugün hava çok güzel."]
E = model.encode(cumleler)          # (3, 384) yoğun vektörler
print(E)
print(model.similarity(E, E))       # 3 × 3 kosinüs benzerlik matrisi
# ilk iki cümle ortak kelime içermese de birbirine yakın çıkar
