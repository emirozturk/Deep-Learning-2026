from transformers import AutoTokenizer
 
tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")#"dbmdz/bert-base-turkish-cased"   # BERTurk
 
for kelime in ["highest"]: #["göz", "gözlükçü", "gözlükçülük"]:
    print(kelime, tok.tokenize(kelime))
# sözlükte bulunmayan biçimler alt kelimelere bölünür, "##" devam parçasıdır
 
enc = tok("Kedi sütünü içti.")
print(enc["input_ids"])                           # simge numaraları
print(tok.convert_ids_to_tokens(enc["input_ids"])) # [CLS] ... [SEP] eklenir
