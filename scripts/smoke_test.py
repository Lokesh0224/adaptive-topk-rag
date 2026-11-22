import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import time, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
torch.set_num_threads(10)
tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
m = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base").eval()
p = "Answer the question using the context.\nContext: Paris is the capital of France.\nQuestion: What is the capital of France?\nAnswer:"
x = tok(p, return_tensors="pt", truncation=True, max_length=512)
t = time.time()
with torch.no_grad(): out = m.generate(**x, max_new_tokens=32)
print(tok.decode(out[0], skip_special_tokens=True), f"{time.time()-t:.2f}s")