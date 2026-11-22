import json, pathlib, time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

INSTRUCTION = "Answer the question using the context. Give a short answer (a few words, or yes/no).\n"


def prompt_parts(question, docs):
    head = f"{INSTRUCTION}Question: {question}\nContext:\n"
    return head, [f"[{d['title']}] {d['text']}" for d in docs]


def build_prompt(question, docs):
    head, parts = prompt_parts(question, docs)
    return head + "\n".join(parts) + "\nAnswer:"


def cache_key(qid, docs):
    return qid + "|" + "|".join(d["title"] for d in docs)


class Generator:
    def __init__(self, model="google/flan-t5-base", max_input_tokens=512,
                 max_new_tokens=32, threads=10, cache_path=None):
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model).eval()
        self.max_in, self.max_new = max_input_tokens, max_new_tokens
        self.cache, self.cache_path = {}, None
        if cache_path:
            self.cache_path = pathlib.Path(cache_path)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cache_path.exists():
                for line in open(self.cache_path):
                    r = json.loads(line)
                    self.cache[r["key"]] = r
        self._warmup()

    def _warmup(self):
        x = self.tok("warmup " * 200, return_tensors="pt", truncation=True, max_length=self.max_in)
        with torch.no_grad():
            for _ in range(2):
                self.model.generate(**x, max_new_tokens=4)

    def docs_in_window(self, question, docs):
        """Number of docs whose text starts inside the max_input_tokens window."""
        head, parts = prompt_parts(question, docs)
        seen = 0
        for i in range(len(parts)):
            prefix = head + "\n".join(parts[:i]) + ("\n" if i else "")
            if len(self.tok(prefix)["input_ids"]) < self.max_in:
                seen += 1
            else:
                break
        return seen

    def answer(self, qid, question, docs):
        """Batch size 1. Returns a dict with answer, token counts, docs_seen, latency_ms."""
        key = cache_key(qid, docs)
        if key in self.cache:
            return self.cache[key]
        prompt = build_prompt(question, docs)
        t0 = time.perf_counter()
        x = self.tok(prompt, return_tensors="pt", truncation=True, max_length=self.max_in)
        with torch.no_grad():
            out = self.model.generate(**x, max_new_tokens=self.max_new)
        pred = self.tok.decode(out[0], skip_special_tokens=True)
        ms = (time.perf_counter() - t0) * 1000
        full_len = len(self.tok(prompt)["input_ids"])      # bookkeeping, outside the timer
        rec = {
            "key": key, "qid": qid, "k": len(docs), "answer": pred,
            "tokens_full": full_len, "tokens_used": int(x["input_ids"].shape[1]),
            "truncated": full_len > self.max_in,
            "docs_seen": self.docs_in_window(question, docs),
            "latency_ms": ms,
        }
        self.cache[key] = rec
        if self.cache_path:
            with open(self.cache_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec