import sys, pathlib, json, hashlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gradio as gr
import yaml
from src.retriever import BM25Retriever
from src.generator import Generator
from src.pipeline import AdaptiveRAG, FixedK, RuleRouter

cfg = yaml.safe_load(open("configs/default.yaml"))
data = json.load(open("data/processed/heldout.json"))
g = cfg["generator"]
ret = BM25Retriever(data)
gen = Generator(model=g["model"], max_input_tokens=g["max_input_tokens"],
                max_new_tokens=g["max_new_tokens"], cache_path=None)
router = AdaptiveRAG(ret, gen, RuleRouter())
fixed8 = AdaptiveRAG(ret, gen, FixedK(8))
by_q = {q["question"]: q for q in data}


def run(question):
    question = (question or "").strip()
    if not question:
        return "Enter a question.", "", ""
    q = by_q.get(question, {"id": "demo-" + hashlib.sha256(question.encode()).hexdigest(),
                            "question": question})
    gen.cache.clear()
    a = router.run(q)
    gen.cache.clear()
    b = fixed8.run(q)
    route = "comparison-like -> small k" if a["k"] == 2 else "bridge-like -> large k"
    left = (f"**Routing:** {route} (k = {a['k']})\n\n**Answer:** {a['answer']}\n\n"
            f"prompt tokens: {a['tokens_used']}  |  generation: {a['latency_ms']:.0f} ms")
    right = (f"**Fixed k = 8**\n\n**Answer:** {b['answer']}\n\n"
             f"prompt tokens: {b['tokens_used']}  |  generation: {b['latency_ms']:.0f} ms")
    docs = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(a["titles"]))
    return left, right, "Documents used by the router:\n" + docs


with gr.Blocks() as demo:
    gr.Markdown("# Complexity-aware dynamic top-k RAG (HotpotQA)\n"
                "Corpus: pooled paragraphs of 500 HotpotQA questions. Generator: flan-t5-base on CPU.")
    box = gr.Textbox(label="Question", lines=2)
    ex = gr.Dropdown(choices=list(by_q)[:30], label="...or pick a sample question")
    ex.change(lambda x: x, ex, box)
    btn = gr.Button("Answer")
    with gr.Row():
        out_l, out_r = gr.Markdown(), gr.Markdown()
    out_d = gr.Markdown()
    btn.click(run, box, [out_l, out_r, out_d])

if __name__ == "__main__":
    demo.launch()
