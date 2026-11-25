"""Interactive, uncached CPU comparison; importing this module never loads a model."""
import argparse
import hashlib
import itertools
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.pipeline import AdaptiveRAG, FixedK, RuleRouter

_IDS = itertools.count(1)
SAME_K = ("Router chose the same k as the baseline for this question, so no saving "
          "is expected; any small time difference is measurement noise.")
EXAMPLES = (
    ("Comparison", "5ae0432a55429924de1b7081", 2, True),
    ("Bridge", "5ab43b9d5542990594ba9bc3", 8, True),
    ("Rule mistake (bridge classified comparison-like)", "5a7cb9b95542990527d55515", 2, False),
)


def measure(rag, question):
    """Measure a fresh pipeline call, retaining its actual stage measurements."""
    rag.gen.cache.clear()  # cache_path=None alone does not disable in-memory reuse
    digest = hashlib.sha256(question.encode()).hexdigest()
    q = {"id": f"live-{digest}-{next(_IDS)}", "question": question}
    start = time.perf_counter()
    result = rag.run(q)
    elapsed = (time.perf_counter() - start) * 1000
    diagnostics = getattr(rag.policy, "last_diagnostics", {})
    return {**result, "total_ms": elapsed, "gen_ms": result["latency_ms"], "id": q["id"],
            **diagnostics}


def compare(baseline, proposed, question, repeats):
    """A, B per repeat; both pipelines share the same generator and retriever."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    rows = {"baseline": [], "proposed": []}
    for _ in range(repeats):
        rows["baseline"].append(measure(baseline, question))
        rows["proposed"].append(measure(proposed, question))
    return rows


def difference_message(baseline, proposed):
    a = statistics.median(r["total_ms"] for r in baseline)
    b = statistics.median(r["total_ms"] for r in proposed)
    gap = abs(a - b)
    spread = max(max(r["total_ms"] for r in rows) - min(r["total_ms"] for r in rows)
                 for rows in (baseline, proposed))
    tokens_a = statistics.median(r["tokens_used"] for r in baseline)
    tokens_b = statistics.median(r["tokens_used"] for r in proposed)
    saved = f"{100 * (1 - tokens_b / tokens_a):.1f}%" if tokens_a else "n/a"
    direction = "faster" if b < a else "slower" if b > a else "equal"
    percent = f"{100 * gap / a:.1f}%" if a else "n/a"
    observation = f"Observed median gap: {gap:.1f} ms ({percent}; proposed {direction}); tokens saved {saved}."
    if {r["k"] for r in baseline} == {r["k"] for r in proposed}:
        return SAME_K + "\n" + observation + " No routing speedup claimed."
    if gap <= spread:
        return "Difference: within noise. " + observation
    return (f"Difference: proposed is {gap:.1f} ms ({percent}) {direction}; tokens saved {saved}. "
            "Gap exceeds observed spreads (descriptive check, not a significance test).")


def render(question, rows):
    a, b = rows["baseline"], rows["proposed"]
    route = "comparison-like -> k=2" if b[0]["k"] == 2 else "other -> k=8"
    if b[0].get("router_version") == "v2":
        route = f"v2 score-based selection -> k={b[0]['k']}"
    lines = [f"\nQuestion: {question}", f"Router decision: {route}"]
    if b[0].get("router_version") == "v2":
        from src.router_v2_utils import LABEL
        lines.insert(0, LABEL)
        lines.append("Top-3 retrieval scores: " + ", ".join(f"{s:.6f}" for s in b[0]["top3_scores"]))
        lines.append(f"Weak-evidence flag: {b[0]['weak_evidence']} (dev-calibrated warning; not proof of coverage/absence)")
    def row(label, left, right):
        lines.append(f"{label:<24} {str(left):<38} {right}")
    row("", "baseline (fixed k=8)", "proposed (router)")
    def values(field, fmt=str):
        return [fmt(statistics.median(r[field] for r in group)) for group in (a, b)]
    row("documents used", *values("k", lambda v: f"{v:g}"))
    row("docs starting in window", *values("docs_seen", lambda v: f"{v:g}"))
    row("prompt tokens", *values("tokens_used", lambda v: f"{v:g}"))
    for field, label in [("ret_ms", "median retrieval ms"), ("est_ms", "median routing ms"),
                         ("gen_ms", "median generation ms"), ("total_ms", "median total ms")]:
        row(label, *values(field, lambda v: f"{v:.3f}"))
    row("total min..max ms", *[f"{min(r['total_ms'] for r in g):.3f}..{max(r['total_ms'] for r in g):.3f}" for g in (a, b)])
    row("answer", a[0]["answer"], b[0]["answer"])
    for name, group in rows.items():
        if len({r["answer"] for r in group}) > 1:
            lines.append(f"WARNING: {name} answers differ across repeats: {[r['answer'] for r in group]}")
    lines.append("answers match" if [r["answer"] for r in a] == [r["answer"] for r in b] else "answers differ")
    lines.append(difference_message(a, b))
    lines.append("Proposed retrieved document titles:")
    lines.extend(f"  {i}. {title}" for i, title in enumerate(b[0]["titles"], 1))
    return "\n".join(lines)


def print_examples(data, proposed):
    """Recheck the named held-out examples with fresh inference, not saved answers."""
    by_id = {q["id"]: q for q in data}
    print("\nHeld-out examples (fresh pipeline checks; copy the question):", flush=True)
    for label, qid, expected_k, expected_correct in EXAMPLES:
        try:
            q = by_id[qid]
            result = measure(proposed, q["question"])
            from src.metrics import exact_match
            correct = bool(exact_match(result["answer"], q["answer"]))
            print(f"{label}: {q['question']}\n  k={result['k']}; answer={result['answer']}; "
                  f"gold={q['answer']}; tokens={result['tokens_used']}; gold type={q['type']}")
            if result["k"] != expected_k or correct != expected_correct:
                print("  WARNING: example no longer has the expected rehearsal outcome.")
        except Exception as exc:
            print(f"Example unavailable: {type(exc).__name__}: {exc}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--router", choices=["rule", "v2"], default="rule")
    parser.add_argument("--heldout-example", action="store_true", help="Print and freshly check rehearsal questions before prompting")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    try:
        import yaml
        from src.generator import Generator
        from src.retriever import BM25Retriever
        root = pathlib.Path(__file__).resolve().parents[1]
        with open(root / "configs/default.yaml") as f:
            config = yaml.safe_load(f)
        with open(root / "data/processed/heldout.json") as f:
            data = json.load(f)
        ret = BM25Retriever(data)
        policy = RuleRouter()
        if args.router == "v2":
            from src.live_router_v2 import load_live_policy
            from src.router_v2_utils import LABEL
            print(LABEL, flush=True)
            policy = load_live_policy()
        gen = Generator(**config["generator"], threads=10, cache_path=None)
        baseline = AdaptiveRAG(ret, gen, FixedK(8))
        proposed = AdaptiveRAG(ret, gen, policy)
        print(f"Corpus: {len(data)} held-out questions; {len(ret.docs)} pooled paragraphs.", flush=True)
        print("Answers are only meaningful for topics covered by this corpus.", flush=True)
        print("Warming up both pipelines with fresh full-length generations...", flush=True)
        warm_question = data[3]["question"]
        measure(baseline, warm_question)
        measure(proposed, warm_question)
        print(f"Ready: {args.repeats} interleaved repeats per system; no answer reuse. "
              "Total is wall time including bookkeeping; stage medians need not sum to it.\n"
              "Type q or two consecutive empty lines to exit; maximum 300 characters.", flush=True)
        if args.heldout_example:
            print_examples(data, proposed)
        empty = 0
        while True:
            try:
                question = input("\nQuestion> ").strip()
            except EOFError:
                break
            if question.lower() == "q":
                break
            if not question:
                empty += 1
                if empty == 2:
                    break
                print("Enter a question, or press Enter again to exit.")
                continue
            empty = 0
            if len(question) > 300:
                print("Question is too long; please use at most 300 characters.")
                continue
            try:
                print(render(question, compare(baseline, proposed, question, args.repeats)), flush=True)
            except Exception as exc:
                print(f"Question failed: {type(exc).__name__}: {exc}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as exc:
        print(f"Startup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
