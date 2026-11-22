import pathlib, zipfile

root = pathlib.Path(__file__).resolve().parents[1]
skip_dirs = {".venv", ".git", "__pycache__", ".pytest_cache", ".cache", "raw", "processed", "nohup"}
skip_ext = {".pyc", ".pt", ".bin", ".safetensors"}
out = root.parent / "adaptive-topk-rag.zip"

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_dir() or any(part in skip_dirs for part in rel.parts) or p.suffix in skip_ext:
            continue
        if p.name.endswith(".log"):
            continue
        z.write(p, pathlib.Path("adaptive-topk-rag") / rel)
print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")