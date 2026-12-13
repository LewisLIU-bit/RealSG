"""Asset contract for the real MiniLM name encoder used by scene construction."""
from pathlib import Path
import hashlib
from .graph_contract import sha256_file
from .deployment import installed_path

TEXT_DIR = installed_path('minilm_root', '/home/lewisliu/.cache/torch/sentence_transformers/sentence-transformers_all-MiniLM-L6-v2')

def asset(path):
    path=Path(path).resolve(strict=True)
    return {"path":str(path),"sha256":sha256_file(path),"bytes":path.stat().st_size}

def _text_manifest():
    if not (TEXT_DIR/"modules.json").is_file():
        raise FileNotFoundError("Local MiniLM modules.json unavailable")
    weights = sorted(p for p in TEXT_DIR.rglob("*") if p.is_file() and p.suffix in (".bin", ".safetensors"))
    if not weights:
        raise FileNotFoundError("Local MiniLM weights unavailable")
    files = sorted(p for p in TEXT_DIR.rglob("*") if p.is_file() and not p.name.startswith("."))
    manifest = [{"relative_path": str(p.relative_to(TEXT_DIR)), **asset(p)} for p in files]
    digest = hashlib.sha256("".join(sha256_file(p) for p in weights).encode()).hexdigest()
    spec = {"dimension": 384, "modality": "text", "model": "all-MiniLM-L6-v2",
        "weights_sha256": digest, "preprocessing": "English accepted short class name",
        "pooling": "official SentenceTransformer modules and unit normalization",
        "normalization": "official_Normalize_plus_explicit_L2", "input_scope": "exact_name"}
    return spec, manifest
