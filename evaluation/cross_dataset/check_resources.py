import json
from pathlib import Path

from retrieval_config import RETRIEVAL_CONFIG

config = RETRIEVAL_CONFIG

required = {
    "Contriever model":
        Path(config["retriever_model"]),
    "IVF-PQ index":
        Path(config["ivfpq"]) / "index.faiss",
    "IVF-PQ metadata":
        Path(config["ivfpq"]) / "metadata.json",
    "Exact reranking vectors":
        Path(config["vectors"]) / "vectors.npy",
    "Reranking metadata":
        Path(config["vectors"]) / "metadata.json",
    "Wikipedia database":
        Path(config["db"]),
}

missing = []

for name, path in required.items():
    if path.exists():
        print(f"[OK] {name}")
    else:
        print(f"[MISSING] {name}")
        missing.append(name)

if missing:
    print("\nResources incomplete. Do not submit jobs.")
    raise SystemExit(1)

print("\nAll required resource paths are available.")
