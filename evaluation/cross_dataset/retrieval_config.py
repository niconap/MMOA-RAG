import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = Path(os.environ.get(
    "MMOA_RETRIEVAL_CONFIG",
    str(Path(__file__).resolve().parent / "retrieval_config.json")
)).expanduser().resolve()

RETRIEVAL_CONFIG = json.loads(CONFIG_PATH.read_text())

for key in ("retriever_model", "ivfpq", "vectors", "db"):
    path = Path(RETRIEVAL_CONFIG[key]).expanduser()
    RETRIEVAL_CONFIG[key] = str(
        (ROOT / path).resolve()
    )
