"""Verify historical inputs whose paths predate the workflow layout."""
import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
# This revision contains the tracked source immediately before the move.
PRE_LAYOUT_REVISION = "bf6cb41aca8fb0f86eb3428d8317a11b17c449b3"
MOVED_SOURCE = {
    "tools/compare_mappo/": "evaluation/paired/",
    "tools/dataset_specific_3b/": "training/snellius/dataset_specific_3b/",
    "contriever_ivfpq.py": "retrieval/indexing/contriever_ivfpq.py",
}


def verify_recorded_file(name, expected):
    path = Path(name)
    if path.is_file():
        checksum = hashlib.sha256()
        with path.open('rb') as recorded:
            for chunk in iter(lambda: recorded.read(1 << 20), b''):
                checksum.update(chunk)
        actual = checksum.hexdigest()
    else:
        # Only tracked Python source may fall back to history. Data, weights
        # and checkpoints still have to exist at the recorded location.
        for old, new in MOVED_SOURCE.items():
            pos = path.as_posix().rfind("/" + old)
            if pos == -1 and not path.as_posix().startswith(old):
                continue
            relative = path.as_posix()[pos + 1:]
            if ".." in Path(relative).parts:
                continue
            moved = ROOT / (new + relative[len(old):])
            if not moved.is_file() or moved.suffix != ".py":
                continue
            actual = hashlib.sha256(moved.read_bytes()).hexdigest()
            if actual != expected:
                historical = subprocess.run(
                    ["git", "-C", str(ROOT), "show", f"{PRE_LAYOUT_REVISION}:MMOA-RAG/{relative}"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
                )
                if historical.returncode == 0:
                    actual = hashlib.sha256(historical.stdout).hexdigest()
            break
        else:
            raise FileNotFoundError(f"Recorded input is missing: {path}")
    if actual != expected:
        raise ValueError(f"Recorded input has changed: {path}")
