import argparse
import csv
import os
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def mean_pooling(token_embeddings, attention_mask):
    mask = attention_mask[..., None].bool()
    token_embeddings = token_embeddings.masked_fill(~mask, 0.0)
    return token_embeddings.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


def main():
    parser = argparse.ArgumentParser(description="Build a FAISS index for psgs_w100.tsv.")
    parser.add_argument("--passages", default="data/psgs_w100.tsv")
    parser.add_argument("--output", default="data/wikipedia.contriever")
    parser.add_argument(
        "--model",
        default=os.environ.get("CONTRIEVER_MODEL", "facebook/contriever"),
        help="Hugging Face model ID or local model directory.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-passages", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)
    model.eval()

    index = None
    texts = []
    processed = 0

    def add_batch(batch):
        nonlocal index
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(**encoded)
            embeddings = mean_pooling(output.last_hidden_state, encoded["attention_mask"])
        embeddings = embeddings.cpu().numpy().astype("float32")
        if index is None:
            index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

    with open(Path(args.passages), "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            title = row.get("title", "")
            text = row.get("text", "")
            texts.append(f"{title} {text}".strip())
            processed += 1
            if len(texts) >= args.batch_size:
                add_batch(texts)
                texts.clear()
                if processed % (args.batch_size * 100) == 0:
                    print(f"Indexed {processed} passages", flush=True)
            if args.max_passages is not None and processed >= args.max_passages:
                break

    if texts:
        add_batch(texts)
    if index is None:
        raise ValueError(f"No passages found in {args.passages}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output))
    print(f"Wrote {index.ntotal} vectors to {output}")


if __name__ == "__main__":
    main()
