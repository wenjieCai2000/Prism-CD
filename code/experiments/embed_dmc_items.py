#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate item_emb.pkl for DMC-CDM using BGE-M3 (BAAI/bge-m3, 1024-dim).

Faithfully follows the original DMC-CDM (AAAI 2025, ghzha0/DMC-CDM):
  - Raw question text as input (NOT LLM-summarised profiles)
  - BGE-M3 encoder for multilingual embedding

Text sources:
  NIPs2020  : E:/NIPS2020(Dataset)/question_semantics_preparation.csv  [question_text, gbk]
  SHNUV2    : E:/SHNU_DATASET/processed_output/question_integrated.csv [question_text, utf-8]
  XES3G5M   : ../data/XES3G5M/questions.json                          [content, utf-8]

Output: ../data/{dataset}/item_emb_bge.pkl  -> np.ndarray (problem_cnt, 1024) float32

Usage:
    python embed_dmc_items.py --dataset NIPs2020
    python embed_dmc_items.py --dataset SHNUV2
    python embed_dmc_items.py --dataset XES3G5M
    python embed_dmc_items.py --all
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(SCRIPT_DIR, "..", "data")

# Paths to raw question text files
TEXT_SOURCES = {
    "NIPs2020": {
        "path": "E:/NIPS2020(Dataset)/question_semantics_preparation.csv",
        "encoding": "gbk",
        "format": "csv",
        "id_col": "question_id",
        "text_col": "question_text",
    },
    "SHNUV2": {
        "path": "E:/SHNU_DATASET/processed_output/question_integrated.csv",
        "encoding": "utf-8",
        "format": "csv",
        "id_col": "question_id",
        "text_col": "question_text",
    },
    "XES3G5M": {
        "path": None,          # built from ../data/XES3G5M/questions.json
        "encoding": "utf-8",
        "format": "json",
        "id_col": None,
        "text_col": "content",
    },
}


def load_texts(dataset: str, problem_cnt: int) -> list:
    """Return list of question texts indexed by item_id (length = problem_cnt)."""
    src = TEXT_SOURCES[dataset]

    if src["format"] == "csv":
        df = pd.read_csv(src["path"], encoding=src["encoding"])
        id2text = {}
        for _, row in df.iterrows():
            iid = int(row[src["id_col"]])
            text = str(row[src["text_col"]]).strip()
            id2text[iid] = text
        texts = [id2text.get(i, "") for i in range(problem_cnt)]

    elif src["format"] == "json":
        json_path = os.path.join(DATA_ROOT, dataset, "questions.json")
        with open(json_path, encoding=src["encoding"]) as f:
            qs = json.load(f)
        texts = [str(qs.get(str(i), {}).get(src["text_col"], "")).strip()
                 for i in range(problem_cnt)]

    else:
        raise ValueError(f"Unknown format: {src['format']}")

    empty = sum(1 for t in texts if not t)
    print(f"  texts loaded: {len(texts)}, empty: {empty}")
    return texts


def embed_bge_m3(texts: list, device: str = "cpu", batch_size: int = 64) -> np.ndarray:
    """
    Encode texts with BAAI/bge-m3 via transformers (safetensors, no torch version limit).
    Returns (N, 1024) float32.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel
    from tqdm import tqdm

    print(f"  Loading BAAI/bge-m3 on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    model = AutoModel.from_pretrained("BAAI/bge-m3", use_safetensors=True)
    model.to(device)
    model.eval()

    all_embs = []
    for start in tqdm(range(0, len(texts), batch_size), desc="  BGE-M3"):
        batch = texts[start: start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            out = model(**encoded)
        # CLS token embedding — same as BGE-M3 original usage
        emb = out.last_hidden_state[:, 0, :].cpu().float().numpy()
        all_embs.append(emb)

    return np.concatenate(all_embs, axis=0)


def process_dataset(dataset: str, device: str, batch_size: int, out_name: str):
    data_dir = os.path.join(DATA_ROOT, dataset)
    info_path = os.path.join(data_dir, "info.json")
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    problem_cnt = int(info["problem_cnt"])

    print(f"\n{'='*60}")
    print(f"Dataset: {dataset}  problem_cnt={problem_cnt}")

    texts = load_texts(dataset, problem_cnt)
    embs = embed_bge_m3(texts, device=device, batch_size=batch_size)

    assert embs.shape == (problem_cnt, 1024), \
        f"Shape mismatch: expected ({problem_cnt}, 1024), got {embs.shape}"

    out_path = os.path.join(data_dir, out_name)
    with open(out_path, "wb") as f:
        pickle.dump(embs, f)
    print(f"  Saved: {out_path}  shape={embs.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="NIPs2020",
                        choices=list(TEXT_SOURCES.keys()))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--out-name", default="item_emb_bge.pkl",
                        help="Output filename inside each dataset dir")
    args = parser.parse_args()

    datasets = list(TEXT_SOURCES.keys()) if args.all else [args.dataset]
    for ds in datasets:
        process_dataset(ds, device=args.device, batch_size=args.batch_size,
                        out_name=args.out_name)

    print("\nDone. Now run:")
    print("  python main.py -mn dmc_cdm -ds NIPs2020 --item-emb-name item_emb_bge.pkl")
