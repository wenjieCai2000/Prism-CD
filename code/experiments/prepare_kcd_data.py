#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare KCD data files from existing SLMCD semantic JSONL files.

Generates per-dataset:
  user_emb.pkl          -- {student_id: np.array} LLM semantic vector
  item_emb.pkl          -- {item_id: np.array}    LLM semantic vector
  similar_students.json -- {student_id: [top-k similar student ids]}
  similar_exercises.json-- {item_id:    [top-k similar item ids]}
  stu_activity.json     -- [activity_ratio_0, ...] list indexed by student_id
  exer_activity.json    -- [activity_ratio_0, ...] list indexed by item_id

These files are consumed by NCD_con (KCD-Beh) and NCD_gen (KCD-Sem).
Run from experiments/ directory:
    python prepare_kcd_data.py --dataset NIPs2020
    python prepare_kcd_data.py --dataset SHNU
    python prepare_kcd_data.py --dataset XES3G5M
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import build_semantic_resources


def cosine_knn(matrix: np.ndarray, topk: int, batch_size: int = 512) -> dict:
    """
    Compute top-k cosine-similar indices for each row in matrix.
    Returns dict {i: [j1, j2, ..., jk]} (self excluded).
    Batched to avoid OOM on large datasets.
    """
    n = matrix.shape[0]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    normed = matrix / norms

    result = {}
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = normed[start:end]          # [B, D]
        sims = chunk @ normed.T            # [B, N]
        np.fill_diagonal(sims[:, start:end], -np.inf)  # exclude self from top-k

        top_indices = np.argsort(-sims, axis=1)[:, :topk]  # [B, k]
        for local_i, global_i in enumerate(range(start, end)):
            result[global_i] = top_indices[local_i].tolist()

        if (start // batch_size) % 10 == 0:
            print(f"  knn progress: {end}/{n}")

    return result


def build_activity_ratio(train_csv: str, n: int, id_col: str) -> list:
    """
    Compute interaction-count activity ratio for each entity.
    Returns list of floats length n: ratio[i] = count[i] / max_count (or 0).
    """
    df = pd.read_csv(train_csv)
    counts = df[id_col].value_counts()
    max_count = float(counts.max()) if len(counts) > 0 else 1.0

    ratios = []
    for i in range(n):
        c = float(counts.get(i, 0))
        ratios.append(c / max_count)
    return ratios


def prepare_dataset(dataset_name: str, data_root: str, topk: int,
                    student_sem_file: str, question_sem_file: str,
                    knn_batch_size: int):
    data_dir = os.path.join(data_root, dataset_name)
    print(f"\n{'='*60}")
    print(f"Preparing KCD data for dataset: {dataset_name}")
    print(f"data_dir: {data_dir}")

    # info
    with open(os.path.join(data_dir, "info.json"), "r", encoding="utf-8") as f:
        info = json.load(f)
    student_n = int(info["student_cnt"])
    item_n = int(info["problem_cnt"])
    print(f"student_n={student_n}, item_n={item_n}")

    # semantic resources
    student_sem_path = os.path.join(data_dir, student_sem_file)
    question_sem_path = os.path.join(data_dir, question_sem_file)

    if not os.path.exists(student_sem_path):
        print(f"[SKIP] student semantic file not found: {student_sem_path}")
        return
    if not os.path.exists(question_sem_path):
        print(f"[SKIP] question semantic file not found: {question_sem_path}")
        return

    print("Loading semantic resources...")
    sem = build_semantic_resources(
        student_jsonl_path=student_sem_path,
        question_jsonl_path=question_sem_path,
        student_n=student_n,
        item_n=item_n
    )

    # user_emb.pkl: {student_id -> np.array}
    user_emb = {i: sem["student_semantics"][i] for i in range(student_n)}
    user_emb_path = os.path.join(data_dir, "user_emb.pkl")
    with open(user_emb_path, "wb") as f:
        pickle.dump(user_emb, f)
    print(f"Saved user_emb.pkl: {len(user_emb)} entries, dim={sem['student_semantics'].shape[1]}")

    # item_emb.pkl: {item_id -> np.array}
    item_emb = {i: sem["item_semantics"][i] for i in range(item_n)}
    item_emb_path = os.path.join(data_dir, "item_emb.pkl")
    with open(item_emb_path, "wb") as f:
        pickle.dump(item_emb, f)
    print(f"Saved item_emb.pkl: {len(item_emb)} entries, dim={sem['item_semantics'].shape[1]}")

    # similar_students.json
    print(f"Computing top-{topk} similar students (cosine)...")
    stu_knn = cosine_knn(sem["student_semantics"], topk=topk, batch_size=knn_batch_size)
    similar_stu_path = os.path.join(data_dir, "similar_students.json")
    with open(similar_stu_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in stu_knn.items()}, f)
    print(f"Saved similar_students.json")

    # similar_exercises.json
    print(f"Computing top-{topk} similar exercises (cosine)...")
    exe_knn = cosine_knn(sem["item_semantics"], topk=topk, batch_size=knn_batch_size)
    similar_exe_path = os.path.join(data_dir, "similar_exercises.json")
    with open(similar_exe_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in exe_knn.items()}, f)
    print(f"Saved similar_exercises.json")

    # stu_activity.json / exer_activity.json  (from train.csv)
    train_csv = os.path.join(data_dir, "train.csv")
    if not os.path.exists(train_csv):
        print(f"[SKIP] train.csv not found, skipping activity files")
    else:
        stu_ratio = build_activity_ratio(train_csv, student_n, "user_id")
        stu_act_path = os.path.join(data_dir, "stu_activity.json")
        with open(stu_act_path, "w", encoding="utf-8") as f:
            json.dump(stu_ratio, f)
        print(f"Saved stu_activity.json: min={min(stu_ratio):.4f} max={max(stu_ratio):.4f}")

        exer_ratio = build_activity_ratio(train_csv, item_n, "item_id")
        exer_act_path = os.path.join(data_dir, "exer_activity.json")
        with open(exer_act_path, "w", encoding="utf-8") as f:
            json.dump(exer_ratio, f)
        print(f"Saved exer_activity.json: min={min(exer_ratio):.4f} max={max(exer_ratio):.4f}")

    print(f"[DONE] {dataset_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare KCD auxiliary data files")
    parser.add_argument("--dataset", default="NIPs2020", type=str,
                        help="Dataset name (NIPs2020 / SHNU / XES3G5M)")
    parser.add_argument("--data-root", default="../data", type=str)
    parser.add_argument("--topk", default=10, type=int,
                        help="Number of top-k similar entities to retrieve")
    parser.add_argument("--knn-batch-size", default=512, type=int,
                        help="Batch size for k-NN similarity computation")
    parser.add_argument("--student-sem-file", default="student_semantics.jsonl", type=str)
    parser.add_argument("--question-sem-file", default="question_semantics.jsonl", type=str)
    parser.add_argument("--all", action="store_true",
                        help="Process all datasets: NIPs2020, SHNU, XES3G5M")
    args = parser.parse_args()

    data_root = args.data_root
    if not os.path.isabs(data_root):
        data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), data_root)

    if args.all:
        datasets = ["NIPs2020", "SHNU", "XES3G5M"]
    else:
        datasets = [args.dataset]

    for ds in datasets:
        prepare_dataset(
            dataset_name=ds,
            data_root=data_root,
            topk=args.topk,
            student_sem_file=args.student_sem_file,
            question_sem_file=args.question_sem_file,
            knn_batch_size=args.knn_batch_size
        )

    print("\nAll done. You can now run NCD_con (KCD-Beh) and NCD_gen (KCD-Sem) via main.py:")
    print("  python main.py -mn con -ds NIPs2020")
    print("  python main.py -mn gen -ds NIPs2020")
