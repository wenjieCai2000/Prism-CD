#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate KCD text embedding files for each dataset.

Two backends are supported:
  --backend openai        Call OpenAI text-embedding-ada-002 (or another model).
                          Requires OPENAI_API_KEY env var or --api-key.
  --backend sentence      Use local sentence-transformers model (no API cost).
                          Default model: "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

For each dataset this script produces:
  user_emb.pkl            {student_id (int): np.ndarray}
  item_emb.pkl            {item_id    (int): np.ndarray}
  similar_students.json   {student_id (str): [top-k ids]}
  similar_exercises.json  {item_id    (str): [top-k ids]}
  stu_activity.json       [ratio_0, ratio_1, ...]  (indexed by student_id)
  exer_activity.json      [ratio_0, ratio_1, ...]  (indexed by item_id)

Student text:
  The "semantic_summary" field in student_semantics.jsonl is used directly.

Exercise text:
  No narrative text exists in question_semantics.jsonl.
  A template is used to generate text from structured fields:
      primary_kc, secondary_kcs, reasoning_pattern, steps_required,
      difficulty_source, error_source, official_subject_path.

Run from experiments/ directory:
    # Local model (no API cost):
    python embed_kcd_data.py --dataset NIPs2020 --backend sentence

    # OpenAI:
    python embed_kcd_data.py --dataset NIPs2020 --backend openai --api-key sk-...

    # All datasets:
    python embed_kcd_data.py --all --backend sentence
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# =========================================================
# Text generation from structured fields
# =========================================================

def student_to_text(obj: dict) -> str:
    """Use existing semantic_summary if present, else build from fields."""
    summary = obj.get("semantic_summary", "").strip()
    if summary:
        return summary

    parts = []
    primary = obj.get("primary_kcs", [])
    weak = obj.get("weak_kcs", [])
    if primary:
        parts.append("Strong knowledge areas: " + ", ".join(str(k) for k in primary) + ".")
    if weak:
        parts.append("Weak areas: " + ", ".join(str(k) for k in weak) + ".")

    err = obj.get("error_tendency", {})
    if err:
        top_err = sorted(err.items(), key=lambda x: -x[1])[:2]
        parts.append("Error tendency: " + ", ".join(f"{k}({v:.2f})" for k, v in top_err) + ".")

    traits = obj.get("learning_traits", {})
    if traits:
        parts.append("Learning traits: " + ", ".join(f"{k}={v:.2f}" for k, v in traits.items()) + ".")

    return " ".join(parts) if parts else "No summary available."


def exercise_to_text(obj: dict) -> str:
    """Build narrative text from question structured fields."""
    parts = []

    primary = obj.get("primary_kc", "")
    if primary:
        parts.append(f"This exercise primarily tests {primary}.")

    secondary = obj.get("secondary_kcs", [])
    if secondary:
        parts.append("It also involves: " + ", ".join(str(k) for k in secondary) + ".")

    path = obj.get("official_subject_path", [])
    if path:
        parts.append("Subject path: " + " > ".join(str(p) for p in path) + ".")

    reasoning = obj.get("reasoning_pattern", "")
    steps = obj.get("steps_required", 1)
    if reasoning:
        parts.append(f"Reasoning pattern required: {reasoning} ({steps} step(s)).")

    diff = obj.get("difficulty_source", "")
    if diff:
        parts.append(f"The main difficulty comes from {diff}.")

    err = obj.get("error_source", "")
    if err:
        parts.append(f"Common error type: {err}.")

    kc_actions = obj.get("kc_actions", {})
    if kc_actions:
        action_strs = []
        for kc, acts in list(kc_actions.items())[:3]:
            action_strs.append(f"{kc}: {', '.join(acts)}")
        parts.append("Required actions: " + "; ".join(action_strs) + ".")

    kc_level = obj.get("kc_mastery_level", {})
    if kc_level:
        level_strs = [f"{kc} ({lvl})" for kc, lvl in list(kc_level.items())[:3]]
        parts.append("Mastery level required: " + ", ".join(level_strs) + ".")

    return " ".join(parts) if parts else "No description available."


# =========================================================
# Embedding backends
# =========================================================

def embed_openai(texts: list, model: str, api_key: str, batch_size: int = 100, base_url: str = None) -> np.ndarray:
    """Call OpenAI embeddings API in batches. Returns [N, dim] float32 array."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package not installed. Run: pip install openai")

    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)
    all_embs = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start: start + batch_size]
        # Truncate very long texts
        batch = [t[:8000] for t in batch]

        retries = 3
        for attempt in range(retries):
            try:
                resp = client.embeddings.create(input=batch, model=model)
                embs = [item.embedding for item in resp.data]
                all_embs.extend(embs)
                break
            except Exception as e:
                if attempt < retries - 1:
                    print(f"  [RETRY {attempt+1}] {e}")
                    time.sleep(2 ** attempt)
                else:
                    raise

        end = min(start + batch_size, len(texts))
        print(f"  openai embed progress: {end}/{len(texts)}")

    return np.array(all_embs, dtype=np.float32)


def embed_sentence_transformers(texts: list, model_name: str, batch_size: int = 128, device: str = "cpu") -> np.ndarray:
    """Use sentence-transformers for local embedding. Returns [N, dim] float32 array."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers not installed. Run: pip install sentence-transformers"
        )

    print(f"  Loading SentenceTransformer: {model_name} on {device}")
    model = SentenceTransformer(model_name, device=device)

    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False
    )
    return np.array(embs, dtype=np.float32)


# =========================================================
# k-NN helpers (same as prepare_kcd_data.py)
# =========================================================

def cosine_knn(matrix: np.ndarray, topk: int, batch_size: int = 512) -> dict:
    n = matrix.shape[0]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    normed = matrix / norms
    result = {}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = normed[start:end]
        sims = chunk @ normed.T
        np.fill_diagonal(sims[:, start:end], -np.inf)
        top_indices = np.argsort(-sims, axis=1)[:, :topk]
        for local_i, global_i in enumerate(range(start, end)):
            result[global_i] = top_indices[local_i].tolist()
        if (start // batch_size) % 20 == 0:
            print(f"    knn progress: {end}/{n}")

    return result


def build_activity_ratio(train_csv: str, n: int, id_col: str) -> list:
    import pandas as pd
    df = pd.read_csv(train_csv)
    counts = df[id_col].value_counts()
    max_count = float(counts.max()) if len(counts) > 0 else 1.0
    return [float(counts.get(i, 0)) / max_count for i in range(n)]


# =========================================================
# Cache helpers: save/load intermediate embeddings
# =========================================================

def _cache_path(data_dir: str, kind: str) -> str:
    return os.path.join(data_dir, f"_kcd_{kind}_emb_cache.npy")


def _save_cache(arr: np.ndarray, data_dir: str, kind: str):
    np.save(_cache_path(data_dir, kind), arr)


def _load_cache(data_dir: str, kind: str):
    p = _cache_path(data_dir, kind)
    if os.path.exists(p):
        return np.load(p)
    return None


# =========================================================
# Main per-dataset pipeline
# =========================================================

def load_jsonl(path: str) -> list:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def process_dataset(dataset_name: str, data_root: str, args):
    data_dir = os.path.join(data_root, dataset_name)
    print(f"\n{'='*60}")
    print(f"Processing: {dataset_name}  (data_dir={data_dir})")

    with open(os.path.join(data_dir, "info.json"), "r", encoding="utf-8") as f:
        info = json.load(f)
    student_n = int(info["student_cnt"])
    item_n = int(info["problem_cnt"])
    print(f"student_n={student_n}, item_n={item_n}")

    stu_jsonl = os.path.join(data_dir, args.student_sem_file)
    que_jsonl = os.path.join(data_dir, args.question_sem_file)

    if not os.path.exists(stu_jsonl):
        print(f"[SKIP] missing: {stu_jsonl}")
        return
    if not os.path.exists(que_jsonl):
        print(f"[SKIP] missing: {que_jsonl}")
        return

    # ---- build / load student texts ----
    print("Building student texts...")
    stu_records = load_jsonl(stu_jsonl)
    stu_id2text = {}
    for obj in stu_records:
        sid_raw = obj.get("student_id", obj.get("user_id", obj.get("id")))
        if sid_raw is None:
            continue
        sid = int(sid_raw)
        stu_id2text[sid] = student_to_text(obj)

    stu_texts = []
    for i in range(student_n):
        stu_texts.append(stu_id2text.get(i, "No information available."))

    nonempty = sum(1 for t in stu_texts if t != "No information available.")
    has_summary = sum(1 for obj in stu_records if obj.get("semantic_summary", "").strip())
    print(f"  student texts: {len(stu_texts)}, non-empty={nonempty}, has_summary={has_summary}")

    # ---- build / load exercise texts ----
    # Priority: exer_profiles_kcd.jsonl (Path B, LLM summarization)
    #           -> question_semantics.jsonl template (Path A, fallback)
    exer_profiles_path = os.path.join(data_dir, "exer_profiles_kcd.jsonl")
    if os.path.exists(exer_profiles_path):
        print(f"Building exercise texts from KCD profiles: {exer_profiles_path}")
        profile_records = load_jsonl(exer_profiles_path)
        que_id2text = {}
        for obj in profile_records:
            qid_raw = obj.get("question_id", obj.get("item_id", obj.get("id")))
            if qid_raw is None:
                continue
            qid = int(qid_raw)
            summary = obj.get("summarization", "").strip()
            if summary:
                que_id2text[qid] = summary
        print(f"  Loaded KCD exercise profiles: {len(que_id2text)} entries (Path B)")
    else:
        print(f"  [INFO] exer_profiles_kcd.jsonl not found, falling back to template (Path A)")
        print(f"  Run llm_inference/question_semantics/generate_kcd_exer_profiles.py to use Path B")

    # Fill remaining with template fallback from question_semantics.jsonl
    print("Building exercise texts (template fallback for missing)...")
    que_records = load_jsonl(que_jsonl)
    for obj in que_records:
        qid_raw = obj.get("question_id", obj.get("item_id", obj.get("id")))
        if qid_raw is None:
            continue
        qid = int(qid_raw)
        if qid not in que_id2text:   # don't overwrite LLM summaries
            que_id2text[qid] = exercise_to_text(obj)

    que_texts = []
    for i in range(item_n):
        que_texts.append(que_id2text.get(i, "No information available."))
    print(f"  exercise texts: {len(que_texts)} (non-empty: {sum(1 for t in que_texts if t != 'No information available.')})")

    # ---- embed ----
    def do_embed(texts: list, kind: str) -> np.ndarray:
        if not args.recompute:
            cached = _load_cache(data_dir, kind)
            if cached is not None and cached.shape[0] == len(texts):
                print(f"  [CACHE HIT] {kind} embeddings: {cached.shape}")
                return cached

        print(f"  Embedding {len(texts)} {kind} texts via backend={args.backend}...")

        if args.backend == "openai":
            arr = embed_openai(texts, model=args.openai_model, api_key=args.api_key,
                               batch_size=args.batch_size, base_url=args.base_url)
        elif args.backend == "sentence":
            arr = embed_sentence_transformers(texts, model_name=args.sentence_model,
                                              batch_size=args.batch_size, device=args.device)
        else:
            raise ValueError(f"Unknown backend: {args.backend}")

        _save_cache(arr, data_dir, kind)
        print(f"  {kind} embeddings: {arr.shape}")
        return arr

    stu_emb_arr = do_embed(stu_texts, "student")
    que_emb_arr = do_embed(que_texts, "exercise")

    # ---- save user_emb.pkl / item_emb.pkl ----
    user_emb = {i: stu_emb_arr[i] for i in range(student_n)}
    item_emb = {i: que_emb_arr[i] for i in range(item_n)}

    with open(os.path.join(data_dir, "user_emb.pkl"), "wb") as f:
        pickle.dump(user_emb, f)
    print(f"Saved user_emb.pkl  dim={stu_emb_arr.shape[1]}")

    with open(os.path.join(data_dir, "item_emb.pkl"), "wb") as f:
        pickle.dump(item_emb, f)
    print(f"Saved item_emb.pkl  dim={que_emb_arr.shape[1]}")

    # ---- similar entities ----
    print(f"Computing top-{args.topk} similar students...")
    stu_knn = cosine_knn(stu_emb_arr, topk=args.topk, batch_size=args.knn_batch_size)
    with open(os.path.join(data_dir, "similar_students.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in stu_knn.items()}, f)
    print("Saved similar_students.json")

    print(f"Computing top-{args.topk} similar exercises...")
    exe_knn = cosine_knn(que_emb_arr, topk=args.topk, batch_size=args.knn_batch_size)
    with open(os.path.join(data_dir, "similar_exercises.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in exe_knn.items()}, f)
    print("Saved similar_exercises.json")

    # ---- activity ratios ----
    train_csv = os.path.join(data_dir, "train.csv")
    if os.path.exists(train_csv):
        stu_ratio = build_activity_ratio(train_csv, student_n, "user_id")
        with open(os.path.join(data_dir, "stu_activity.json"), "w", encoding="utf-8") as f:
            json.dump(stu_ratio, f)
        print(f"Saved stu_activity.json  min={min(stu_ratio):.4f} max={max(stu_ratio):.4f}")

        exer_ratio = build_activity_ratio(train_csv, item_n, "item_id")
        with open(os.path.join(data_dir, "exer_activity.json"), "w", encoding="utf-8") as f:
            json.dump(exer_ratio, f)
        print(f"Saved exer_activity.json  min={min(exer_ratio):.4f} max={max(exer_ratio):.4f}")
    else:
        print(f"[SKIP] train.csv not found, skipping activity files")

    print(f"[DONE] {dataset_name}")


# =========================================================
# Entry point
# =========================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate KCD text embedding data files")

    # Dataset selection
    parser.add_argument("--dataset", default="NIPs2020", type=str)
    parser.add_argument("--data-root", default="../data", type=str)
    parser.add_argument("--all", action="store_true", help="Process all datasets")

    # Semantic file names
    parser.add_argument("--student-sem-file", default="student_semantics.jsonl", type=str)
    parser.add_argument("--question-sem-file", default="question_semantics.jsonl", type=str)

    # Backend
    parser.add_argument("--backend", default="sentence",
                        choices=["openai", "sentence"],
                        help="Embedding backend: openai or sentence-transformers (local)")

    # OpenAI settings
    parser.add_argument("--api-key", default=None, type=str,
                        help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--base-url", default=None, type=str,
                        help="API base URL for relay/proxy services (leave empty for official OpenAI)")
    parser.add_argument("--openai-model", default="text-embedding-ada-002", type=str,
                        help="OpenAI embedding model name")

    # sentence-transformers settings
    parser.add_argument("--sentence-model",
                        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
                        type=str,
                        help="HuggingFace model name for local embedding")
    parser.add_argument("--device", default="cpu", type=str,
                        help="Device for sentence-transformers: cpu / cuda / cuda:0")

    # Common
    parser.add_argument("--batch-size", default=64, type=int,
                        help="Batch size for embedding (OpenAI: 100, sentence: 64)")
    parser.add_argument("--topk", default=10, type=int,
                        help="Number of similar entities to retrieve")
    parser.add_argument("--knn-batch-size", default=512, type=int)
    parser.add_argument("--recompute", action="store_true",
                        help="Recompute embeddings even if cache exists")

    args = parser.parse_args()

    # Resolve API key
    if args.backend == "openai" and args.api_key is None:
        args.api_key = os.environ.get("OPENAI_API_KEY", None)
        if args.api_key is None:
            print("ERROR: OpenAI backend requires --api-key or OPENAI_API_KEY env var")
            sys.exit(1)

    # Resolve data root
    data_root = args.data_root
    if not os.path.isabs(data_root):
        data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), data_root)

    datasets = ["NIPs2020", "SHNU", "XES3G5M"] if args.all else [args.dataset]

    for ds in datasets:
        process_dataset(dataset_name=ds, data_root=data_root, args=args)

    print("\n" + "="*60)
    print("All done. Now run NCD_con / NCD_gen:")
    print("  python main.py -mn con -ds NIPs2020")
    print("  python main.py -mn gen -ds NIPs2020")
