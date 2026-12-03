import os
import json
import random
import argparse

import pandas as pd


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)


def safe_unique_count(df: pd.DataFrame, col: str) -> int:
    if df is None or len(df) == 0:
        return 0
    return int(df[col].nunique())


def count_rows(df: pd.DataFrame) -> int:
    if df is None:
        return 0
    return int(len(df))


def summarize_split(train_df, valid_df, test_df, warm_set, cold_set):
    # -----------------------------
    # student counts
    # -----------------------------
    stats = {}

    stats["num_students_total_in_split_space"] = int(len(warm_set) + len(cold_set))
    stats["num_warm_students"] = int(len(warm_set))
    stats["num_cold_students"] = int(len(cold_set))

    # -----------------------------
    # train summary
    # -----------------------------
    stats["train_rows"] = count_rows(train_df)
    stats["train_unique_students"] = safe_unique_count(train_df, "user_id")
    stats["train_unique_items"] = safe_unique_count(train_df, "item_id")

    # strict student-cold split下，train里理论上不该再有cold student
    train_warm_df = train_df[train_df["user_id"].isin(warm_set)].copy()
    train_cold_df = train_df[train_df["user_id"].isin(cold_set)].copy()

    stats["train_warm_rows"] = count_rows(train_warm_df)
    stats["train_cold_rows"] = count_rows(train_cold_df)
    stats["train_warm_student_coverage"] = safe_unique_count(train_warm_df, "user_id")
    stats["train_cold_student_coverage"] = safe_unique_count(train_cold_df, "user_id")

    # -----------------------------
    # valid summary
    # -----------------------------
    stats["valid_rows"] = count_rows(valid_df)
    stats["valid_unique_students"] = safe_unique_count(valid_df, "user_id")
    stats["valid_unique_items"] = safe_unique_count(valid_df, "item_id")

    valid_warm_df = valid_df[valid_df["user_id"].isin(warm_set)].copy()
    valid_cold_df = valid_df[valid_df["user_id"].isin(cold_set)].copy()

    stats["valid_warm_rows"] = count_rows(valid_warm_df)
    stats["valid_cold_rows"] = count_rows(valid_cold_df)

    stats["valid_warm_student_coverage"] = safe_unique_count(valid_warm_df, "user_id")
    stats["valid_cold_student_coverage"] = safe_unique_count(valid_cold_df, "user_id")

    stats["valid_warm_item_coverage"] = safe_unique_count(valid_warm_df, "item_id")
    stats["valid_cold_item_coverage"] = safe_unique_count(valid_cold_df, "item_id")

    # -----------------------------
    # test summary
    # -----------------------------
    stats["test_rows"] = count_rows(test_df)
    stats["test_unique_students"] = safe_unique_count(test_df, "user_id")
    stats["test_unique_items"] = safe_unique_count(test_df, "item_id")

    test_warm_df = test_df[test_df["user_id"].isin(warm_set)].copy()
    test_cold_df = test_df[test_df["user_id"].isin(cold_set)].copy()

    stats["test_warm_rows"] = count_rows(test_warm_df)
    stats["test_cold_rows"] = count_rows(test_cold_df)

    stats["test_warm_student_coverage"] = safe_unique_count(test_warm_df, "user_id")
    stats["test_cold_student_coverage"] = safe_unique_count(test_cold_df, "user_id")

    stats["test_warm_item_coverage"] = safe_unique_count(test_warm_df, "item_id")
    stats["test_cold_item_coverage"] = safe_unique_count(test_cold_df, "item_id")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Build student-cold-start splits for cognitive diagnosis experiments."
    )
    parser.add_argument(
        "--input-dir",
        default="../data/NIPs2020",
        type=str,
        help="Source dataset directory, e.g. ../data/NIPs2020"
    )
    parser.add_argument(
        "--output-dir",
        default="../data/NIPs2020_coldstu_20",
        type=str,
        help="Output directory for cold-start split, e.g. ../data/NIPs2020_coldstu_20"
    )
    parser.add_argument(
        "--cold-ratio",
        default=0.2,
        type=float,
        help="Ratio of students used as cold students, e.g. 0.2"
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed"
    )
    parser.add_argument(
        "--copy-semantic-files",
        action="store_true",
        help="Copy optional semantic/profile files if found. "
             "Note: for strict student-cold experiments, student semantics should be rebuilt from split train.csv."
    )
    args = parser.parse_args()

    if not (0.0 < args.cold_ratio < 1.0):
        raise ValueError("--cold-ratio must be between 0 and 1")

    input_dir = args.input_dir
    output_dir = args.output_dir
    ensure_dir(output_dir)

    train_path = os.path.join(input_dir, "train.csv")
    valid_path = os.path.join(input_dir, "valid.csv")
    test_path = os.path.join(input_dir, "test.csv")
    item_path = os.path.join(input_dir, "item.csv")
    info_path = os.path.join(input_dir, "info.json")

    train_df = pd.read_csv(train_path)
    valid_df = pd.read_csv(valid_path)
    test_df = pd.read_csv(test_path)
    item_df = pd.read_csv(item_path)

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    if "student_cnt" in info:
        all_student_ids = list(range(int(info["student_cnt"])))
    else:
        all_student_ids = sorted(
            set(train_df["user_id"].astype(int).tolist())
            | set(valid_df["user_id"].astype(int).tolist())
            | set(test_df["user_id"].astype(int).tolist())
        )

    if len(all_student_ids) == 0:
        raise ValueError("No students found in dataset")

    rng = random.Random(args.seed)
    cold_count = max(1, int(round(len(all_student_ids) * args.cold_ratio)))
    cold_students = sorted(rng.sample(all_student_ids, cold_count))
    cold_set = set(cold_students)
    warm_set = set(all_student_ids) - cold_set

    # -----------------------------
    # training set: remove all cold-student interactions
    # -----------------------------
    train_new = train_df[~train_df["user_id"].isin(cold_set)].copy()

    # -----------------------------
    # validation split
    # -----------------------------
    valid_warm = valid_df[valid_df["user_id"].isin(warm_set)].copy()
    valid_cold = valid_df[valid_df["user_id"].isin(cold_set)].copy()

    # -----------------------------
    # test split
    # -----------------------------
    test_warm = test_df[test_df["user_id"].isin(warm_set)].copy()
    test_cold = test_df[test_df["user_id"].isin(cold_set)].copy()

    # keep full valid/test too
    valid_new = valid_df.copy()
    test_new = test_df.copy()

    # -----------------------------
    # save split files
    # -----------------------------
    save_csv(train_new, os.path.join(output_dir, "train.csv"))
    save_csv(valid_new, os.path.join(output_dir, "valid.csv"))
    save_csv(test_new, os.path.join(output_dir, "test.csv"))
    save_csv(valid_warm, os.path.join(output_dir, "valid_warm.csv"))
    save_csv(valid_cold, os.path.join(output_dir, "valid_cold.csv"))
    save_csv(test_warm, os.path.join(output_dir, "test_warm.csv"))
    save_csv(test_cold, os.path.join(output_dir, "test_cold.csv"))

    # -----------------------------
    # copy static files
    # -----------------------------
    save_csv(item_df, os.path.join(output_dir, "item.csv"))
    with open(os.path.join(output_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    # -----------------------------
    # optional files
    # -----------------------------
    optional_files = [
        "student_semantics.jsonl",
        "question_semantics.jsonl",
        "student_semantics_teacher.jsonl",
        "question_semantics_teacher.jsonl",
        "student_semantics_student.jsonl",
        "question_semantics_student.jsonl",
        "user_emb.pkl",
        "item_emb.pkl",
        "stu_activity.json",
        "exer_activity.json",
        "similar_students.json",
        "similar_exercises.json",
    ]

    if args.copy_semantic_files:
        for name in optional_files:
            src = os.path.join(input_dir, name)
            dst = os.path.join(output_dir, name)
            if os.path.exists(src):
                with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                    fdst.write(fsrc.read())

    observed_train_students_before = sorted(train_df["user_id"].astype(int).unique().tolist())
    observed_train_students_after = sorted(train_new["user_id"].astype(int).unique().tolist())

    # -----------------------------
    # save cold student metadata
    # -----------------------------
    cold_meta = {
        "seed": args.seed,
        "cold_ratio": args.cold_ratio,
        "num_students_total": len(all_student_ids),
        "num_cold_students": len(cold_students),
        "num_warm_students": len(warm_set),
        "cold_students": cold_students,
        "num_train_students_before": len(observed_train_students_before),
        "num_train_students_after": len(observed_train_students_after),
    }

    with open(os.path.join(output_dir, "cold_students.json"), "w", encoding="utf-8") as f:
        json.dump(cold_meta, f, ensure_ascii=False, indent=2)

    # -----------------------------
    # save statistics summary
    # -----------------------------
    split_stats = summarize_split(
        train_df=train_new,
        valid_df=valid_new,
        test_df=test_new,
        warm_set=warm_set,
        cold_set=cold_set
    )

    split_stats.update({
        "seed": args.seed,
        "cold_ratio": args.cold_ratio,
        "output_dir": output_dir,
    })

    with open(os.path.join(output_dir, "split_summary.json"), "w", encoding="utf-8") as f:
        json.dump(split_stats, f, ensure_ascii=False, indent=2)

    # -----------------------------
    # print summary
    # -----------------------------
    print("Done.")
    print(f"input_dir={input_dir}")
    print(f"output_dir={output_dir}")
    print()

    print("===== Student Split Summary =====")
    print(f"total students      : {split_stats['num_students_total_in_split_space']}")
    print(f"warm students       : {split_stats['num_warm_students']}")
    print(f"cold students       : {split_stats['num_cold_students']}")
    print()

    print("===== Train Summary =====")
    print(f"train rows          : {split_stats['train_rows']}")
    print(f"train unique stu    : {split_stats['train_unique_students']}")
    print(f"train unique item   : {split_stats['train_unique_items']}")
    print(f"train warm rows     : {split_stats['train_warm_rows']}")
    print(f"train cold rows     : {split_stats['train_cold_rows']}")
    print(f"train warm coverage : {split_stats['train_warm_student_coverage']}")
    print(f"train cold coverage : {split_stats['train_cold_student_coverage']}")
    print()

    print("===== Valid Summary =====")
    print(f"valid rows          : {split_stats['valid_rows']}")
    print(f"valid warm rows     : {split_stats['valid_warm_rows']}")
    print(f"valid cold rows     : {split_stats['valid_cold_rows']}")
    print(f"valid warm stu cov  : {split_stats['valid_warm_student_coverage']}")
    print(f"valid cold stu cov  : {split_stats['valid_cold_student_coverage']}")
    print(f"valid warm item cov : {split_stats['valid_warm_item_coverage']}")
    print(f"valid cold item cov : {split_stats['valid_cold_item_coverage']}")
    print()

    print("===== Test Summary =====")
    print(f"test rows           : {split_stats['test_rows']}")
    print(f"test warm rows      : {split_stats['test_warm_rows']}")
    print(f"test cold rows      : {split_stats['test_cold_rows']}")
    print(f"test warm stu cov   : {split_stats['test_warm_student_coverage']}")
    print(f"test cold stu cov   : {split_stats['test_cold_student_coverage']}")
    print(f"test warm item cov  : {split_stats['test_warm_item_coverage']}")
    print(f"test cold item cov  : {split_stats['test_cold_item_coverage']}")
    print()

    print(f"cold_students_json  : {os.path.join(output_dir, 'cold_students.json')}")
    print(f"split_summary_json  : {os.path.join(output_dir, 'split_summary.json')}")


if __name__ == "__main__":
    main()
