import os
import json
import random
import argparse

import pandas as pd


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description="Build item-cold-start splits for cognitive diagnosis experiments.")
    parser.add_argument("--input-dir", default="../data/NIPs2020", type=str,
                        help="Source dataset directory, e.g. ../data/NIPs2020")
    parser.add_argument("--output-dir", default="../data/NIPs2020_colditem_30", type=str,
                        help="Output directory for cold-start split, e.g. ../data/NIPs2020_colditem_10")
    parser.add_argument("--cold-ratio", default=0.3, type=float,
                        help="Ratio of items used as cold items, e.g. 0.2")
    parser.add_argument("--seed", default=42, type=int,
                        help="Random seed")
    parser.add_argument("--copy-semantic-files", action="store_true",
                        help="Copy student/question semantic jsonl files if found")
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

    all_item_ids = sorted(item_df["item_id"].astype(int).unique().tolist())
    if len(all_item_ids) == 0:
        raise ValueError("No items found in item.csv")

    rng = random.Random(args.seed)
    cold_count = max(1, int(round(len(all_item_ids) * args.cold_ratio)))
    cold_items = sorted(rng.sample(all_item_ids, cold_count))
    cold_set = set(cold_items)
    warm_set = set(all_item_ids) - cold_set

    # training set: remove all cold-item interactions
    train_new = train_df[~train_df["item_id"].isin(cold_set)].copy()

    # validation split
    valid_warm = valid_df[valid_df["item_id"].isin(warm_set)].copy()
    valid_cold = valid_df[valid_df["item_id"].isin(cold_set)].copy()

    # test split
    test_warm = test_df[test_df["item_id"].isin(warm_set)].copy()
    test_cold = test_df[test_df["item_id"].isin(cold_set)].copy()

    # keep full valid/test too
    valid_new = valid_df.copy()
    test_new = test_df.copy()

    save_csv(train_new, os.path.join(output_dir, "train.csv"))
    save_csv(valid_new, os.path.join(output_dir, "valid.csv"))
    save_csv(test_new, os.path.join(output_dir, "test.csv"))
    save_csv(valid_warm, os.path.join(output_dir, "valid_warm.csv"))
    save_csv(valid_cold, os.path.join(output_dir, "valid_cold.csv"))
    save_csv(test_warm, os.path.join(output_dir, "test_warm.csv"))
    save_csv(test_cold, os.path.join(output_dir, "test_cold.csv"))

    # copy static files
    save_csv(item_df, os.path.join(output_dir, "item.csv"))
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    with open(os.path.join(output_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    # optional files
    optional_files = [
        "student_semantics.jsonl",
        "question_semantics.jsonl",
        "student_semantics_teacher.jsonl",
        "question_semantics_teacher.jsonl",
        "student_semantics_student.jsonl",
        "question_semantics_student.jsonl",
    ]
    if args.copy_semantic_files:
        for name in optional_files:
            src = os.path.join(input_dir, name)
            dst = os.path.join(output_dir, name)
            if os.path.exists(src):
                with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                    fdst.write(fsrc.read())

    with open(os.path.join(output_dir, "cold_items.json"), "w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed,
            "cold_ratio": args.cold_ratio,
            "num_items": len(all_item_ids),
            "num_cold_items": len(cold_items),
            "cold_items": cold_items
        }, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"input_dir={input_dir}")
    print(f"output_dir={output_dir}")
    print(f"num_items={len(all_item_ids)}")
    print(f"num_cold_items={len(cold_items)}")
    print(f"train_rows_before={len(train_df)}, train_rows_after={len(train_new)}")
    print(f"valid_warm={len(valid_warm)}, valid_cold={len(valid_cold)}")
    print(f"test_warm={len(test_warm)}, test_cold={len(test_cold)}")


if __name__ == "__main__":
    main()
