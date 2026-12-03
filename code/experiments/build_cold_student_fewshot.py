import os
import json
import argparse
import random
from typing import List, Dict, Tuple

import pandas as pd


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)


def split_one_student(df_student: pd.DataFrame, shot: int, rng: random.Random) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split one cold student's interactions into support/query.

    Rules:
    - 0-shot: support empty, query = all
    - k-shot (k>0): if len(df_student) <= k, this student should NOT be used for this shot
      (caller should filter beforehand)
    """
    n = len(df_student)

    if shot == 0:
        support_df = df_student.iloc[0:0].copy()
        query_df = df_student.copy()
        return support_df, query_df

    indices = list(df_student.index)
    support_idx = set(rng.sample(indices, shot))
    support_df = df_student.loc[list(support_idx)].copy()
    query_df = df_student.loc[~df_student.index.isin(support_idx)].copy()

    return support_df, query_df


def build_fewshot_split(
    df_cold: pd.DataFrame,
    shots: List[int],
    seed: int,
    user_col: str = "user_id"
) -> Dict[int, Dict[str, pd.DataFrame]]:
    """
    Return:
    {
        shot: {
            "support": support_df,
            "query": query_df,
            "eligible_students": [...],
            "excluded_students": [...]
        }
    }
    """
    results = {}

    grouped = df_cold.groupby(user_col, sort=True)

    for shot in shots:
        rng = random.Random(seed + shot)

        support_parts = []
        query_parts = []
        eligible_students = []
        excluded_students = []

        for student_id, df_student in grouped:
            df_student = df_student.copy()

            # 0-shot: keep all cold students, no support
            if shot == 0:
                support_df, query_df = split_one_student(df_student, shot=0, rng=rng)
                support_parts.append(support_df)
                query_parts.append(query_df)
                eligible_students.append(int(student_id))
                continue

            # k-shot: require at least one query interaction left
            if len(df_student) <= shot:
                excluded_students.append(int(student_id))
                continue

            support_df, query_df = split_one_student(df_student, shot=shot, rng=rng)

            # sanity check
            if len(support_df) != shot:
                raise ValueError(
                    f"Student {student_id}: support size mismatch for shot={shot}, "
                    f"got {len(support_df)}"
                )
            if len(query_df) <= 0:
                raise ValueError(
                    f"Student {student_id}: empty query set for shot={shot}"
                )

            support_parts.append(support_df)
            query_parts.append(query_df)
            eligible_students.append(int(student_id))

        support_all = (
            pd.concat(support_parts, axis=0, ignore_index=True)
            if len(support_parts) > 0 else df_cold.iloc[0:0].copy()
        )
        query_all = (
            pd.concat(query_parts, axis=0, ignore_index=True)
            if len(query_parts) > 0 else df_cold.iloc[0:0].copy()
        )

        results[shot] = {
            "support": support_all,
            "query": query_all,
            "eligible_students": eligible_students,
            "excluded_students": excluded_students,
        }

    return results


def summarize_fewshot_result(
    original_df: pd.DataFrame,
    result_dict: Dict[int, Dict[str, pd.DataFrame]],
    user_col: str = "user_id",
    item_col: str = "item_id",
) -> Dict:
    summary = {
        "original_rows": int(len(original_df)),
        "original_student_coverage": int(original_df[user_col].nunique()) if len(original_df) > 0 else 0,
        "original_item_coverage": int(original_df[item_col].nunique()) if len(original_df) > 0 else 0,
        "shots": {}
    }

    for shot, pack in result_dict.items():
        support_df = pack["support"]
        query_df = pack["query"]
        eligible_students = pack["eligible_students"]
        excluded_students = pack["excluded_students"]

        summary["shots"][str(shot)] = {
            "eligible_student_count": int(len(eligible_students)),
            "excluded_student_count": int(len(excluded_students)),
            "support_rows": int(len(support_df)),
            "query_rows": int(len(query_df)),
            "support_student_coverage": int(support_df[user_col].nunique()) if len(support_df) > 0 else 0,
            "query_student_coverage": int(query_df[user_col].nunique()) if len(query_df) > 0 else 0,
            "support_item_coverage": int(support_df[item_col].nunique()) if len(support_df) > 0 else 0,
            "query_item_coverage": int(query_df[item_col].nunique()) if len(query_df) > 0 else 0,
            "eligible_students": eligible_students,
            "excluded_students": excluded_students,
        }

        if shot > 0:
            expected_support_rows = shot * len(eligible_students)
            summary["shots"][str(shot)]["expected_support_rows"] = int(expected_support_rows)
            summary["shots"][str(shot)]["support_rows_match_expectation"] = bool(
                len(support_df) == expected_support_rows
            )

    return summary


def print_dataset_summary(name: str, summary: Dict):
    print(f"===== {name} Few-shot Summary =====")
    print(f"original rows              : {summary['original_rows']}")
    print(f"original student coverage  : {summary['original_student_coverage']}")
    print(f"original item coverage     : {summary['original_item_coverage']}")
    print()

    for shot_str, s in summary["shots"].items():
        print(f"[shot={shot_str}]")
        print(f"eligible students          : {s['eligible_student_count']}")
        print(f"excluded students          : {s['excluded_student_count']}")
        print(f"support rows               : {s['support_rows']}")
        print(f"query rows                 : {s['query_rows']}")
        print(f"support student coverage   : {s['support_student_coverage']}")
        print(f"query student coverage     : {s['query_student_coverage']}")
        print(f"support item coverage      : {s['support_item_coverage']}")
        print(f"query item coverage        : {s['query_item_coverage']}")
        if shot_str != "0":
            print(f"expected support rows      : {s['expected_support_rows']}")
            print(f"support rows match expected: {s['support_rows_match_expectation']}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Build 0/5/10/20-shot support-query splits for cold-student evaluation."
    )
    parser.add_argument(
        "--data-dir",
        default="../data/NIPs2020_coldstu_20",
        type=str,
        help="Directory containing valid_cold.csv and test_cold.csv"
    )
    parser.add_argument(
        "--shots",
        default="0,5,10,20",
        type=str,
        help="Comma-separated few-shot settings, e.g. 0,5,10,20"
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed"
    )
    parser.add_argument(
        "--user-col",
        default="user_id",
        type=str,
        help="User/student id column name"
    )
    parser.add_argument(
        "--item-col",
        default="item_id",
        type=str,
        help="Item/question id column name"
    )
    args = parser.parse_args()

    data_dir = args.data_dir
    ensure_dir(data_dir)

    shots = [int(x.strip()) for x in args.shots.split(",") if x.strip() != ""]
    if len(shots) == 0:
        raise ValueError("No shots specified")
    if any(s < 0 for s in shots):
        raise ValueError("Shots must be non-negative integers")

    valid_cold_path = os.path.join(data_dir, "valid_cold.csv")
    test_cold_path = os.path.join(data_dir, "test_cold.csv")

    if not os.path.exists(valid_cold_path):
        raise FileNotFoundError(f"File not found: {valid_cold_path}")
    if not os.path.exists(test_cold_path):
        raise FileNotFoundError(f"File not found: {test_cold_path}")

    valid_cold_df = pd.read_csv(valid_cold_path)
    test_cold_df = pd.read_csv(test_cold_path)

    # build few-shot splits
    valid_results = build_fewshot_split(
        df_cold=valid_cold_df,
        shots=shots,
        seed=args.seed,
        user_col=args.user_col
    )
    test_results = build_fewshot_split(
        df_cold=test_cold_df,
        shots=shots,
        seed=args.seed,
        user_col=args.user_col
    )

    # save files
    for shot in shots:
        valid_support_path = os.path.join(data_dir, f"valid_cold_support_{shot}.csv")
        valid_query_path = os.path.join(data_dir, f"valid_cold_query_{shot}.csv")
        test_support_path = os.path.join(data_dir, f"test_cold_support_{shot}.csv")
        test_query_path = os.path.join(data_dir, f"test_cold_query_{shot}.csv")

        save_csv(valid_results[shot]["support"], valid_support_path)
        save_csv(valid_results[shot]["query"], valid_query_path)
        save_csv(test_results[shot]["support"], test_support_path)
        save_csv(test_results[shot]["query"], test_query_path)

    # save summary
    valid_summary = summarize_fewshot_result(
        original_df=valid_cold_df,
        result_dict=valid_results,
        user_col=args.user_col,
        item_col=args.item_col
    )
    test_summary = summarize_fewshot_result(
        original_df=test_cold_df,
        result_dict=test_results,
        user_col=args.user_col,
        item_col=args.item_col
    )

    final_summary = {
        "data_dir": data_dir,
        "seed": args.seed,
        "shots": shots,
        "valid_cold_summary": valid_summary,
        "test_cold_summary": test_summary,
    }

    summary_path = os.path.join(data_dir, "fewshot_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=2)

    # print
    print("Done.")
    print(f"data_dir      : {data_dir}")
    print(f"seed          : {args.seed}")
    print(f"shots         : {shots}")
    print(f"summary_json  : {summary_path}")
    print()

    print_dataset_summary("Valid Cold", valid_summary)
    print_dataset_summary("Test Cold", test_summary)

    print("Generated files:")
    for shot in shots:
        print(os.path.join(data_dir, f"valid_cold_support_{shot}.csv"))
        print(os.path.join(data_dir, f"valid_cold_query_{shot}.csv"))
        print(os.path.join(data_dir, f"test_cold_support_{shot}.csv"))
        print(os.path.join(data_dir, f"test_cold_query_{shot}.csv"))


if __name__ == "__main__":
    main()
