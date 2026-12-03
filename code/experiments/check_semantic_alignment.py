#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_semantic_alignment.py

用途：
1. 检查 student_semantics.jsonl / question_semantics.jsonl 与训练数据中的 user_id / item_id 是否对齐
2. 检查是否存在 1-based / 0-based 偏移
3. 检查语义文件覆盖率、重复 ID、越界 ID
4. 检查按你当前 build_semantic_resources 逻辑构造后，student/item semantic 是否大量零行

推荐放在项目脚本目录下，与 main.py 同级运行。

示例：
python check_semantic_alignment.py --dataset NIPs2020
python check_semantic_alignment.py --dataset NIPs2020 --data-root ../data \
    --student-sem-file student_semantics.jsonl \
    --question-sem-file question_semantics.jsonl
"""

import os
import json
import ast
import argparse
from collections import Counter

import numpy as np
import pandas as pd


def load_jsonl(filepath: str):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except Exception as e:
                print(f"[WARN] jsonl parse failed at line {line_no}: {e}")
    return data


def safe_int(x):
    try:
        return int(x)
    except Exception:
        return None


def detect_id_style(ids):
    """
    粗略判断一组 ID 更像 0-based 还是 1-based。
    """
    if not ids:
        return "unknown"
    ids = sorted(set(ids))
    if ids[0] == 0:
        return "likely_0_based"
    if ids[0] == 1:
        return "likely_1_based"
    return "unknown"


def overlap_stats(raw_ids, target_ids, name="id"):
    """
    返回原始 overlap、-1 偏移 overlap、+1 偏移 overlap
    """
    raw_set = set(raw_ids)
    target_set = set(target_ids)

    exact = len(raw_set & target_set)
    minus1 = len({x - 1 for x in raw_set} & target_set)
    plus1 = len({x + 1 for x in raw_set} & target_set)

    return {
        "name": name,
        "raw_unique": len(raw_set),
        "target_unique": len(target_set),
        "exact_overlap": exact,
        "minus1_overlap": minus1,
        "plus1_overlap": plus1,
        "exact_ratio_vs_raw": exact / max(len(raw_set), 1),
        "minus1_ratio_vs_raw": minus1 / max(len(raw_set), 1),
        "plus1_ratio_vs_raw": plus1 / max(len(raw_set), 1),
    }


def print_overlap_report(stats, title):
    print(f"\n[CHECK] {title}")
    print(f"  raw_unique={stats['raw_unique']}, target_unique={stats['target_unique']}")
    print(f"  exact_overlap = {stats['exact_overlap']} ({stats['exact_ratio_vs_raw']:.2%} of raw)")
    print(f"  minus1_overlap= {stats['minus1_overlap']} ({stats['minus1_ratio_vs_raw']:.2%} of raw)")
    print(f"  plus1_overlap = {stats['plus1_overlap']} ({stats['plus1_ratio_vs_raw']:.2%} of raw)")


def summarize_ids(name, ids):
    ids = [x for x in ids if x is not None]
    if not ids:
        print(f"[INFO] {name}: empty")
        return
    print(f"[INFO] {name}: count={len(ids)}, unique={len(set(ids))}, min={min(ids)}, max={max(ids)}, style={detect_id_style(ids)}")


def find_duplicates(ids):
    cnt = Counter(ids)
    dup = [k for k, v in cnt.items() if v > 1]
    return dup


def build_semantic_resources_like_current_logic(student_jsonl_path: str, question_jsonl_path: str, student_n: int, item_n: int):
    """
    基本复制你当前 utilsV2.py 中 build_semantic_resources 的核心逻辑，
    仅用于诊断，不参与训练。
    """
    students = load_jsonl(student_jsonl_path)
    questions = load_jsonl(question_jsonl_path)

    kc_vocab = set()
    action_vocab = set()
    reason_vocab = set()
    error_vocab = set()
    trait_vocab = set()
    difficulty_vocab = set()
    step_keys = ["1", "2", "3", "4_plus"]

    for s in students:
        kc_vocab.update(s.get("primary_kcs", []))
        kc_vocab.update(s.get("weak_kcs", []))
        kc_vocab.update(s.get("kc_mastery", {}).keys())
        reason_vocab.update(s.get("reasoning_pattern_strength", {}).keys())
        error_vocab.update(s.get("error_tendency", {}).keys())
        trait_vocab.update(s.get("learning_traits", {}).keys())

    for q in questions:
        if q.get("primary_kc") is not None:
            kc_vocab.add(q["primary_kc"])
        kc_vocab.update(q.get("secondary_kcs", []))
        kc_vocab.update(q.get("kc_weights", {}).keys())
        kc_vocab.update(q.get("kc_mastery_level", {}).keys())
        kc_vocab.update(q.get("official_subject_path", []))

        for _, acts in q.get("kc_actions", {}).items():
            action_vocab.update(acts)

        if q.get("reasoning_pattern") is not None:
            reason_vocab.add(q["reasoning_pattern"])
        if q.get("error_source") is not None:
            error_vocab.add(q["error_source"])
        if q.get("difficulty_source") is not None:
            difficulty_vocab.add(q["difficulty_source"])

    kc_list = sorted(kc_vocab)
    action_list = sorted(action_vocab)
    reason_list = sorted(reason_vocab)
    error_list = sorted(error_vocab)
    trait_list = sorted(trait_vocab)
    difficulty_list = sorted(difficulty_vocab)

    kc2idx = {k: i for i, k in enumerate(kc_list)}
    action2idx = {k: i for i, k in enumerate(action_list)}
    reason2idx = {k: i for i, k in enumerate(reason_list)}
    error2idx = {k: i for i, k in enumerate(error_list)}
    trait2idx = {k: i for i, k in enumerate(trait_list)}
    difficulty2idx = {k: i for i, k in enumerate(difficulty_list)}
    step2idx = {k: i for i, k in enumerate(step_keys)}

    mastery_level_map = {
        "basic_recall": 0.30,
        "basic_procedure": 0.45,
        "fluent_procedure": 0.75,
        "conceptual_understanding": 0.70,
        "strategic_flexibility": 0.85
    }

    K = len(kc_list)
    A = len(action_list)
    R = len(reason_list)
    E = len(error_list)
    T = len(trait_list)
    D = len(difficulty_list)
    S = len(step_keys)

    student_kc_mastery = np.zeros((student_n, K), dtype=np.float32)
    student_primary_hot = np.zeros((student_n, K), dtype=np.float32)
    student_weak_hot = np.zeros((student_n, K), dtype=np.float32)
    student_reasoning = np.zeros((student_n, R), dtype=np.float32)
    student_error = np.zeros((student_n, E), dtype=np.float32)
    student_traits = np.zeros((student_n, T), dtype=np.float32)
    student_steps = np.zeros((student_n, S), dtype=np.float32)

    valid_student_cnt = 0
    for s in students:
        sid = safe_int(s.get("student_id"))
        if sid is None or sid < 0 or sid >= student_n:
            continue
        valid_student_cnt += 1

        for kc, v in s.get("kc_mastery", {}).items():
            if kc in kc2idx:
                student_kc_mastery[sid, kc2idx[kc]] = float(v)

        for kc in s.get("primary_kcs", []):
            if kc in kc2idx:
                student_primary_hot[sid, kc2idx[kc]] = 1.0

        for kc in s.get("weak_kcs", []):
            if kc in kc2idx:
                student_weak_hot[sid, kc2idx[kc]] = 1.0

        for k, v in s.get("reasoning_pattern_strength", {}).items():
            if k in reason2idx:
                student_reasoning[sid, reason2idx[k]] = float(v)

        for k, v in s.get("error_tendency", {}).items():
            if k in error2idx:
                student_error[sid, error2idx[k]] = float(v)

        for k, v in s.get("learning_traits", {}).items():
            if k in trait2idx:
                student_traits[sid, trait2idx[k]] = float(v)

        for k, v in s.get("steps_tolerance", {}).items():
            if k in step2idx:
                student_steps[sid, step2idx[k]] = float(v)

    student_semantics = np.concatenate([
        student_kc_mastery,
        student_primary_hot,
        student_weak_hot,
        student_reasoning,
        student_error,
        student_traits,
        student_steps
    ], axis=1).astype(np.float32)

    item_kc_requirements = np.zeros((item_n, K), dtype=np.float32)
    item_action = np.zeros((item_n, A), dtype=np.float32)
    item_reasoning = np.zeros((item_n, R), dtype=np.float32)
    item_error = np.zeros((item_n, E), dtype=np.float32)
    item_difficulty = np.zeros((item_n, D), dtype=np.float32)
    item_steps = np.zeros((item_n, S), dtype=np.float32)
    item_subject_path = np.zeros((item_n, K), dtype=np.float32)

    valid_question_cnt = 0
    for q in questions:
        qid = safe_int(q.get("question_id"))
        if qid is None or qid < 0 or qid >= item_n:
            continue
        valid_question_cnt += 1

        kc_weights = q.get("kc_weights", {})
        kc_mastery_level = q.get("kc_mastery_level", {})

        if len(kc_weights) > 0:
            for kc, w in kc_weights.items():
                if kc not in kc2idx:
                    continue
                lvl = kc_mastery_level.get(kc, "basic_procedure")
                req = float(w) * float(mastery_level_map.get(lvl, 0.50))
                item_kc_requirements[qid, kc2idx[kc]] = req
        else:
            primary_kc = q.get("primary_kc", None)
            secondary_kcs = q.get("secondary_kcs", [])
            if primary_kc in kc2idx:
                item_kc_requirements[qid, kc2idx[primary_kc]] = 0.7
            for kc in secondary_kcs:
                if kc in kc2idx:
                    item_kc_requirements[qid, kc2idx[kc]] = max(item_kc_requirements[qid, kc2idx[kc]], 0.3)

        for _, acts in q.get("kc_actions", {}).items():
            for act in acts:
                if act in action2idx:
                    item_action[qid, action2idx[act]] = 1.0

        rp = q.get("reasoning_pattern", None)
        if rp in reason2idx:
            item_reasoning[qid, reason2idx[rp]] = 1.0

        es = q.get("error_source", None)
        if es in error2idx:
            item_error[qid, error2idx[es]] = 1.0

        ds = q.get("difficulty_source", None)
        if ds in difficulty2idx:
            item_difficulty[qid, difficulty2idx[ds]] = 1.0

        steps_required = int(q.get("steps_required", 1))
        if steps_required <= 1:
            item_steps[qid, step2idx["1"]] = 1.0
        elif steps_required == 2:
            item_steps[qid, step2idx["2"]] = 1.0
        elif steps_required == 3:
            item_steps[qid, step2idx["3"]] = 1.0
        else:
            item_steps[qid, step2idx["4_plus"]] = 1.0

        for kc in q.get("official_subject_path", []):
            if kc in kc2idx:
                item_subject_path[qid, kc2idx[kc]] = 1.0

    item_semantics = np.concatenate([
        item_kc_requirements,
        item_action,
        item_reasoning,
        item_error,
        item_difficulty,
        item_steps,
        item_subject_path
    ], axis=1).astype(np.float32)

    return {
        "student_semantics": student_semantics,
        "item_semantics": item_semantics,
        "valid_student_cnt": valid_student_cnt,
        "valid_question_cnt": valid_question_cnt,
        "vocab_sizes": {
            "kc": K, "action": A, "reason": R, "error": E, "trait": T, "difficulty": D
        }
    }


def inspect_dataset_ids(train_df, valid_df, test_df, df_item):
    train_user_ids = set(map(int, train_df["user_id"].tolist()))
    valid_user_ids = set(map(int, valid_df["user_id"].tolist()))
    test_user_ids = set(map(int, test_df["user_id"].tolist()))

    train_item_ids = set(map(int, train_df["item_id"].tolist()))
    valid_item_ids = set(map(int, valid_df["item_id"].tolist()))
    test_item_ids = set(map(int, test_df["item_id"].tolist()))
    item_csv_ids = set(map(int, df_item["item_id"].tolist()))

    print("\n================ DATASET ID SUMMARY ================")
    summarize_ids("train user_id", list(train_user_ids))
    summarize_ids("valid user_id", list(valid_user_ids))
    summarize_ids("test user_id", list(test_user_ids))

    summarize_ids("train item_id", list(train_item_ids))
    summarize_ids("valid item_id", list(valid_item_ids))
    summarize_ids("test item_id", list(test_item_ids))
    summarize_ids("item.csv item_id", list(item_csv_ids))

    print(f"[INFO] item_id overlap train vs item.csv: {len(train_item_ids & item_csv_ids)}/{len(train_item_ids)}")
    print(f"[INFO] item_id overlap valid vs item.csv: {len(valid_item_ids & item_csv_ids)}/{len(valid_item_ids)}")
    print(f"[INFO] item_id overlap test  vs item.csv: {len(test_item_ids & item_csv_ids)}/{len(test_item_ids)}")

    return {
        "all_user_ids": train_user_ids | valid_user_ids | test_user_ids,
        "all_item_ids": train_item_ids | valid_item_ids | test_item_ids,
        "item_csv_ids": item_csv_ids,
    }


def check_semantic_alignment(data_root, dataset, student_sem_file, question_sem_file):
    dir_path = os.path.join(data_root, dataset)

    info_path = os.path.join(dir_path, "info.json")
    item_csv_path = os.path.join(dir_path, "item.csv")
    train_csv_path = os.path.join(dir_path, "train.csv")
    valid_csv_path = os.path.join(dir_path, "valid.csv")
    test_csv_path = os.path.join(dir_path, "test.csv")
    student_sem_path = os.path.join(dir_path, student_sem_file)
    question_sem_path = os.path.join(dir_path, question_sem_file)

    print("====================================================")
    print("Semantic Alignment Check")
    print("====================================================")
    print(f"[PATH] dataset dir          : {dir_path}")
    print(f"[PATH] student semantic file: {student_sem_path}")
    print(f"[PATH] question semantic file: {question_sem_path}")

    for p in [info_path, item_csv_path, train_csv_path, valid_csv_path, test_csv_path, student_sem_path, question_sem_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p}")

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    user_n = int(info["student_cnt"])
    item_n = int(info["problem_cnt"])
    knowledge_n = int(info["concept_cnt"])

    print(f"[INFO] student_cnt={user_n}, problem_cnt={item_n}, concept_cnt={knowledge_n}")

    df_item = pd.read_csv(item_csv_path)
    train_df = pd.read_csv(train_csv_path)
    valid_df = pd.read_csv(valid_csv_path)
    test_df = pd.read_csv(test_csv_path)

    id_stats = inspect_dataset_ids(train_df, valid_df, test_df, df_item)

    students = load_jsonl(student_sem_path)
    questions = load_jsonl(question_sem_path)

    raw_student_ids = [safe_int(x.get("student_id")) for x in students]
    raw_student_ids = [x for x in raw_student_ids if x is not None]

    raw_question_ids = [safe_int(x.get("question_id")) for x in questions]
    raw_question_ids = [x for x in raw_question_ids if x is not None]

    print("\n================ SEMANTIC FILE SUMMARY ================")
    summarize_ids("semantic student_id", raw_student_ids)
    summarize_ids("semantic question_id", raw_question_ids)

    student_dup = find_duplicates(raw_student_ids)
    question_dup = find_duplicates(raw_question_ids)
    print(f"[INFO] duplicate semantic student ids: {len(student_dup)}")
    if student_dup[:10]:
        print(f"       sample: {student_dup[:10]}")
    print(f"[INFO] duplicate semantic question ids: {len(question_dup)}")
    if question_dup[:10]:
        print(f"       sample: {question_dup[:10]}")

    # overlap checks
    stu_stats = overlap_stats(raw_student_ids, id_stats["all_user_ids"], name="student_id")
    q_stats_train = overlap_stats(raw_question_ids, id_stats["all_item_ids"], name="question_id vs train/valid/test item_id")
    q_stats_itemcsv = overlap_stats(raw_question_ids, id_stats["item_csv_ids"], name="question_id vs item.csv item_id")

    print_overlap_report(stu_stats, "semantic student_id vs train/valid/test user_id")
    print_overlap_report(q_stats_train, "semantic question_id vs train/valid/test item_id")
    print_overlap_report(q_stats_itemcsv, "semantic question_id vs item.csv item_id")

    # out-of-range check against info.json counts
    stu_out_range = [x for x in raw_student_ids if x < 0 or x >= user_n]
    q_out_range = [x for x in raw_question_ids if x < 0 or x >= item_n]

    print("\n================ RANGE CHECK ================")
    print(f"[INFO] semantic students out of [0, {user_n - 1}]: {len(stu_out_range)}")
    if stu_out_range[:10]:
        print(f"       sample: {stu_out_range[:10]}")
    print(f"[INFO] semantic questions out of [0, {item_n - 1}]: {len(q_out_range)}")
    if q_out_range[:10]:
        print(f"       sample: {q_out_range[:10]}")

    # missing coverage against train ids
    missing_train_students_exact = sorted(id_stats["all_user_ids"] - set(raw_student_ids))
    missing_train_items_exact = sorted(id_stats["all_item_ids"] - set(raw_question_ids))
    missing_train_items_shift1 = sorted(id_stats["all_item_ids"] - {x - 1 for x in raw_question_ids})

    print("\n================ COVERAGE AGAINST TRAIN IDs ================")
    print(f"[INFO] train/valid/test users missing in semantic file (exact): {len(missing_train_students_exact)}")
    if missing_train_students_exact[:10]:
        print(f"       sample: {missing_train_students_exact[:10]}")
    print(f"[INFO] train/valid/test items missing in semantic file (exact): {len(missing_train_items_exact)}")
    if missing_train_items_exact[:10]:
        print(f"       sample: {missing_train_items_exact[:10]}")
    print(f"[INFO] train/valid/test items missing if semantic question_id is 1-based (qid-1): {len(missing_train_items_shift1)}")
    if missing_train_items_shift1[:10]:
        print(f"       sample: {missing_train_items_shift1[:10]}")

    # build semantics with current logic
    sem = build_semantic_resources_like_current_logic(
        student_jsonl_path=student_sem_path,
        question_jsonl_path=question_sem_path,
        student_n=user_n,
        item_n=item_n
    )

    student_semantics = sem["student_semantics"]
    item_semantics = sem["item_semantics"]

    stu_zero = float((np.abs(student_semantics).sum(axis=1) == 0).mean())
    item_zero = float((np.abs(item_semantics).sum(axis=1) == 0).mean())
    stu_nonzero_rows = int((np.abs(student_semantics).sum(axis=1) > 0).sum())
    item_nonzero_rows = int((np.abs(item_semantics).sum(axis=1) > 0).sum())

    print("\n================ CURRENT BUILD_SEMANTIC_RESOURCES DIAG ================")
    print(f"[SEM] vocab sizes: {sem['vocab_sizes']}")
    print(f"[SEM] valid students used by current logic : {sem['valid_student_cnt']}/{len(students)}")
    print(f"[SEM] valid questions used by current logic: {sem['valid_question_cnt']}/{len(questions)}")
    print(f"[SEM] student_semantics shape: {student_semantics.shape}")
    print(f"[SEM] item_semantics shape   : {item_semantics.shape}")
    print(f"[SEM] student zero rows      : {stu_zero:.4%} ({student_semantics.shape[0] - stu_nonzero_rows}/{student_semantics.shape[0]})")
    print(f"[SEM] item zero rows         : {item_zero:.4%} ({item_semantics.shape[0] - item_nonzero_rows}/{item_semantics.shape[0]})")

    # Heuristic warning summary
    print("\n================ HEURISTIC WARNINGS ================")
    warnings = []

    if stu_stats["exact_ratio_vs_raw"] < 0.95:
        warnings.append("student_id 与训练 user_id 的 exact overlap 偏低，可能存在学生 ID 重编码问题。")
    if max(q_stats_train["exact_ratio_vs_raw"], q_stats_itemcsv["exact_ratio_vs_raw"]) < 0.95:
        warnings.append("question_id 与 item_id 的 exact overlap 偏低，可能不是同一 ID 体系。")
    if q_stats_train["minus1_overlap"] > q_stats_train["exact_overlap"] or q_stats_itemcsv["minus1_overlap"] > q_stats_itemcsv["exact_overlap"]:
        warnings.append("question_id 的 qid-1 overlap 更高，强烈怀疑语义题目 ID 是 1-based，而训练/item.csv 是 0-based。")
    if len(stu_out_range) > 0:
        warnings.append("存在 student_id 越界，当前 build_semantic_resources 会直接跳过这些学生。")
    if len(q_out_range) > 0:
        warnings.append("存在 question_id 越界，当前 build_semantic_resources 会直接跳过这些题目。")
    if stu_zero > 0.01:
        warnings.append(f"student_semantics 零行比例偏高（{stu_zero:.2%}），说明不少学生没有正确写入语义。")
    if item_zero > 0.01:
        warnings.append(f"item_semantics 零行比例偏高（{item_zero:.2%}），说明不少题目没有正确写入语义。")
    if len(student_dup) > 0:
        warnings.append("semantic student_id 存在重复，后写入样本会覆盖前写入样本。")
    if len(question_dup) > 0:
        warnings.append("semantic question_id 存在重复，后写入样本会覆盖前写入样本。")

    if warnings:
        for i, w in enumerate(warnings, start=1):
            print(f"[WARN {i}] {w}")
    else:
        print("[OK] 暂未发现明显 ID 对齐问题。")

    print("\nDone.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="NIPs2020", type=str)
    parser.add_argument("--data-root", default="../data", type=str)
    parser.add_argument("--student-sem-file", default="student_semantics.jsonl", type=str)
    parser.add_argument("--question-sem-file", default="question_semantics.jsonl", type=str)
    args = parser.parse_args()

    check_semantic_alignment(
        data_root=args.data_root,
        dataset=args.dataset,
        student_sem_file=args.student_sem_file,
        question_sem_file=args.question_sem_file,
    )


if __name__ == "__main__":
    main()
