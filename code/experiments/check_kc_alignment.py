# check_kc_alignment.py
import argparse
import ast
import json
import os
from pathlib import Path
from collections import defaultdict

import pandas as pd


def safe_int(x):
    try:
        return int(str(x).strip())
    except Exception:
        return None


def read_jsonl(path):
    objs = []
    path = Path(path)
    if not path.exists():
        print(f"[WARN] JSONL file not found: {path}")
        return objs

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                objs.append(json.loads(line))
            except Exception as e:
                print(f"[ERROR] Failed to parse {path}, line {line_no}: {e}")
    return objs


def read_json(path):
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_knowledge_code_cell(x):
    if isinstance(x, list):
        return [int(v) for v in x]

    s = str(x).strip()
    try:
        val = ast.literal_eval(s)
        if isinstance(val, list):
            return [int(v) for v in val]
        return [int(val)]
    except Exception:
        # fallback: "1,2,3"
        s = s.replace("[", "").replace("]", "")
        return [int(v.strip()) for v in s.split(",") if v.strip()]


def load_item_csv(item_path):
    df = pd.read_csv(item_path)
    item2codes = {}

    for _, row in df.iterrows():
        item_id = int(row["item_id"])
        codes = parse_knowledge_code_cell(row["knowledge_code"])
        item2codes[item_id] = sorted(set(codes))

    return item2codes


def get_concept_count(info):
    for key in ["concept_cnt", "knowledge_cnt", "knowledge_n", "concept_n"]:
        if key in info:
            return int(info[key])
    return None


def add_value_to_set(s, value):
    if value is None:
        return
    value = str(value).strip()
    if value:
        s.add(value)


def add_list_to_set(s, values):
    if values is None:
        return
    if isinstance(values, list):
        for v in values:
            add_value_to_set(s, v)
    else:
        add_value_to_set(s, values)


def add_dict_keys_to_set(s, d):
    if isinstance(d, dict):
        for k in d.keys():
            add_value_to_set(s, k)


def extract_student_kcs(obj):
    kcs = set()
    add_list_to_set(kcs, obj.get("primary_kcs", []))
    add_list_to_set(kcs, obj.get("weak_kcs", []))
    add_dict_keys_to_set(kcs, obj.get("kc_mastery", {}))
    return kcs


def extract_question_kcs(obj, include_official_path=True):
    """
    返回题目语义里出现的知识点名称集合。

    include_official_path=True 时，会把 official_subject_path 也算进去。
    你的样例中 official_subject_path 经常比 primary/secondary 更全，
    比如 question_id=1 包含 字符串/语法/数据类型/表达式/数组。
    """
    kcs = set()

    add_value_to_set(kcs, obj.get("primary_kc", None))
    add_list_to_set(kcs, obj.get("secondary_kcs", []))
    add_dict_keys_to_set(kcs, obj.get("kc_weights", {}))
    add_dict_keys_to_set(kcs, obj.get("kc_mastery_level", {}))
    add_dict_keys_to_set(kcs, obj.get("kc_actions", {}))

    if include_official_path:
        add_list_to_set(kcs, obj.get("official_subject_path", []))

    return kcs


def check_q_matrix(item2codes, concept_cnt):
    all_codes = sorted({c for codes in item2codes.values() for c in codes})
    result = []

    result.append("===== Q Matrix Check =====")
    result.append(f"item count in item.csv: {len(item2codes)}")
    result.append(f"concept_cnt from info.json: {concept_cnt}")
    result.append(f"Q code count observed: {len(all_codes)}")

    if all_codes:
        result.append(f"Q min code: {min(all_codes)}")
        result.append(f"Q max code: {max(all_codes)}")
        result.append(f"First 50 Q codes: {all_codes[:50]}")

    if concept_cnt is not None:
        expected = set(range(concept_cnt))
        actual = set(all_codes)
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)

        if not extra:
            result.append("[OK] No Q code exceeds concept_cnt range.")
        else:
            result.append(f"[ERROR] Q codes outside [0, {concept_cnt - 1}]: {extra[:100]}")

        if not missing:
            result.append("[OK] All concept ids appear at least once in item.csv.")
        else:
            result.append(
                "[WARN] Some concept ids do not appear in item.csv. "
                "This can be normal if sample is incomplete, but check full data."
            )
            result.append(f"Missing concept ids: {missing[:100]}")

        if all_codes == list(range(concept_cnt)):
            result.append("[OK] Q codes are exactly 0-based continuous ids.")
        else:
            result.append("[WARN] Q codes are not exactly 0-based continuous in observed item.csv.")

    return result


def build_semantic_vocab(student_objs, question_objs):
    student_kcs = set()
    question_kcs = set()

    for obj in student_objs:
        student_kcs.update(extract_student_kcs(obj))

    for obj in question_objs:
        question_kcs.update(extract_question_kcs(obj, include_official_path=True))

    all_kcs = sorted(student_kcs | question_kcs)

    return student_kcs, question_kcs, all_kcs


def check_semantic_vocab(student_kcs, question_kcs, all_kcs, concept_cnt):
    result = []
    result.append("")
    result.append("===== Semantic KC Vocabulary Check =====")
    result.append(f"student semantic KC count: {len(student_kcs)}")
    result.append(f"question semantic KC count: {len(question_kcs)}")
    result.append(f"union semantic KC count: {len(all_kcs)}")
    result.append(f"concept_cnt from info.json: {concept_cnt}")
    result.append(f"First 50 semantic KCs sorted by Python: {all_kcs[:50]}")

    if concept_cnt is not None and len(all_kcs) != concept_cnt:
        result.append(
            "[WARN] semantic KC vocab size != concept_cnt. "
            "If full files still show this, stat_prior/pair_gap may not share Q-matrix dimension."
        )
    elif concept_cnt is not None:
        result.append("[OK] semantic KC vocab size equals concept_cnt, but order still needs checking.")

    int_like = True
    for k in all_kcs:
        if safe_int(k) is None:
            int_like = False
            break

    if int_like:
        as_int = [int(str(k)) for k in all_kcs]
        result.append("[INFO] semantic KCs are integer-like strings.")
        result.append(f"First 50 semantic KCs as int: {as_int[:50]}")

        if concept_cnt is not None and as_int != list(range(concept_cnt)):
            result.append(
                "[ERROR] semantic KCs are integer-like but their sorted order is not 0..concept_cnt-1. "
                "This may be caused by string sorting, e.g. ['1','10','2']."
            )
    else:
        result.append(
            "[INFO] semantic KCs are names, not numeric ids. "
            "A kc_map.json is required for strict alignment with item.csv."
        )

    return result


def load_kc_map(kc_map_path):
    if kc_map_path is None:
        return None
    path = Path(kc_map_path)
    if not path.exists():
        print(f"[WARN] kc_map file not found: {path}")
        return None
    data = read_json(path)
    return {str(k): str(v) for k, v in data.items()}


def check_kc_map(kc_map, concept_cnt, semantic_vocab):
    result = []
    result.append("")
    result.append("===== KC Map Check =====")

    if kc_map is None:
        result.append("[WARN] No kc_map.json provided. Strict dimension-order check is impossible.")
        return result

    missing_ids = []
    for i in range(concept_cnt):
        if str(i) not in kc_map:
            missing_ids.append(i)

    extra_ids = []
    for k in kc_map.keys():
        ki = safe_int(k)
        if ki is None or ki < 0 or ki >= concept_cnt:
            extra_ids.append(k)

    if missing_ids:
        result.append(f"[ERROR] kc_map is missing ids: {missing_ids[:100]}")
    else:
        result.append("[OK] kc_map covers all ids 0..concept_cnt-1.")

    if extra_ids:
        result.append(f"[WARN] kc_map contains ids outside concept range: {extra_ids[:100]}")

    canonical_order = [kc_map[str(i)] for i in range(concept_cnt) if str(i) in kc_map]
    sorted_sem_vocab = sorted(semantic_vocab)

    result.append(f"First 50 canonical Q-name order: {canonical_order[:50]}")
    result.append(f"First 50 sorted semantic order: {sorted_sem_vocab[:50]}")

    if len(canonical_order) == len(sorted_sem_vocab):
        if canonical_order == sorted_sem_vocab:
            result.append("[OK] sorted semantic KC order equals canonical Q order.")
        else:
            result.append(
                "[ERROR] sorted semantic KC order differs from canonical Q order. "
                "If build_semantic_resources uses sorted(kc_vocab), it will misalign dimensions."
            )

            for i, (a, b) in enumerate(zip(canonical_order, sorted_sem_vocab)):
                if a != b:
                    result.append(f"First mismatch at dim {i}: Q-order={a}, sorted-sem-order={b}")
                    break
    else:
        result.append(
            "[WARN] canonical Q order and semantic vocab length differ. "
            "Check missing or extra semantic KCs."
        )

    sem_set = set(semantic_vocab)
    missing_names = [name for name in canonical_order if name not in sem_set]
    if missing_names:
        result.append(f"[WARN] Names in kc_map but not found in semantic files: {missing_names[:100]}")
    else:
        result.append("[OK] All kc_map names appear in semantic vocab.")

    return result


def make_question_by_id(question_objs):
    out = {}
    duplicates = []
    for obj in question_objs:
        qid = safe_int(obj.get("question_id"))
        if qid is None:
            continue
        if qid in out:
            duplicates.append(qid)
        out[qid] = obj
    return out, duplicates


def write_per_question_debug(out_dir, item2codes, question_by_id, kc_map=None):
    rows = []

    for item_id, q_codes in sorted(item2codes.items()):
        q_obj = question_by_id.get(item_id)
        if q_obj is None:
            rows.append({
                "item_id": item_id,
                "q_codes": json.dumps(q_codes, ensure_ascii=False),
                "q_names_by_kc_map": "",
                "semantic_kcs": "",
                "missing_q_names_from_semantic": "",
                "extra_semantic_names": "",
                "status": "NO_QUESTION_SEMANTICS"
            })
            continue

        sem_kcs = sorted(extract_question_kcs(q_obj, include_official_path=True))

        if kc_map is None:
            rows.append({
                "item_id": item_id,
                "q_codes": json.dumps(q_codes, ensure_ascii=False),
                "q_names_by_kc_map": "",
                "semantic_kcs": json.dumps(sem_kcs, ensure_ascii=False),
                "missing_q_names_from_semantic": "",
                "extra_semantic_names": "",
                "status": "NO_KC_MAP_CANNOT_EXACT_CHECK"
            })
        else:
            q_names = []
            missing_map_ids = []
            for c in q_codes:
                name = kc_map.get(str(c))
                if name is None:
                    missing_map_ids.append(c)
                    q_names.append(f"__MISSING_MAP_ID_{c}__")
                else:
                    q_names.append(name)

            q_name_set = set(q_names)
            sem_set = set(sem_kcs)

            missing_from_sem = sorted(q_name_set - sem_set)
            extra_sem = sorted(sem_set - q_name_set)

            if missing_map_ids:
                status = "MISSING_ID_IN_KC_MAP"
            elif missing_from_sem:
                status = "MISMATCH_Q_NAME_NOT_IN_SEMANTIC"
            else:
                status = "OK_Q_NAMES_COVERED_BY_SEMANTIC"

            rows.append({
                "item_id": item_id,
                "q_codes": json.dumps(q_codes, ensure_ascii=False),
                "q_names_by_kc_map": json.dumps(q_names, ensure_ascii=False),
                "semantic_kcs": json.dumps(sem_kcs, ensure_ascii=False),
                "missing_q_names_from_semantic": json.dumps(missing_from_sem, ensure_ascii=False),
                "extra_semantic_names": json.dumps(extra_sem, ensure_ascii=False),
                "status": status
            })

    df = pd.DataFrame(rows)
    out_path = Path(out_dir) / "per_question_debug.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def infer_candidate_mapping(out_dir, item2codes, question_by_id, concept_cnt, top_k=5):
    """
    无 kc_map 时，根据“某个 Q 数字 code 出现在哪些题目”和
    “某个语义 KC 名称出现在哪些题目”的重叠程度推断候选映射。

    这不是严格证明，只是帮助你人工建立 kc_map.json。
    """
    code_to_items = defaultdict(set)
    name_to_items = defaultdict(set)

    for item_id, q_codes in item2codes.items():
        q_obj = question_by_id.get(item_id)
        if q_obj is None:
            continue

        sem_names = extract_question_kcs(q_obj, include_official_path=True)

        for c in q_codes:
            code_to_items[c].add(item_id)

        for name in sem_names:
            name_to_items[name].add(item_id)

    rows = []
    suggested_map = {}

    all_codes = list(range(concept_cnt)) if concept_cnt is not None else sorted(code_to_items.keys())

    for code in all_codes:
        q_items = code_to_items.get(code, set())

        candidates = []
        for name, s_items in name_to_items.items():
            inter = len(q_items & s_items)
            union = len(q_items | s_items)

            if union == 0:
                jaccard = 0.0
            else:
                jaccard = inter / union

            coverage_of_code = inter / len(q_items) if q_items else 0.0
            coverage_of_name = inter / len(s_items) if s_items else 0.0

            if inter > 0:
                candidates.append({
                    "name": name,
                    "jaccard": jaccard,
                    "coverage_of_code": coverage_of_code,
                    "coverage_of_name": coverage_of_name,
                    "intersection": inter,
                    "code_item_count": len(q_items),
                    "name_item_count": len(s_items),
                })

        candidates.sort(
            key=lambda x: (
                x["jaccard"],
                x["coverage_of_code"],
                x["intersection"]
            ),
            reverse=True
        )

        top = candidates[:top_k]

        if top:
            suggested_map[str(code)] = top[0]["name"]

        second_j = top[1]["jaccard"] if len(top) > 1 else 0.0
        top_j = top[0]["jaccard"] if top else 0.0
        top_name = top[0]["name"] if top else ""

        if not q_items:
            risk = "NO_ITEM_WITH_THIS_CODE"
        elif not top:
            risk = "NO_OVERLAP_CANDIDATE"
        elif top_j < 0.5:
            risk = "LOW_CONFIDENCE"
        elif top_j - second_j < 0.1:
            risk = "AMBIGUOUS_TOP1_TOP2_CLOSE"
        else:
            risk = "CANDIDATE_OK_NEED_MANUAL_VERIFY"

        top_candidates_str = []
        for c in top:
            top_candidates_str.append(
                f"{c['name']}|j={c['jaccard']:.4f}|"
                f"cov_code={c['coverage_of_code']:.4f}|"
                f"cov_name={c['coverage_of_name']:.4f}|"
                f"inter={c['intersection']}"
            )

        rows.append({
            "q_code": code,
            "q_code_item_count": len(q_items),
            "top1_name": top_name,
            "top1_jaccard": top_j,
            "top2_jaccard": second_j,
            "risk": risk,
            "top_candidates": " ; ".join(top_candidates_str)
        })

    df = pd.DataFrame(rows)
    out_csv = Path(out_dir) / "candidate_mapping_topk.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    out_json = Path(out_dir) / "candidate_kc_map_suggested.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(suggested_map, f, ensure_ascii=False, indent=2)

    return out_csv, out_json


def resolve_path(data_dir, maybe_path):
    if maybe_path is None:
        return None
    p = Path(maybe_path)
    if p.is_absolute():
        return p
    return Path(data_dir) / p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data/SHNU", help="例如 ../data/XES3G5M")
    parser.add_argument("--item-file", default="item.csv")
    parser.add_argument("--info-file", default="info.json")
    parser.add_argument("--student-sem-file", default="student_semantics.jsonl")
    parser.add_argument("--question-sem-file", default="question_semantics.jsonl")
    parser.add_argument("--kc-map", default=None, help="可选，例如 kc_map.json")
    parser.add_argument("--out-dir", default="kc_alignment_report")
    parser.add_argument("--top-k", default=5, type=int)

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    item_path = resolve_path(data_dir, args.item_file)
    info_path = resolve_path(data_dir, args.info_file)
    student_sem_path = resolve_path(data_dir, args.student_sem_file)
    question_sem_path = resolve_path(data_dir, args.question_sem_file)
    kc_map_path = resolve_path(data_dir, args.kc_map) if args.kc_map else None

    item2codes = load_item_csv(item_path)
    info = read_json(info_path)
    concept_cnt = get_concept_count(info)

    if concept_cnt is None:
        all_codes = sorted({c for codes in item2codes.values() for c in codes})
        concept_cnt = max(all_codes) + 1
        print(f"[WARN] concept_cnt not found in info.json, inferred as {concept_cnt}")

    student_objs = read_jsonl(student_sem_path)
    question_objs = read_jsonl(question_sem_path)
    question_by_id, duplicate_qids = make_question_by_id(question_objs)

    student_kcs, question_kcs, semantic_vocab = build_semantic_vocab(student_objs, question_objs)

    kc_map = load_kc_map(kc_map_path)

    report = []
    report.extend(check_q_matrix(item2codes, concept_cnt))
    report.extend(check_semantic_vocab(student_kcs, question_kcs, semantic_vocab, concept_cnt))
    report.extend(check_kc_map(kc_map, concept_cnt, semantic_vocab))

    report.append("")
    report.append("===== Question Semantics Coverage =====")
    report.append(f"question_semantics count: {len(question_objs)}")
    report.append(f"item.csv item count: {len(item2codes)}")
    report.append(f"question ids matching item ids: {len(set(question_by_id.keys()) & set(item2codes.keys()))}")

    if duplicate_qids:
        report.append(f"[WARN] Duplicate question_id found: {sorted(set(duplicate_qids))[:100]}")

    no_q_sem = sorted(set(item2codes.keys()) - set(question_by_id.keys()))
    if no_q_sem:
        report.append(f"[WARN] Items without question_semantics: {no_q_sem[:100]}")
    else:
        report.append("[OK] Every item has question_semantics.")

    debug_csv = write_per_question_debug(out_dir, item2codes, question_by_id, kc_map=kc_map)
    report.append("")
    report.append(f"per-question debug file: {debug_csv}")

    if kc_map is None:
        cand_csv, cand_json = infer_candidate_mapping(
            out_dir=out_dir,
            item2codes=item2codes,
            question_by_id=question_by_id,
            concept_cnt=concept_cnt,
            top_k=args.top_k
        )
        report.append("")
        report.append("===== Candidate Mapping Inference =====")
        report.append(
            "[WARN] Because kc_map.json is missing, the following files are only candidates, "
            "not strict proof."
        )
        report.append(f"candidate mapping top-k csv: {cand_csv}")
        report.append(f"suggested kc_map json: {cand_json}")
        report.append("Manual verification is required before using suggested kc_map.")

    report_path = out_dir / "kc_alignment_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print("\n".join(report))
    print("")
    print(f"[DONE] Report saved to: {report_path}")


if __name__ == "__main__":
    main()
