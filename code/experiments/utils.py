import json
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import os


class Logger():
    def __init__(self):
        self.log_file = None

    def log(self, s: str):
        if self.log_file is not None:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(s)

    def set_filename(self, filepath: str):
        self.log_file = filepath

    def set_logdir(self, log_dir: str):
        self.log_dir = log_dir

    def close(self):
        pass


def transform(user, item, item2knowledge, score, batch_size, knowledge_n, shuffle=False):
    user = np.asarray(user, dtype=np.int64)
    item = np.asarray(item, dtype=np.int64)
    score = np.asarray(score, dtype=np.float32)

    knowledge_emb = torch.zeros((len(item), knowledge_n), dtype=torch.float32)

    for idx in range(len(item)):
        iid = int(item[idx])
        klist = item2knowledge.get(iid, [])
        indices = np.asarray(klist, dtype=np.int64)

        if indices.size > 0:
            indices = indices[(indices >= 0) & (indices < knowledge_n)]
            if indices.size > 0:
                knowledge_emb[idx, indices] = 1.0

    data_set = TensorDataset(
        torch.tensor(user, dtype=torch.int64),
        torch.tensor(item, dtype=torch.int64),
        knowledge_emb,
        torch.tensor(score, dtype=torch.float32)
    )

    return DataLoader(data_set, batch_size=batch_size, shuffle=shuffle)


def load_from_json(filepath: str):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}


def sort_and_fill_dict(input_dict, count, fill_value=None):
    if count <= 0:
        return {}

    if len(input_dict) == 0:
        if fill_value is None:
            return {i: [] for i in range(count)}
        return {
            i: fill_value.copy() if isinstance(fill_value, list) else fill_value
            for i in range(count)
        }

    if fill_value is None:
        first_val = next(iter(input_dict.values()))
        if isinstance(first_val, list):
            fill_value = [0] * len(first_val)
        else:
            fill_value = 0

    output_dict = {}
    for key in range(count):
        if key in input_dict:
            output_dict[key] = input_dict[key]
        else:
            output_dict[key] = fill_value.copy() if isinstance(fill_value, list) else fill_value

    return output_dict


def load_jsonl(filepath: str):
    data = []

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))

    return data


def _get_first(obj, names, default=None):
    for name in names:
        if name in obj:
            return obj[name]
    return default



# =========================================================
# KC alignment helpers
# =========================================================
def load_kc_map(kc_map_path: str, concept_cnt: int):
    """
    Load kc_map.json and return (id_to_name, canonical_kc_list).

    kc_map.json format:
        {"0": "函数", "1": "分支", ...}

    canonical_kc_list[i] is the KC name for Q-matrix concept id i.
    """
    if kc_map_path is None or str(kc_map_path).strip() == "":
        raise ValueError("kc_map_path is empty.")

    with open(kc_map_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    id_to_name = {str(k): str(v) for k, v in raw.items()}
    expected_ids = [str(i) for i in range(int(concept_cnt))]

    missing_ids = [i for i in expected_ids if i not in id_to_name]
    if missing_ids:
        raise ValueError(
            "kc_map.json does not cover all concept ids. "
            f"missing ids={missing_ids[:50]}"
        )

    extra_ids = []
    for k in id_to_name:
        try:
            ki = int(k)
        except Exception:
            extra_ids.append(k)
            continue
        if ki < 0 or ki >= int(concept_cnt):
            extra_ids.append(k)

    if extra_ids:
        raise ValueError(
            "kc_map.json contains ids outside valid range. "
            f"extra ids={extra_ids[:50]}, valid range=[0, {int(concept_cnt)-1}]"
        )

    canonical_kc_list = [id_to_name[str(i)] for i in range(int(concept_cnt))]
    dup_names = sorted({x for x in canonical_kc_list if canonical_kc_list.count(x) > 1})
    if dup_names:
        raise ValueError(
            "kc_map.json must be one-to-one, but duplicated KC names were found: "
            f"{dup_names[:50]}"
        )

    return id_to_name, canonical_kc_list


def validate_q_matrix_item2knowledge(item2knowledge, knowledge_n: int):
    """
    Validate item.csv knowledge_code ids are inside [0, knowledge_n).
    """
    all_codes = []
    for _, codes in item2knowledge.items():
        for c in codes:
            all_codes.append(int(c))

    if len(all_codes) == 0:
        raise ValueError("Q-matrix is empty: no knowledge_code was found.")

    invalid = sorted(set(c for c in all_codes if c < 0 or c >= int(knowledge_n)))
    if invalid:
        raise ValueError(
            "item.csv contains knowledge_code outside valid range. "
            f"invalid={invalid[:50]}, valid range=[0, {int(knowledge_n)-1}]"
        )

    observed = sorted(set(all_codes))
    return {
        "observed_count": len(observed),
        "observed_min": min(observed),
        "observed_max": max(observed),
        "observed_ids": observed,
    }


def _collect_semantic_kc_vocab(students, questions):
    kc_vocab = set()

    for s in students:
        kc_vocab.update(s.get("primary_kcs", []))
        kc_vocab.update(s.get("weak_kcs", []))
        kc_vocab.update(s.get("kc_mastery", {}).keys())

    for q in questions:
        if q.get("primary_kc") is not None:
            kc_vocab.add(q["primary_kc"])
        kc_vocab.update(q.get("secondary_kcs", []))
        kc_vocab.update(q.get("kc_weights", {}).keys())
        kc_vocab.update(q.get("kc_mastery_level", {}).keys())
        kc_vocab.update(q.get("official_subject_path", []))
        for kc in q.get("kc_actions", {}).keys():
            kc_vocab.add(kc)

    return set(str(x) for x in kc_vocab)


def validate_canonical_kc_list_against_semantics(canonical_kc_list, students, questions, strict=False):
    """
    Check canonical KC names against semantic JSONL KC vocab.
    strict=False only prints warnings.
    strict=True raises ValueError when mismatches exist.
    """
    semantic_kc_vocab = _collect_semantic_kc_vocab(students, questions)
    canonical_set = set(str(x) for x in canonical_kc_list)

    missing_in_semantic = sorted(canonical_set - semantic_kc_vocab)
    extra_in_semantic = sorted(semantic_kc_vocab - canonical_set)

    if missing_in_semantic:
        print(
            "[WARN][KC] Some canonical KCs from kc_map.json were not found "
            f"in semantic files: {missing_in_semantic[:50]}"
        )

    if extra_in_semantic:
        print(
            "[WARN][KC] Some semantic KCs are not in kc_map.json and will be ignored "
            f"by KC-aligned vectors: {extra_in_semantic[:50]}"
        )

    if strict and (missing_in_semantic or extra_in_semantic):
        raise ValueError(
            "canonical_kc_list and semantic KC vocab are not identical. "
            f"missing_in_semantic={missing_in_semantic[:50]}, "
            f"extra_in_semantic={extra_in_semantic[:50]}"
        )

    return {
        "canonical_count": len(canonical_set),
        "semantic_count": len(semantic_kc_vocab),
        "missing_in_semantic": missing_in_semantic,
        "extra_in_semantic": extra_in_semantic,
    }


# =========================================================
# General semantic resources for normal experiments
# =========================================================
def build_semantic_resources(student_jsonl_path: str, question_jsonl_path: str, student_n: int, item_n: int, canonical_kc_list=None, strict_kc_coverage=False):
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

    # KC-related features must follow Q-matrix concept-id order when
    # canonical_kc_list is provided by kc_map.json.
    if canonical_kc_list is not None:
        kc_list = [str(x) for x in canonical_kc_list]
        validate_canonical_kc_list_against_semantics(
            canonical_kc_list=kc_list,
            students=students,
            questions=questions,
            strict=bool(strict_kc_coverage)
        )
        kc_order_source = "kc_map"
    else:
        # Backward-compatible fallback. Not recommended for SEM models unless
        # sorted(kc_vocab) is exactly the same as Q-matrix concept-id order.
        kc_list = sorted(kc_vocab)
        kc_order_source = "sorted_semantic_vocab"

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

    for s in students:
        sid = int(s["student_id"])
        if sid < 0 or sid >= student_n:
            continue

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

    for q in questions:
        qid = int(q["question_id"])
        if qid < 0 or qid >= item_n:
            continue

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
                    item_kc_requirements[qid, kc2idx[kc]] = max(
                        item_kc_requirements[qid, kc2idx[kc]],
                        0.3
                    )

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

    print(
        f"[SEM] kc_vocab={K}, action_vocab={A}, reason_vocab={R}, "
        f"error_vocab={E}, trait_vocab={T}, diff_vocab={D}, "
        f"kc_order_source={kc_order_source}"
    )
    print(f"[SEM] first_kcs={kc_list[:min(20, len(kc_list))]}")
    print(
        f"[SEM] student_semantics={student_semantics.shape}, "
        f"item_semantics={item_semantics.shape}"
    )

    return {
        "kc_list": kc_list,
        "kc2idx": kc2idx,
        "kc_order_source": kc_order_source,
        "student_semantics": student_semantics,
        "item_semantics": item_semantics,
        "student_kc_mastery": student_kc_mastery.astype(np.float32),
        "item_kc_requirements": item_kc_requirements.astype(np.float32),
        "student_reasoning": student_reasoning.astype(np.float32),
        "item_reasoning": item_reasoning.astype(np.float32),
        "student_error": student_error.astype(np.float32),
        "item_error": item_error.astype(np.float32),
        "student_traits": student_traits.astype(np.float32),
        "student_steps": student_steps.astype(np.float32),
        "item_steps": item_steps.astype(np.float32),
    }


# =========================================================
# Student cold-start semantic resources
# warm-only student semantics + optional cold support semantics
# =========================================================
def _build_student_vocabs_from_objects(student_objs, question_objs):
    kc_vocab = set()
    reason_vocab = set()
    error_vocab = set()
    trait_vocab = set()
    step_keys = ["1", "2", "3", "4_plus"]

    for s in student_objs:
        kc_vocab.update(s.get("primary_kcs", []))
        kc_vocab.update(s.get("weak_kcs", []))
        kc_vocab.update(s.get("kc_mastery", {}).keys())
        reason_vocab.update(s.get("reasoning_pattern_strength", {}).keys())
        error_vocab.update(s.get("error_tendency", {}).keys())
        trait_vocab.update(s.get("learning_traits", {}).keys())

    for q in question_objs:
        if q.get("primary_kc") is not None:
            kc_vocab.add(q["primary_kc"])
        kc_vocab.update(q.get("secondary_kcs", []))
        kc_vocab.update(q.get("kc_weights", {}).keys())
        kc_vocab.update(q.get("kc_mastery_level", {}).keys())
        kc_vocab.update(q.get("official_subject_path", []))

        if q.get("reasoning_pattern") is not None:
            reason_vocab.add(q["reasoning_pattern"])

        if q.get("error_source") is not None:
            error_vocab.add(q["error_source"])

    return {
        "kc_list": sorted(kc_vocab),
        "reason_list": sorted(reason_vocab),
        "error_list": sorted(error_vocab),
        "trait_list": sorted(trait_vocab),
        "step_keys": step_keys,
    }


def _build_question_vocabs(question_objs, kc_list, reason_list, error_list):
    action_vocab = set()
    difficulty_vocab = set()

    for q in question_objs:
        for _, acts in q.get("kc_actions", {}).items():
            action_vocab.update(acts)

        if q.get("difficulty_source") is not None:
            difficulty_vocab.add(q["difficulty_source"])

    return {
        "kc_list": kc_list,
        "reason_list": reason_list,
        "error_list": error_list,
        "action_list": sorted(action_vocab),
        "difficulty_list": sorted(difficulty_vocab),
        "step_keys": ["1", "2", "3", "4_plus"],
    }


def _dict_to_vector(d, keys, default=0.0):
    if d is None:
        d = {}

    arr = np.zeros((len(keys),), dtype=np.float32)

    for i, k in enumerate(keys):
        try:
            arr[i] = float(d.get(k, default))
        except Exception:
            arr[i] = float(default)

    return arr


def _read_student_semantic_jsonl_structured(path, vocabs):
    objs = load_jsonl(path)

    kc_list = vocabs["kc_list"]
    reason_list = vocabs["reason_list"]
    error_list = vocabs["error_list"]
    trait_list = vocabs["trait_list"]
    step_keys = vocabs["step_keys"]

    kc2idx = {k: i for i, k in enumerate(kc_list)}

    data = {}

    for obj in objs:
        uid = _get_first(obj, ["student_id", "user_id", "stu_id", "id"])
        if uid is None:
            raise KeyError(f"Cannot find student id field in: {obj.keys()}")

        uid = int(uid)

        student_kc_mastery = _dict_to_vector(obj.get("kc_mastery", {}), kc_list)
        student_primary_hot = np.zeros((len(kc_list),), dtype=np.float32)
        student_weak_hot = np.zeros((len(kc_list),), dtype=np.float32)

        for kc in obj.get("primary_kcs", []):
            if kc in kc2idx:
                student_primary_hot[kc2idx[kc]] = 1.0

        for kc in obj.get("weak_kcs", []):
            if kc in kc2idx:
                student_weak_hot[kc2idx[kc]] = 1.0

        student_reasoning = _dict_to_vector(
            obj.get("reasoning_pattern_strength", {}),
            reason_list
        )
        student_error = _dict_to_vector(
            obj.get("error_tendency", {}),
            error_list
        )
        student_traits = _dict_to_vector(
            obj.get("learning_traits", {}),
            trait_list
        )
        student_steps = _dict_to_vector(
            obj.get("steps_tolerance", {}),
            step_keys
        )

        student_semantics = np.concatenate([
            student_kc_mastery,
            student_primary_hot,
            student_weak_hot,
            student_reasoning,
            student_error,
            student_traits,
            student_steps
        ], axis=0).astype(np.float32)

        data[uid] = {
            "student_semantics": student_semantics,
            "student_kc_mastery": student_kc_mastery.astype(np.float32),
            "student_reasoning": student_reasoning.astype(np.float32),
            "student_error": student_error.astype(np.float32),
            "student_traits": student_traits.astype(np.float32),
            "student_steps": student_steps.astype(np.float32),
        }

    return data


def _read_item_semantic_jsonl_structured(path, vocabs):
    objs = load_jsonl(path)

    kc_list = vocabs["kc_list"]
    reason_list = vocabs["reason_list"]
    error_list = vocabs["error_list"]
    action_list = vocabs["action_list"]
    difficulty_list = vocabs["difficulty_list"]
    step_keys = vocabs["step_keys"]

    kc2idx = {k: i for i, k in enumerate(kc_list)}
    reason2idx = {k: i for i, k in enumerate(reason_list)}
    error2idx = {k: i for i, k in enumerate(error_list)}
    action2idx = {k: i for i, k in enumerate(action_list)}
    difficulty2idx = {k: i for i, k in enumerate(difficulty_list)}
    step2idx = {k: i for i, k in enumerate(step_keys)}

    mastery_level_map = {
        "basic_recall": 0.30,
        "basic_procedure": 0.45,
        "fluent_procedure": 0.75,
        "conceptual_understanding": 0.70,
        "strategic_flexibility": 0.85
    }

    data = {}

    for q in objs:
        qid = _get_first(q, ["question_id", "item_id", "exercise_id", "problem_id", "id"])
        if qid is None:
            raise KeyError(f"Cannot find question id field in: {q.keys()}")

        qid = int(qid)

        item_kc_requirements = np.zeros((len(kc_list),), dtype=np.float32)
        item_action = np.zeros((len(action_list),), dtype=np.float32)
        item_reasoning = np.zeros((len(reason_list),), dtype=np.float32)
        item_error = np.zeros((len(error_list),), dtype=np.float32)
        item_difficulty = np.zeros((len(difficulty_list),), dtype=np.float32)
        item_steps = np.zeros((len(step_keys),), dtype=np.float32)
        item_subject_path = np.zeros((len(kc_list),), dtype=np.float32)

        kc_weights = q.get("kc_weights", {})
        kc_mastery_level = q.get("kc_mastery_level", {})

        if len(kc_weights) > 0:
            for kc, w in kc_weights.items():
                if kc not in kc2idx:
                    continue

                lvl = kc_mastery_level.get(kc, "basic_procedure")
                req = float(w) * float(mastery_level_map.get(lvl, 0.50))
                item_kc_requirements[kc2idx[kc]] = req
        else:
            primary_kc = q.get("primary_kc", None)
            secondary_kcs = q.get("secondary_kcs", [])

            if primary_kc in kc2idx:
                item_kc_requirements[kc2idx[primary_kc]] = 0.7

            for kc in secondary_kcs:
                if kc in kc2idx:
                    item_kc_requirements[kc2idx[kc]] = max(
                        item_kc_requirements[kc2idx[kc]],
                        0.3
                    )

        for _, acts in q.get("kc_actions", {}).items():
            for act in acts:
                if act in action2idx:
                    item_action[action2idx[act]] = 1.0

        rp = q.get("reasoning_pattern", None)
        if rp in reason2idx:
            item_reasoning[reason2idx[rp]] = 1.0

        es = q.get("error_source", None)
        if es in error2idx:
            item_error[error2idx[es]] = 1.0

        ds = q.get("difficulty_source", None)
        if ds in difficulty2idx:
            item_difficulty[difficulty2idx[ds]] = 1.0

        steps_required = int(q.get("steps_required", 1))
        if steps_required <= 1:
            item_steps[step2idx["1"]] = 1.0
        elif steps_required == 2:
            item_steps[step2idx["2"]] = 1.0
        elif steps_required == 3:
            item_steps[step2idx["3"]] = 1.0
        else:
            item_steps[step2idx["4_plus"]] = 1.0

        for kc in q.get("official_subject_path", []):
            if kc in kc2idx:
                item_subject_path[kc2idx[kc]] = 1.0

        item_semantics = np.concatenate([
            item_kc_requirements,
            item_action,
            item_reasoning,
            item_error,
            item_difficulty,
            item_steps,
            item_subject_path
        ], axis=0).astype(np.float32)

        data[qid] = {
            "item_semantics": item_semantics,
            "item_kc_requirements": item_kc_requirements.astype(np.float32),
            "item_reasoning": item_reasoning.astype(np.float32),
            "item_error": item_error.astype(np.float32),
            "item_steps": item_steps.astype(np.float32),
        }

    return data


def _mean_feature(records, ids, key):
    arr = [records[i][key] for i in ids if i in records]

    if len(arr) == 0:
        raise ValueError(f"No records found for key={key}")

    return np.stack(arr, axis=0).mean(axis=0).astype(np.float32)


def build_semantic_resources_student_cold(
    warm_student_jsonl_path,
    question_jsonl_path,
    student_n,
    item_n,
    cold_students_json_path=None,
    cold_student_jsonl_path=None,
    fill_cold="warm_mean",
    require_cold_semantics=False,
    required_cold_student_ids=None,
):
    warm_student_objs = load_jsonl(warm_student_jsonl_path)
    question_objs = load_jsonl(question_jsonl_path)

    student_vocabs = _build_student_vocabs_from_objects(
        student_objs=warm_student_objs,
        question_objs=question_objs
    )

    question_vocabs = _build_question_vocabs(
        question_objs=question_objs,
        kc_list=student_vocabs["kc_list"],
        reason_list=student_vocabs["reason_list"],
        error_list=student_vocabs["error_list"]
    )

    warm_records = _read_student_semantic_jsonl_structured(
        warm_student_jsonl_path,
        student_vocabs
    )

    item_records = _read_item_semantic_jsonl_structured(
        question_jsonl_path,
        question_vocabs
    )

    cold_records = {}

    if cold_student_jsonl_path is not None and cold_student_jsonl_path != "":
        cold_records = _read_student_semantic_jsonl_structured(
            cold_student_jsonl_path,
            student_vocabs
        )

    cold_students = set()

    if cold_students_json_path is not None and cold_students_json_path != "":
        with open(cold_students_json_path, "r", encoding="utf-8") as f:
            cold_info = json.load(f)

        cold_students = set(int(x) for x in cold_info.get("cold_students", []))

    # ---------------------------------------------------------
    # NEW:
    # required_cold_student_ids 用来指定当前实验真正需要检查语义的冷学生
    #
    # 0-shot:
    #   required_cold_student_ids=None
    #   通常不强制要求 cold support 语义，可用 warm_mean 填充
    #
    # 5/10/20-shot:
    #   required_cold_student_ids = test_cold_query_{shot}.csv 中出现的学生
    #   只要求这些学生在 cold_student_jsonl_path 中有语义
    # ---------------------------------------------------------
    if required_cold_student_ids is None:
        required_cold_students = set(cold_students)
    else:
        required_cold_students = set(int(x) for x in required_cold_student_ids)

    invalid_required = sorted([
        uid for uid in required_cold_students
        if uid < 0 or uid >= student_n
    ])
    if len(invalid_required) > 0:
        raise ValueError(
            f"required_cold_student_ids contains ids outside [0, {student_n}): "
            f"{invalid_required[:50]}"
        )

    if require_cold_semantics:
        missing_required = sorted([
            uid for uid in required_cold_students
            if uid not in cold_records
        ])

        if len(missing_required) > 0:
            raise ValueError(
                f"Missing required cold student semantics. "
                f"missing_count={len(missing_required)}, "
                f"first_missing={missing_required[:50]}"
            )

    warm_students = sorted([
        uid for uid in warm_records.keys()
        if uid not in cold_students
    ])

    if len(warm_students) == 0:
        raise ValueError(
            "No warm students found. Check warm_student_jsonl_path or cold_students.json."
        )

    student_keys = [
        "student_semantics",
        "student_kc_mastery",
        "student_reasoning",
        "student_error",
        "student_traits",
        "student_steps",
    ]

    item_keys = [
        "item_semantics",
        "item_kc_requirements",
        "item_reasoning",
        "item_error",
        "item_steps",
    ]

    warm_mean = {
        key: _mean_feature(warm_records, warm_students, key)
        for key in student_keys
    }

    student_arrays = {}

    for key in student_keys:
        dim = warm_mean[key].shape[0]
        arr = np.zeros((student_n, dim), dtype=np.float32)

        for uid in range(student_n):
            if uid in warm_records:
                arr[uid] = warm_records[uid][key]

            elif uid in cold_records:
                arr[uid] = cold_records[uid][key]

            else:
                if uid in cold_students:
                    # 只有 required_cold_students 才强制报错
                    if require_cold_semantics and uid in required_cold_students:
                        raise ValueError(
                            f"Required cold student {uid} missing in "
                            f"cold_student_jsonl_path for key={key}"
                        )

                    # 非 required 的 cold student 可以填充
                    if fill_cold == "warm_mean":
                        arr[uid] = warm_mean[key]
                    elif fill_cold == "zero":
                        arr[uid] = np.zeros(dim, dtype=np.float32)
                    else:
                        raise ValueError(f"Unsupported fill_cold: {fill_cold}")

                else:
                    raise ValueError(
                        f"Warm student {uid} missing in warm_student_jsonl_path for key={key}"
                    )

        student_arrays[key] = arr

    item_arrays = {}

    for key in item_keys:
        if len(item_records) == 0:
            raise ValueError("No item semantic records found.")

        first_id = sorted(item_records.keys())[0]
        dim = item_records[first_id][key].shape[0]
        arr = np.zeros((item_n, dim), dtype=np.float32)

        for iid in range(item_n):
            if iid not in item_records:
                raise ValueError(
                    f"Item {iid} missing in question_jsonl_path for key={key}"
                )

            arr[iid] = item_records[iid][key]

        item_arrays[key] = arr

    print("=" * 80)
    print("[STUDENT-COLD-SEM] semantic resources loaded")
    print(f"[STUDENT-COLD-SEM] warm_student_records={len(warm_records)}")
    print(f"[STUDENT-COLD-SEM] cold_student_records={len(cold_records)}")
    print(f"[STUDENT-COLD-SEM] cold_students_total={len(cold_students)}")
    print(f"[STUDENT-COLD-SEM] required_cold_students={len(required_cold_students)}")
    print(f"[STUDENT-COLD-SEM] fill_cold={fill_cold}")
    print(f"[STUDENT-COLD-SEM] require_cold_semantics={require_cold_semantics}")
    print(f"[STUDENT-COLD-SEM] kc_vocab={len(student_vocabs['kc_list'])}")
    print(f"[STUDENT-COLD-SEM] reason_vocab={len(student_vocabs['reason_list'])}")
    print(f"[STUDENT-COLD-SEM] error_vocab={len(student_vocabs['error_list'])}")
    print(f"[STUDENT-COLD-SEM] trait_vocab={len(student_vocabs['trait_list'])}")
    print(f"[STUDENT-COLD-SEM] action_vocab={len(question_vocabs['action_list'])}")
    print(f"[STUDENT-COLD-SEM] diff_vocab={len(question_vocabs['difficulty_list'])}")
    print(f"[STUDENT-COLD-SEM] student_semantics={student_arrays['student_semantics'].shape}")
    print(f"[STUDENT-COLD-SEM] item_semantics={item_arrays['item_semantics'].shape}")
    print("=" * 80)

    return {
        "student_semantics": student_arrays["student_semantics"],
        "item_semantics": item_arrays["item_semantics"],
        "student_kc_mastery": student_arrays["student_kc_mastery"],
        "item_kc_requirements": item_arrays["item_kc_requirements"],
        "student_reasoning": student_arrays["student_reasoning"],
        "item_reasoning": item_arrays["item_reasoning"],
        "student_error": student_arrays["student_error"],
        "item_error": item_arrays["item_error"],
        "student_traits": student_arrays["student_traits"],
        "student_steps": student_arrays["student_steps"],
        "item_steps": item_arrays["item_steps"],
    }



def load_matrix_file(filepath: str, dtype=np.float32):
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".npy":
        arr = np.load(filepath)
    elif ext in [".csv", ".txt"]:
        arr = np.loadtxt(filepath, delimiter=",", dtype=dtype)
    else:
        raise ValueError(f"Unsupported matrix file format: {filepath}")

    return np.asarray(arr, dtype=dtype)


def validate_lrcd_resources(student_emb, item_emb, concept_emb, user_n, item_n, knowledge_n):
    if student_emb.shape[0] != user_n:
        raise ValueError(f"student_emb rows mismatch: got {student_emb.shape[0]}, expected {user_n}")

    if item_emb.shape[0] != item_n:
        raise ValueError(f"item_emb rows mismatch: got {item_emb.shape[0]}, expected {item_n}")

    if concept_emb.shape[0] != knowledge_n:
        raise ValueError(f"concept_emb rows mismatch: got {concept_emb.shape[0]}, expected {knowledge_n}")
