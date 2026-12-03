import os
import json
import pandas as pd


DATA_DIR = "../data/NIPs2020_coldstu_20"
QUERY_FILE = "test_cold_query_10.csv"
SEM_FILE = "student_semantics_support_5.jsonl"


def get_id(obj):
    for key in ["user_id", "student_id", "stu_id", "id"]:
        if key in obj:
            return int(obj[key])
    raise KeyError(f"Cannot find student id key in json object: {obj.keys()}")


def main():
    query_path = os.path.join(DATA_DIR, QUERY_FILE)
    sem_path = os.path.join(DATA_DIR, SEM_FILE)

    query_df = pd.read_csv(query_path)
    query_ids = set(map(int, query_df["user_id"].unique()))

    sem_ids = set()
    bad_lines = []

    with open(sem_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
                sid = get_id(obj)
                sem_ids.add(sid)
            except Exception as e:
                bad_lines.append((line_no, str(e)))

    missing_ids = sorted(query_ids - sem_ids)
    extra_ids = sorted(sem_ids - query_ids)

    print("=" * 80)
    print("Check 5-shot cold student semantics")
    print("=" * 80)
    print(f"query file: {query_path}")
    print(f"semantic file: {sem_path}")
    print()
    print(f"query student count   : {len(query_ids)}")
    print(f"semantic student count: {len(sem_ids)}")
    print(f"missing count         : {len(missing_ids)}")
    print(f"extra count           : {len(extra_ids)}")
    print(f"bad json lines        : {len(bad_lines)}")
    print()

    if missing_ids:
        print("Missing student ids:")
        print(missing_ids[:200])

        out_path = os.path.join(DATA_DIR, "missing_semantic_students_5.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            for sid in missing_ids:
                f.write(str(sid) + "\n")

        print()
        print(f"Saved missing ids to: {out_path}")
    else:
        print("OK: every student in test_cold_query_5.csv has semantics.")

    if bad_lines:
        print()
        print("Bad json lines:")
        for line_no, err in bad_lines[:20]:
            print(f"line {line_no}: {err}")


if __name__ == "__main__":
    main()
