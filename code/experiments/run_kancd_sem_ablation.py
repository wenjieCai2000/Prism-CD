import os
import re
import sys
import csv
import json
import time
import argparse
import subprocess
from datetime import datetime


ABLATION_CONFIGS = [
    {
        "name": "A0",
        "use_stu_sem": False,
        "use_item_sem": False,
        "use_pair_gap": False,
        "use_node_loss": False,
        "use_pair_loss": False,
        "note": "KaNCD-SEM backbone-equivalent: all semantic modules disabled."
    },
    {
        "name": "A1",
        "use_stu_sem": True,
        "use_item_sem": False,
        "use_pair_gap": False,
        "use_node_loss": False,
        "use_pair_loss": False,
        "note": "Only student semantic residual enabled."
    },
    {
        "name": "A2",
        "use_stu_sem": False,
        "use_item_sem": True,
        "use_pair_gap": False,
        "use_node_loss": False,
        "use_pair_loss": False,
        "note": "Only item semantic residual enabled."
    },
    {
        "name": "A3",
        "use_stu_sem": False,
        "use_item_sem": False,
        "use_pair_gap": True,
        "use_node_loss": False,
        "use_pair_loss": False,
        "note": "Only pair gap branch affects discrimination; no pair loss."
    },
    {
        "name": "A4",
        "use_stu_sem": True,
        "use_item_sem": True,
        "use_pair_gap": False,
        "use_node_loss": False,
        "use_pair_loss": False,
        "note": "Student + item semantic residuals; no pair gap; no auxiliary loss."
    },
    {
        "name": "A5",
        "use_stu_sem": True,
        "use_item_sem": True,
        "use_pair_gap": True,
        "use_node_loss": False,
        "use_pair_loss": False,
        "note": "All semantic branches enabled, but no auxiliary loss."
    },
    {
        "name": "A6",
        "use_stu_sem": True,
        "use_item_sem": True,
        "use_pair_gap": True,
        "use_node_loss": True,
        "use_pair_loss": False,
        "note": "All semantic branches + node loss."
    },
    {
        "name": "A7",
        "use_stu_sem": True,
        "use_item_sem": True,
        "use_pair_gap": True,
        "use_node_loss": False,
        "use_pair_loss": True,
        "note": "All semantic branches + pair loss."
    },
    {
        "name": "A8",
        "use_stu_sem": True,
        "use_item_sem": True,
        "use_pair_gap": True,
        "use_node_loss": True,
        "use_pair_loss": True,
        "note": "Full KaNCD-SEM."
    },
]


TEST_RE = re.compile(
    r"on test data:\s*auc:\s*([0-9.]+),\s*accuracy:\s*([0-9.]+),\s*rmse:\s*([0-9.]+)",
    re.IGNORECASE
)

VALID_RE = re.compile(
    r"\[Epoch\s+(\d+)/(\d+)\]\s+valid auc:\s*([0-9.]+),\s*accuracy:\s*([0-9.]+),\s*rmse:\s*([0-9.]+)",
    re.IGNORECASE
)

EARLY_STOP_RE = re.compile(
    r"Early stopped at epoch\s+(\d+).*best_epoch=(\d+),\s*best_([a-zA-Z]+)=([0-9.]+)",
    re.IGNORECASE
)


def bool_to_cli(v):
    return "true" if bool(v) else "false"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def parse_metrics_from_text(text):
    result = {
        "best_valid_epoch": "",
        "best_valid_auc": "",
        "best_valid_accuracy": "",
        "best_valid_rmse": "",
        "test_auc": "",
        "test_accuracy": "",
        "test_rmse": "",
        "early_stopped_epoch": "",
    }

    valid_records = []

    for m in VALID_RE.finditer(text):
        epoch_i = int(m.group(1))
        auc = float(m.group(3))
        acc = float(m.group(4))
        rmse = float(m.group(5))

        valid_records.append({
            "epoch": epoch_i,
            "auc": auc,
            "accuracy": acc,
            "rmse": rmse,
        })

    if valid_records:
        best = max(valid_records, key=lambda x: x["auc"])
        result["best_valid_epoch"] = best["epoch"]
        result["best_valid_auc"] = best["auc"]
        result["best_valid_accuracy"] = best["accuracy"]
        result["best_valid_rmse"] = best["rmse"]

    m_test = TEST_RE.search(text)
    if m_test:
        result["test_auc"] = float(m_test.group(1))
        result["test_accuracy"] = float(m_test.group(2))
        result["test_rmse"] = float(m_test.group(3))

    m_stop = EARLY_STOP_RE.search(text)
    if m_stop:
        result["early_stopped_epoch"] = int(m_stop.group(1))

    return result


def write_summary_csv(summary_path, rows):
    fieldnames = [
        "experiment",
        "seed",
        "dataset",
        "returncode",
        "duration_sec",
        "use_stu_sem",
        "use_item_sem",
        "use_pair_gap",
        "use_node_loss",
        "use_pair_loss",
        "best_valid_epoch",
        "best_valid_auc",
        "best_valid_accuracy",
        "best_valid_rmse",
        "test_auc",
        "test_accuracy",
        "test_rmse",
        "early_stopped_epoch",
        "run_tag",
        "console_log",
        "note",
    ]

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def run_one(args, cfg, seed, output_root):
    exp_name = cfg["name"]
    run_tag = f"{exp_name}_seed{seed}"

    exp_dir = os.path.join(output_root, run_tag)
    ensure_dir(exp_dir)

    console_log_path = os.path.join(exp_dir, "console.log")
    config_path = os.path.join(exp_dir, "config.json")

    full_config = {
        "experiment": exp_name,
        "seed": seed,
        "dataset": args.dataset,
        "epoch": args.epoch,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gpu": args.gpu,
        "index": args.index,
        "student_sem_file": args.student_sem_file,
        "question_sem_file": args.question_sem_file,
        "early_stop": args.early_stop,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "monitor": args.monitor,
        **cfg,
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(full_config, f, ensure_ascii=False, indent=2)

    cmd = [
        args.python,
        args.main,
        "--model-name", "kancd_sem",
        "--dataset", args.dataset,
        "--epoch", str(args.epoch),
        "--learning-rate", str(args.learning_rate),
        "--batch-size", str(args.batch_size),
        "--gpu", args.gpu,
        "--index", str(args.index),
        "--student-sem-file", args.student_sem_file,
        "--question-sem-file", args.question_sem_file,
        "--seed", str(seed),
        "--run-tag", run_tag,
        "--patience", str(args.patience),
        "--min-delta", str(args.min_delta),
        "--monitor", args.monitor,
        "--use-stu-sem", bool_to_cli(cfg["use_stu_sem"]),
        "--use-item-sem", bool_to_cli(cfg["use_item_sem"]),
        "--use-pair-gap", bool_to_cli(cfg["use_pair_gap"]),
        "--use-node-loss", bool_to_cli(cfg["use_node_loss"]),
        "--use-pair-loss", bool_to_cli(cfg["use_pair_loss"]),
    ]

    if args.early_stop:
        cmd.append("--early-stop")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    print("=" * 100)
    print(f"[START] {run_tag}")
    print("[COMMAND]")
    print(" ".join(cmd))
    print("=" * 100)

    start = time.time()

    with open(console_log_path, "w", encoding="utf-8", errors="replace") as log_f:
        process = subprocess.Popen(
            cmd,
            cwd=args.cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )

        for line in process.stdout:
            print(line, end="")
            log_f.write(line)

        returncode = process.wait()

    duration = time.time() - start

    with open(console_log_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    metrics = parse_metrics_from_text(text)

    row = {
        "experiment": exp_name,
        "seed": seed,
        "dataset": args.dataset,
        "returncode": returncode,
        "duration_sec": round(duration, 2),
        "use_stu_sem": cfg["use_stu_sem"],
        "use_item_sem": cfg["use_item_sem"],
        "use_pair_gap": cfg["use_pair_gap"],
        "use_node_loss": cfg["use_node_loss"],
        "use_pair_loss": cfg["use_pair_loss"],
        "run_tag": run_tag,
        "console_log": console_log_path,
        "note": cfg.get("note", ""),
        **metrics,
    }

    print("=" * 100)
    print(f"[DONE] {run_tag} | returncode={returncode} | duration={duration:.2f}s")
    print(
        f"best_valid_auc={row.get('best_valid_auc')} | "
        f"test_auc={row.get('test_auc')} | "
        f"test_acc={row.get('test_accuracy')} | "
        f"test_rmse={row.get('test_rmse')}"
    )
    print("=" * 100)

    return row


def parse_seed_list(seed_text):
    parts = [x.strip() for x in seed_text.split(",") if x.strip()]
    return [int(x) for x in parts]


def filter_configs(names_text):
    if not names_text:
        return ABLATION_CONFIGS

    wanted = set(x.strip().upper() for x in names_text.split(",") if x.strip())

    selected = [cfg for cfg in ABLATION_CONFIGS if cfg["name"].upper() in wanted]

    if not selected:
        raise ValueError(f"No valid ablation config selected: {names_text}")

    return selected


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--python", default=sys.executable, type=str)
    parser.add_argument("--main", default="main.py", type=str)
    parser.add_argument("--cwd", default=None, type=str)

    parser.add_argument("--dataset", default="SHNU", type=str)
    parser.add_argument("--epoch", default=20, type=int)
    parser.add_argument("--learning-rate", default=0.001, type=float)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--gpu", default="cuda", type=str)
    parser.add_argument("--index", default=0, type=int)

    parser.add_argument("--student-sem-file", default="student_semantics.jsonl", type=str)
    parser.add_argument("--question-sem-file", default="question_semantics.jsonl", type=str)

    parser.add_argument("--early-stop", action="store_true",default=True)
    parser.add_argument("--patience", default=3, type=int)
    parser.add_argument("--min-delta", default=0.0001, type=float)
    parser.add_argument("--monitor", default="auc", choices=["auc", "accuracy", "rmse"], type=str)

    parser.add_argument(
        "--seeds",
        default="2026",
        type=str,
        help="Comma-separated seed list, e.g. 2021,2022,2023,2024,2025"
    )

    parser.add_argument(
        "--experiments",
        default="",
        type=str,
        help="Comma-separated experiment names. Empty means A0-A8. Example: A0,A5,A8"
    )

    parser.add_argument(
        "--output-root",
        default="",
        type=str,
        help="Where to save scheduler logs and summary. Empty means ../ablation_runs/..."
    )

    args = parser.parse_args()

    if args.cwd is None:
        args.cwd = os.path.dirname(os.path.abspath(args.main)) or "."

    if not os.path.isabs(args.main):
        args.main = os.path.abspath(os.path.join(args.cwd, args.main))

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    if args.output_root:
        output_root = args.output_root
    else:
        output_root = os.path.abspath(
            os.path.join(args.cwd, "..", "ablation_runs", f"kancd_sem_ablation_{timestamp}")
        )

    ensure_dir(output_root)

    seeds = parse_seed_list(args.seeds)
    configs = filter_configs(args.experiments)

    plan_path = os.path.join(output_root, "run_plan.json")
    summary_path = os.path.join(output_root, "summary.csv")

    plan = {
        "created_at": timestamp,
        "python": args.python,
        "main": args.main,
        "cwd": args.cwd,
        "dataset": args.dataset,
        "epoch": args.epoch,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gpu": args.gpu,
        "early_stop": args.early_stop,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "monitor": args.monitor,
        "seeds": seeds,
        "experiments": configs,
        "output_root": output_root,
    }

    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    print("=" * 100)
    print("KaNCD-SEM ablation scheduler started.")
    print(f"Output root : {output_root}")
    print(f"Summary CSV : {summary_path}")
    print(f"Experiments : {[cfg['name'] for cfg in configs]}")
    print(f"Seeds       : {seeds}")
    print("=" * 100)

    rows = []

    for seed in seeds:
        for cfg in configs:
            row = run_one(args, cfg, seed, output_root)
            rows.append(row)
            write_summary_csv(summary_path, rows)

    print("=" * 100)
    print("All experiments finished.")
    print(f"Summary saved to: {summary_path}")
    print("=" * 100)

    write_summary_csv(summary_path, rows)


if __name__ == "__main__":
    main()
