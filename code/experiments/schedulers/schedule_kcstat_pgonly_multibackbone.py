"""
schedule_kcstat_pgonly_multibackbone.py

Two-backbone scheduler for the next round:
  - No BASE by default, because BASE has already been run.
  - Replace sem_mlp with student_kc_mastery for stat prior.
  - Test new pair-gap alone: PG_ONLY, without item semantic and without student stat prior.

Placement:
  Alignment/schedulers/schedule_kcstat_pgonly_multibackbone.py

Run:
  python schedulers/schedule_kcstat_pgonly_multibackbone.py ^
    --dataset SHNU ^
    --seeds 2024 2025 2026 ^
    --epoch 20 ^
    --gpu cuda

Smoke:
  python schedulers/schedule_kcstat_pgonly_multibackbone.py ^
    --dataset SHNU ^
    --seeds 2024 ^
    --epoch 1 ^
    --gpu cuda
"""

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


METRIC_RE = re.compile(
    r"on test data:\s*auc:\s*([0-9.]+),\s*accuracy:\s*([0-9.]+),\s*rmse:\s*([0-9.]+)",
    re.I,
)


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = str(v).strip().lower()
    if v in {"yes", "true", "t", "1", "y"}:
        return True
    if v in {"no", "false", "f", "0", "n"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def tag_float(x):
    s = f"{float(x):.6f}".rstrip("0").rstrip(".")
    if s.startswith("0."):
        return s.replace("0.", "").replace(".", "")
    return s.replace(".", "p")


def q(cmd):
    return " ".join(shlex.quote(str(x)) for x in cmd)


def parse_metrics(text):
    m = METRIC_RE.findall(text or "")
    if not m:
        return None
    auc, acc, rmse = m[-1]
    return float(auc), float(acc), float(rmse)


def common_args(args, model_name):
    out = [
        "--model-name", model_name,
        "--dataset", args.dataset,
        "--epoch", str(args.epoch),
        "--learning-rate", str(args.learning_rate),
        "--batch-size", str(args.batch_size),
        "--gpu", args.gpu,
        "--patience", str(args.patience),
        "--min-delta", str(args.min_delta),
        "--monitor", args.monitor,
        "--student-sem-file", args.student_sem_file,
        "--question-sem-file", args.question_sem_file,
    ]
    if args.early_stop:
        out.append("--early-stop")
    if args.silence_child:
        out.append("--silence")
    return out


def item_only_args():
    return [
        "--use-stu-sem", "false",
        "--use-item-sem", "true",
        "--use-item-emb-sem", "true",
        "--use-item-disc-sem", "true",
        "--item-alpha-init", "0.01",
        "--item-alpha-trainable", "false",
        "--item-disc-alpha-init", "0.05",
        "--item-disc-alpha-trainable", "false",
        "--use-pair-gap", "false",
        "--use-pair-loss", "false",
        "--use-node-loss", "false",
    ]


def stat_kc_count_args():
    # Requires student_kc_mastery.shape[1] == knowledge_n.
    return [
        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "stat_prior",
        "--stu-stat-source", "kc_mastery",
        "--stu-stat-fusion", "count_sqrt",
        "--stu-stat-w-max", "0.10",
        "--use-item-sem", "true",
        "--use-item-emb-sem", "true",
        "--use-item-disc-sem", "true",
        "--item-alpha-init", "0.01",
        "--item-alpha-trainable", "false",
        "--item-disc-alpha-init", "0.05",
        "--item-disc-alpha-trainable", "false",
        "--use-pair-gap", "false",
        "--use-pair-loss", "false",
        "--use-node-loss", "false",
    ]


def pg_only_args(beta):
    # New pair-gap alone: no item semantic, no student semantic/stat prior.
    return [
        "--use-item-sem", "false",
        "--use-stu-sem", "false",
        "--use-pair-gap", "true",
        "--pair-gap-mode", "logit_penalty",
        "--pair-gap-feature-mode", "safe",
        "--pair-gap-score-activation", "sigmoid",
        "--pair-gap-beta-init", str(beta),
        "--pair-gap-beta-trainable", "false",
        "--pair-gap-zero-init", "true",
        "--use-pair-loss", "false",
        "--use-node-loss", "false",
    ]


def make_jobs(args):
    jobs = []

    if "ncd" in args.backbones:
        if args.include_base:
            jobs.append(("NCD", "BASE", "def", []))
        jobs.append(("NCD", "ITEM_ONLY", "sem", item_only_args()))
        jobs.append(("NCD", "STAT_KC_COUNT_0p1", "sem", stat_kc_count_args()))
        for beta in args.pg_betas:
            jobs.append(("NCD", f"PG_ONLY_B{tag_float(beta)}", "sem", pg_only_args(beta)))

    if "kancd" in args.backbones:
        if args.include_base:
            jobs.append(("KaNCD", "BASE", "kancd", []))
        jobs.append(("KaNCD", "ITEM_ONLY", "kancd_sem", item_only_args()))
        jobs.append(("KaNCD", "STAT_KC_COUNT_0p1", "kancd_sem", stat_kc_count_args()))
        for beta in args.pg_betas:
            jobs.append(("KaNCD", f"PG_ONLY_B{tag_float(beta)}", "kancd_sem", pg_only_args(beta)))

    return jobs


def run_stream(cmd, log_path, cwd, dry_run=False, stream=True):
    if dry_run:
        print("[DRY-RUN]", q(cmd))
        return 0, ""

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUNBUFFERED", "1")

    cmd = list(cmd)
    if len(cmd) >= 2 and cmd[0].lower().endswith(("python.exe", "python")):
        if "-u" not in cmd[1:3]:
            cmd.insert(1, "-u")

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        bufsize=0,
        env=env,
    )

    chunks = []
    with open(log_path, "wb") as f:
        while True:
            chunk = proc.stdout.read(1)
            if not chunk:
                break
            chunks.append(chunk)
            f.write(chunk)
            f.flush()
            if stream:
                try:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                except Exception:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()

    rc = proc.wait()
    text = b"".join(chunks).decode("utf-8", errors="replace")
    return rc, text


def summarize(df):
    ok = df[
        (df["returncode"] == 0)
        & df["auc"].notna()
        & df["acc"].notna()
        & df["rmse"].notna()
    ].copy()

    if ok.empty:
        return pd.DataFrame(columns=[
            "backbone", "config", "auc_mean", "auc_std", "acc_mean", "acc_std",
            "rmse_mean", "rmse_std", "n",
        ])

    s = (
        ok.groupby(["backbone", "config"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            acc_mean=("acc", "mean"),
            acc_std=("acc", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            n=("seed", "count"),
        )
    )

    for col in ["auc_std", "acc_std", "rmse_std"]:
        s[col] = s[col].fillna(0.0)

    s = s.sort_values(["backbone", "auc_mean", "rmse_mean"], ascending=[True, False, True])
    return s.reset_index(drop=True)


def add_deltas_vs_item(s):
    if s.empty:
        return s

    out = s.copy()
    out["delta_auc_vs_item"] = np.nan
    out["delta_acc_vs_item"] = np.nan
    out["delta_rmse_vs_item"] = np.nan

    for backbone in out["backbone"].unique():
        mask = out["backbone"] == backbone
        item = out[mask & (out["config"] == "ITEM_ONLY")]
        if item.empty:
            continue

        auc0 = float(item.iloc[0]["auc_mean"])
        acc0 = float(item.iloc[0]["acc_mean"])
        rmse0 = float(item.iloc[0]["rmse_mean"])

        out.loc[mask, "delta_auc_vs_item"] = out.loc[mask, "auc_mean"] - auc0
        out.loc[mask, "delta_acc_vs_item"] = out.loc[mask, "acc_mean"] - acc0
        out.loc[mask, "delta_rmse_vs_item"] = out.loc[mask, "rmse_mean"] - rmse0

    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="SHNU")
    p.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026])
    p.add_argument("--backbones", nargs="+", choices=["ncd", "kancd"], default=["ncd", "kancd"])
    p.add_argument("--include-base", default=False, type=str2bool)
    p.add_argument("--pg-betas", nargs="+", type=float, default=[0.001, 0.003, 0.005])

    p.add_argument("--epoch", type=int, default=20)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--gpu", default="cuda")
    p.add_argument("--early-stop", default=True, type=str2bool)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--monitor", choices=["auc", "accuracy", "rmse"], default="auc")

    p.add_argument("--student-sem-file", default="student_semantics.jsonl")
    p.add_argument("--question-sem-file", default="question_semantics.jsonl")

    p.add_argument("--python", default=sys.executable)
    p.add_argument("--main", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stop-on-fail", action="store_true")
    p.add_argument("--stream-output", default=True, type=str2bool)
    p.add_argument("--silence-child", action="store_true")

    args = p.parse_args()

    script_path = Path(__file__).resolve()
    scheduler_dir = script_path.parent
    project_root = scheduler_dir.parent

    main_path = Path(args.main).resolve() if args.main else project_root / "main_new.py"
    if not main_path.exists():
        raise FileNotFoundError(f"Cannot find main_new.py: {main_path}")

    ts = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    out_dir = Path(args.out_dir).resolve() if args.out_dir else scheduler_dir / f"kcstat_pgonly_multibackbone_round_{ts}"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    jobs = make_jobs(args)

    print("=" * 100)
    print(f"Project root : {project_root}")
    print(f"Main script  : {main_path}")
    print(f"Output dir   : {out_dir}")
    print(f"Dataset      : {args.dataset}")
    print(f"Backbones    : {args.backbones}")
    print(f"Seeds        : {args.seeds}")
    print(f"Include base : {args.include_base}")
    print(f"PG betas     : {args.pg_betas}")
    print(f"Configs      : {len(jobs)}")
    print(f"Total jobs   : {len(jobs) * len(args.seeds)}")
    print("=" * 100)

    rows = []
    total = len(jobs) * len(args.seeds)
    idx = 0

    for backbone, config, model_name, extra in jobs:
        for seed in args.seeds:
            idx += 1
            run_tag = f"{backbone}_{config}_seed{seed}".replace("/", "_")
            cmd = [
                args.python,
                str(main_path),
                *common_args(args, model_name),
                "--seed", str(seed),
                "--run-tag", run_tag,
                *extra,
            ]

            log_path = logs_dir / f"{run_tag}.out.txt"

            print("\n" + "-" * 100)
            print(f"[{idx}/{total}] backbone={backbone}, config={config}, seed={seed}")
            print(q(cmd))
            print(f"[LOG] {log_path}")
            print("-" * 100)

            t0 = time.time()
            rc, text = run_stream(
                cmd=cmd,
                log_path=log_path,
                cwd=project_root,
                dry_run=args.dry_run,
                stream=args.stream_output,
            )
            seconds = time.time() - t0

            metrics = parse_metrics(text)
            auc = acc = rmse = None
            if metrics:
                auc, acc, rmse = metrics
                print(f"\n[OK] auc={auc:.6f}, acc={acc:.6f}, rmse={rmse:.6f}, time={seconds:.1f}s")
            else:
                print(f"\n[WARN] Metrics not parsed. returncode={rc}, time={seconds:.1f}s")
                print(f"       log: {log_path}")

            rows.append({
                "backbone": backbone,
                "config": config,
                "model_name": model_name,
                "seed": seed,
                "auc": auc,
                "acc": acc,
                "rmse": rmse,
                "returncode": rc,
                "seconds": seconds,
                "run_tag": run_tag,
                "cmd": q(cmd),
                "stdout_file": str(log_path),
            })

            per_seed = pd.DataFrame(rows)
            per_seed_path = out_dir / "per_seed_results.csv"
            per_seed.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

            summary = add_deltas_vs_item(summarize(per_seed))
            summary_path = out_dir / "mean_std_results.csv"
            summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

            if rc != 0 and args.stop_on_fail:
                print("[STOP] returncode != 0 and --stop-on-fail enabled.")
                print(f"Per-seed results: {per_seed_path}")
                print(f"Summary results : {summary_path}")
                return

    per_seed = pd.DataFrame(rows)
    per_seed_path = out_dir / "per_seed_results.csv"
    per_seed.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    summary = add_deltas_vs_item(summarize(per_seed))
    summary_path = out_dir / "mean_std_results.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100)
    print(f"Per-seed results saved to:\n{per_seed_path}")
    print(f"\nMean/std results saved to:\n{summary_path}")

    if not summary.empty:
        print("\n=== Ranking by backbone, AUC mean desc, RMSE mean asc ===")
        print(summary.to_string(index=False))
    else:
        print("\n[WARN] No successful results to summarize.")
    print("=" * 100)


if __name__ == "__main__":
    main()
