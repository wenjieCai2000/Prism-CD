"""
schedule_shnu_newsem_old_new_paths.py

Goal:
  Verify improved SHNU semantic resources on two backbones and two full paths.

Backbones:
  - NCD      model-name=sem / def
  - KaNCD    model-name=kancd_sem / kancd

Configs:
  - BASE
  - ITEM_ONLY
  - FULL_OLD_LEGACY_DISC
  - FULL_NEW_LOGIT_SAFE

Default:
  dataset = SHNU
  seeds = 2024 2025 2026

Example:
  python schedulers/schedule_shnu_newsem_old_new_paths.py ^
    --dataset SHNU ^
    --seeds 2024 2025 2026 ^
    --gpu cuda ^
    --epoch 20

Single-seed smoke:
  python schedulers/schedule_shnu_newsem_old_new_paths.py ^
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


def quote_cmd(cmd):
    return " ".join(shlex.quote(str(x)) for x in cmd)


def parse_metrics(text):
    m = METRIC_RE.findall(text or "")
    if not m:
        return None

    auc, acc, rmse = m[-1]
    return float(auc), float(acc), float(rmse)


def common_args(args, model_name, run_tag, seed):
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
        "--seed", str(seed),
        "--run-tag", run_tag,
    ]

    if args.early_stop:
        out.append("--early-stop")

    if args.silence_child:
        out.append("--silence")

    return out


def item_flags(args):
    return [
        "--use-item-sem", "true",
        "--use-item-emb-sem", "true",
        "--use-item-disc-sem", "true",
        "--item-alpha-init", str(args.item_alpha),
        "--item-alpha-trainable", "false",
        "--item-disc-alpha-init", str(args.item_disc_alpha),
        "--item-disc-alpha-trainable", "false",
    ]


def old_legacy_flags(args):
    return [
        *item_flags(args),

        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "emb",
        "--student-sem-fusion", "residual",
        "--stu-alpha-init", str(args.old_stu_alpha),
        "--stu-alpha-trainable", "true",

        "--use-pair-gap", "true",
        "--pair-gap-mode", "disc",
        "--pair-gap-feature-mode", "legacy",
        "--pair-gap-score-source", "mlp",
        "--pair-gap-score-activation", "raw",
        "--pair-gap-alpha-init", str(args.old_pair_gap_alpha),
        "--pair-gap-alpha-trainable", "true",

        "--use-pair-loss", "true",
        "--pair-loss-type", "mse",
        "--pair-loss-target-transform", "none",
        "--lambda-pair", str(args.old_lambda_pair),
        "--pair-loss-warmup-epoch", "0",
        "--pair-loss-ramp-epoch", "0",

        "--use-node-loss", "true",
        "--node-loss-mode", "legacy",
        "--use-item-node-loss", "true",
        "--use-stu-node-loss", "true",
        "--lambda-node", str(args.old_lambda_node),
        "--node-loss-warmup-epoch", "0",
        "--node-loss-ramp-epoch", "0",
    ]


def new_logit_safe_flags(args):
    return [
        *item_flags(args),

        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "stat_prior",
        "--stu-stat-source", args.new_stu_stat_source,
        "--stu-stat-fusion", "count_sqrt",
        "--stu-stat-w-max", str(args.new_stu_stat_w_max),

        "--use-pair-gap", "true",
        "--pair-gap-mode", "logit_penalty",
        "--pair-gap-feature-mode", args.new_pair_gap_feature_mode,
        "--pair-gap-score-source", args.new_pair_gap_score_source,
        "--pair-gap-score-activation", "sigmoid",
        "--pair-gap-beta-init", str(args.new_pair_gap_beta),
        "--pair-gap-beta-trainable", "false",
        "--pair-gap-zero-init", str(args.new_pair_gap_zero_init).lower(),

        "--use-pair-loss", "true",
        "--pair-loss-type", "smooth_l1",
        "--pair-loss-target-transform", "batch_minmax",
        "--lambda-pair", str(args.new_lambda_pair),
        "--pair-loss-warmup-epoch", str(args.new_pair_loss_warmup_epoch),
        "--pair-loss-ramp-epoch", str(args.new_pair_loss_ramp_epoch),

        "--use-node-loss", "true",
        "--node-loss-mode", "item_adapter",
        "--use-item-node-loss", "true",
        "--use-stu-node-loss", "false",
        "--lambda-node", str(args.new_lambda_node),
        "--node-loss-warmup-epoch", str(args.new_node_loss_warmup_epoch),
        "--node-loss-ramp-epoch", str(args.new_node_loss_ramp_epoch),
    ]


def item_only_flags(args):
    return [
        *item_flags(args),
        "--use-stu-sem", "false",
        "--use-pair-gap", "false",
        "--use-pair-loss", "false",
        "--use-node-loss", "false",
    ]


def model_name_for(backbone, semantic):
    if backbone == "ncd":
        return "sem" if semantic else "def", "NCD"

    if backbone == "kancd":
        return "kancd_sem" if semantic else "kancd", "KaNCD"

    raise ValueError(f"Unsupported backbone: {backbone}")


def make_jobs(args):
    jobs = []

    for backbone in args.backbones:
        for config in args.configs:
            if config == "BASE":
                model_name, backbone_label = model_name_for(backbone, semantic=False)
                extra = []

            elif config == "ITEM_ONLY":
                model_name, backbone_label = model_name_for(backbone, semantic=True)
                extra = item_only_flags(args)

            elif config == "FULL_OLD_LEGACY_DISC":
                model_name, backbone_label = model_name_for(backbone, semantic=True)
                extra = old_legacy_flags(args)

            elif config == "FULL_NEW_LOGIT_SAFE":
                model_name, backbone_label = model_name_for(backbone, semantic=True)
                extra = new_logit_safe_flags(args)

            else:
                raise ValueError(f"Unsupported config: {config}")

            jobs.append({
                "backbone": backbone_label,
                "backbone_key": backbone,
                "config": config,
                "model_name": model_name,
                "extra_args": extra,
            })

    return jobs


def run_stream(cmd, log_path, cwd, dry_run=False, stream=True):
    if dry_run:
        print("[DRY-RUN]", quote_cmd(cmd))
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


def find_completed_log(logs_dir, run_tag):
    path = logs_dir / f"{run_tag}.out.txt"

    if not path.exists():
        return None

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    metrics = parse_metrics(text)

    if metrics is None:
        return None

    return path, text, metrics


def summarize(df):
    ok = df[
        (df["returncode"] == 0)
        & df["auc"].notna()
        & df["acc"].notna()
        & df["rmse"].notna()
    ].copy()

    if ok.empty:
        return pd.DataFrame()

    summary = (
        ok.groupby(["backbone", "config"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            acc_mean=("acc", "mean"),
            acc_std=("acc", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            n=("seed", "count"),
            seconds_mean=("seconds", "mean"),
        )
    )

    for col in ["auc_std", "acc_std", "rmse_std"]:
        summary[col] = summary[col].fillna(0.0)

    # Add internal deltas per backbone.
    summary["delta_auc_vs_base"] = np.nan
    summary["delta_auc_vs_item_only"] = np.nan
    summary["delta_auc_vs_old_full"] = np.nan
    summary["delta_auc_vs_new_full"] = np.nan

    for backbone in summary["backbone"].unique():
        mask = summary["backbone"] == backbone
        sub = summary[mask]

        ref_base = sub.loc[sub["config"] == "BASE", "auc_mean"]
        ref_item = sub.loc[sub["config"] == "ITEM_ONLY", "auc_mean"]
        ref_old = sub.loc[sub["config"] == "FULL_OLD_LEGACY_DISC", "auc_mean"]
        ref_new = sub.loc[sub["config"] == "FULL_NEW_LOGIT_SAFE", "auc_mean"]

        if len(ref_base) > 0:
            b = float(ref_base.iloc[0])
            summary.loc[mask, "delta_auc_vs_base"] = summary.loc[mask, "auc_mean"] - b

        if len(ref_item) > 0:
            i = float(ref_item.iloc[0])
            summary.loc[mask, "delta_auc_vs_item_only"] = summary.loc[mask, "auc_mean"] - i

        if len(ref_old) > 0:
            o = float(ref_old.iloc[0])
            summary.loc[mask, "delta_auc_vs_old_full"] = summary.loc[mask, "auc_mean"] - o

        if len(ref_new) > 0:
            n = float(ref_new.iloc[0])
            summary.loc[mask, "delta_auc_vs_new_full"] = summary.loc[mask, "auc_mean"] - n

    summary = summary.sort_values(
        ["backbone", "auc_mean", "rmse_mean"],
        ascending=[True, False, True]
    )

    return summary.reset_index(drop=True)


def write_progress(rows, out_dir):
    per_seed = pd.DataFrame(rows)
    per_seed_path = out_dir / "per_seed_results.csv"
    per_seed.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    summary = summarize(per_seed)
    summary_path = out_dir / "mean_std_results.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    return per_seed_path, summary_path, summary


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--dataset", default="SHNUV2")
    p.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026])
    p.add_argument("--backbones", nargs="+", choices=["ncd", "kancd"], default=["ncd", "kancd"])
    p.add_argument(
        "--configs",
        nargs="+",
        choices=[
            "BASE",
            "ITEM_ONLY",
            "FULL_OLD_LEGACY_DISC",
            "FULL_NEW_LOGIT_SAFE",
        ],
        default=[
            "BASE",
            "ITEM_ONLY",
            "FULL_OLD_LEGACY_DISC",
            "FULL_NEW_LOGIT_SAFE",
        ],
    )

    # Shared item semantic.
    p.add_argument("--item-alpha", type=float, default=0.01)
    p.add_argument("--item-disc-alpha", type=float, default=0.05)

    # Old path.
    p.add_argument("--old-stu-alpha", type=float, default=0.5)
    p.add_argument("--old-pair-gap-alpha", type=float, default=0.7)
    p.add_argument("--old-lambda-pair", type=float, default=0.10)
    p.add_argument("--old-lambda-node", type=float, default=0.05)

    # New path.
    p.add_argument("--new-stu-stat-source", choices=["kc_mastery", "sem_mlp"], default="kc_mastery")
    p.add_argument("--new-stu-stat-w-max", type=float, default=0.10)
    p.add_argument("--new-pair-gap-beta", type=float, default=0.003)
    p.add_argument(
        "--new-pair-gap-feature-mode",
        choices=["legacy", "safe", "safe_error"],
        default="safe",
    )
    p.add_argument(
        "--new-pair-gap-score-source",
        choices=["mlp", "heuristic"],
        default="mlp",
    )
    p.add_argument("--new-pair-gap-zero-init", default=True, type=str2bool)
    p.add_argument("--new-lambda-pair", type=float, default=0.0003)
    p.add_argument("--new-lambda-node", type=float, default=0.0003)
    p.add_argument("--new-pair-loss-warmup-epoch", type=int, default=3)
    p.add_argument("--new-pair-loss-ramp-epoch", type=int, default=3)
    p.add_argument("--new-node-loss-warmup-epoch", type=int, default=3)
    p.add_argument("--new-node-loss-ramp-epoch", type=int, default=3)

    # Training args.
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
    p.add_argument("--resume", default=True, type=str2bool)

    args = p.parse_args()

    script_path = Path(__file__).resolve()
    scheduler_dir = script_path.parent
    project_root = scheduler_dir.parent

    main_path = Path(args.main).resolve() if args.main else project_root / "main_new.py"

    if not main_path.exists():
        raise FileNotFoundError(f"Cannot find main script: {main_path}")

    ts = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())

    if args.out_dir is None:
        out_dir = scheduler_dir / f"shnu_newsem_old_new_paths_{ts}"
    else:
        out_dir = Path(args.out_dir).resolve()

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    jobs = make_jobs(args)
    total = len(jobs) * len(args.seeds)

    print("=" * 100)
    print(f"Project root       : {project_root}")
    print(f"Main script        : {main_path}")
    print(f"Output dir         : {out_dir}")
    print(f"Dataset            : {args.dataset}")
    print(f"Seeds              : {args.seeds}")
    print(f"Backbones          : {args.backbones}")
    print(f"Configs            : {args.configs}")
    print(f"Total jobs         : {total}")
    print(f"New stat source    : {args.new_stu_stat_source}")
    print(f"New beta           : {args.new_pair_gap_beta}")
    print("=" * 100)

    rows = []
    idx = 0

    for seed in args.seeds:
        for job in jobs:
            idx += 1

            backbone = job["backbone"]
            config = job["config"]
            model_name = job["model_name"]

            run_tag = f"{args.dataset}_{backbone}_{config}_seed{seed}".replace("/", "_")
            log_path = logs_dir / f"{run_tag}.out.txt"

            cmd = [
                args.python,
                str(main_path),
                *common_args(args, model_name, run_tag, seed),
                *job["extra_args"],
            ]

            print("\n" + "-" * 100)
            print(f"[{idx}/{total}] backbone={backbone}, config={config}, seed={seed}")
            print(quote_cmd(cmd))
            print(f"[LOG] {log_path}")
            print("-" * 100)

            reused = False
            metrics = None
            rc = None
            seconds = 0.0

            if args.resume:
                completed = find_completed_log(logs_dir, run_tag)
                if completed is not None:
                    _, text, metrics = completed
                    reused = True
                    rc = 0

            if reused:
                auc, acc, rmse = metrics
                print(f"[RESUME] auc={auc:.6f}, acc={acc:.6f}, rmse={rmse:.6f}")

            else:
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

                if metrics is not None:
                    auc, acc, rmse = metrics
                    print(f"\n[OK] auc={auc:.6f}, acc={acc:.6f}, rmse={rmse:.6f}, time={seconds:.1f}s")
                else:
                    auc = acc = rmse = None
                    print(f"\n[WARN] Metrics not parsed. returncode={rc}, time={seconds:.1f}s")
                    print(f"       log: {log_path}")

            rows.append({
                "dataset": args.dataset,
                "seed": seed,
                "backbone": backbone,
                "config": config,
                "model_name": model_name,
                "auc": auc,
                "acc": acc,
                "rmse": rmse,
                "returncode": rc,
                "seconds": seconds,
                "run_tag": run_tag,
                "stdout_file": str(log_path),
                "cmd": quote_cmd(cmd),
            })

            per_seed_path, summary_path, summary = write_progress(rows, out_dir)

            if rc != 0 and args.stop_on_fail:
                print("[STOP] returncode != 0 and --stop-on-fail enabled.")
                print(f"Per-seed results: {per_seed_path}")
                print(f"Summary results : {summary_path}")
                return

    per_seed_path, summary_path, summary = write_progress(rows, out_dir)

    print("\n" + "=" * 100)
    print(f"Per-seed results saved to:\n{per_seed_path}")
    print(f"Mean/std results saved to:\n{summary_path}")

    if not summary.empty:
        print("\n=== Summary ===")
        print(summary.to_string(index=False))

        print("\n=== Best per backbone ===")
        print(summary.groupby("backbone", group_keys=False).head(1).to_string(index=False))

    else:
        print("\n[WARN] No successful results to summarize.")

    print("=" * 100)


if __name__ == "__main__":
    main()
