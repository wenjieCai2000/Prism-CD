"""
Next-round 2x2 ablation scheduler on TWO backbones: NCD and KaNCD.

Recommended placement:
    Alignment/schedulers/schedule_next_2x2_multibackbone.py

Purpose:
    Clean 2x2 ablation on both backbones, with item semantic fixed as the base semantic enhancement.

For each backbone:
    1. ITEM_ONLY:
       student stat prior OFF, pair-gap OFF

    2. ITEM_PLUS_PG:
       student stat prior OFF, pair-gap ON

    3. STAT_SEMMLP_COUNT_0p1:
       student stat prior ON, pair-gap OFF

    4. STAT_SEMMLP_PLUS_PG:
       student stat prior ON, pair-gap ON

Optional context:
    BASE backbone can also be included with --include-base true.

Backbone mapping:
    NCD:
        BASE model-name = def
        SEM model-name  = sem

    KaNCD:
        BASE model-name = kancd
        SEM model-name  = kancd_sem

Example:
    python schedulers/schedule_next_2x2_multibackbone.py --dataset SHNU --seeds 2024 2025 2026 --epoch 20 --gpu cuda

Smoke test:
    python schedulers/schedule_next_2x2_multibackbone.py --dataset SHNU --seeds 2024 --epoch 1 --gpu cuda

Dry run:
    python schedulers/schedule_next_2x2_multibackbone.py --dataset SHNU --dry-run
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


METRIC_PATTERN = re.compile(
    r"on test data:\s*auc:\s*([0-9.]+),\s*accuracy:\s*([0-9.]+),\s*rmse:\s*([0-9.]+)",
    re.IGNORECASE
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


def fmt_float_tag(x):
    s = f"{float(x):.6f}".rstrip("0").rstrip(".")
    if s.startswith("0."):
        return s.replace("0.", "").replace(".", "")
    return s.replace(".", "p")


def quote_cmd(cmd):
    return " ".join(shlex.quote(str(x)) for x in cmd)


def parse_metrics(text):
    matches = METRIC_PATTERN.findall(text or "")
    if not matches:
        return None
    auc, acc, rmse = matches[-1]
    return float(auc), float(acc), float(rmse)


def build_common_args(args, model_name):
    common = [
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
        common.append("--early-stop")

    if args.silence_child:
        common.append("--silence")

    return common


def item_only_args():
    """
    Factor A: student stat prior OFF.
    Factor B: pair-gap OFF.
    Item semantic is fixed ON.
    """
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


def item_plus_pg_args(beta):
    """
    Factor A: student stat prior OFF.
    Factor B: pair-gap ON.
    This is the critical missing cell from the previous round.
    """
    return [
        "--use-stu-sem", "false",

        "--use-item-sem", "true",
        "--use-item-emb-sem", "true",
        "--use-item-disc-sem", "true",
        "--item-alpha-init", "0.01",
        "--item-alpha-trainable", "false",
        "--item-disc-alpha-init", "0.05",
        "--item-disc-alpha-trainable", "false",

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


def stat_only_args():
    """
    Factor A: student stat prior ON.
    Factor B: pair-gap OFF.
    This reproduces the sem_mlp stat-prior base from the previous round.
    """
    return [
        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "stat_prior",
        "--stu-stat-source", "sem_mlp",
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


def stat_plus_pg_args(beta):
    """
    Factor A: student stat prior ON.
    Factor B: pair-gap ON.
    This reproduces the previous failed combination, now on both backbones.
    """
    return [
        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "stat_prior",
        "--stu-stat-source", "sem_mlp",
        "--stu-stat-fusion", "count_sqrt",
        "--stu-stat-w-max", "0.10",

        "--use-item-sem", "true",
        "--use-item-emb-sem", "true",
        "--use-item-disc-sem", "true",
        "--item-alpha-init", "0.01",
        "--item-alpha-trainable", "false",
        "--item-disc-alpha-init", "0.05",
        "--item-disc-alpha-trainable", "false",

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
    """
    Returns rows:
        backbone, config, model_name, extra_args
    """
    jobs = []
    beta_tag = fmt_float_tag(args.beta)

    if "ncd" in args.backbones:
        if args.include_base:
            jobs.append(("NCD", "BASE", "def", []))

        jobs.extend([
            ("NCD", "ITEM_ONLY", "sem", item_only_args()),
            ("NCD", f"ITEM_PLUS_PG_B{beta_tag}", "sem", item_plus_pg_args(args.beta)),
            ("NCD", "STAT_SEMMLP_COUNT_0p1", "sem", stat_only_args()),
            ("NCD", f"STAT_SEMMLP_PLUS_PG_B{beta_tag}", "sem", stat_plus_pg_args(args.beta)),
        ])

    if "kancd" in args.backbones:
        if args.include_base:
            jobs.append(("KaNCD", "BASE", "kancd", []))

        jobs.extend([
            ("KaNCD", "ITEM_ONLY", "kancd_sem", item_only_args()),
            ("KaNCD", f"ITEM_PLUS_PG_B{beta_tag}", "kancd_sem", item_plus_pg_args(args.beta)),
            ("KaNCD", "STAT_SEMMLP_COUNT_0p1", "kancd_sem", stat_only_args()),
            ("KaNCD", f"STAT_SEMMLP_PLUS_PG_B{beta_tag}", "kancd_sem", stat_plus_pg_args(args.beta)),
        ])

    return jobs


def run_one_stream(cmd, stdout_path, cwd, dry_run=False, stream_output=True):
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

    with open(stdout_path, "wb") as f:
        while True:
            chunk = proc.stdout.read(1)
            if not chunk:
                break

            chunks.append(chunk)
            f.write(chunk)
            f.flush()

            if stream_output:
                try:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                except Exception:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()

    returncode = proc.wait()
    text = b"".join(chunks).decode("utf-8", errors="replace")
    return returncode, text


def summarize(per_seed_df):
    ok = per_seed_df[
        (per_seed_df["returncode"] == 0)
        & per_seed_df["auc"].notna()
        & per_seed_df["acc"].notna()
        & per_seed_df["rmse"].notna()
    ].copy()

    if ok.empty:
        return pd.DataFrame(columns=[
            "backbone", "config", "auc_mean", "auc_std",
            "acc_mean", "acc_std", "rmse_mean", "rmse_std", "n"
        ])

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
        )
    )

    for col in ["auc_std", "acc_std", "rmse_std"]:
        summary[col] = summary[col].fillna(0.0)

    summary = summary.sort_values(
        by=["backbone", "auc_mean", "rmse_mean"],
        ascending=[True, False, True]
    ).reset_index(drop=True)

    return summary


def add_delta_columns(summary_df):
    """
    Add deltas vs ITEM_ONLY and, if included, vs BASE within each backbone.
    """
    if summary_df.empty:
        return summary_df

    out = summary_df.copy()
    out["delta_auc_vs_item"] = np.nan
    out["delta_acc_vs_item"] = np.nan
    out["delta_rmse_vs_item"] = np.nan
    out["delta_auc_vs_base"] = np.nan
    out["delta_acc_vs_base"] = np.nan
    out["delta_rmse_vs_base"] = np.nan

    for backbone in out["backbone"].unique():
        mask = out["backbone"] == backbone

        item = out[mask & (out["config"] == "ITEM_ONLY")]
        if not item.empty:
            i_auc = float(item.iloc[0]["auc_mean"])
            i_acc = float(item.iloc[0]["acc_mean"])
            i_rmse = float(item.iloc[0]["rmse_mean"])

            out.loc[mask, "delta_auc_vs_item"] = out.loc[mask, "auc_mean"] - i_auc
            out.loc[mask, "delta_acc_vs_item"] = out.loc[mask, "acc_mean"] - i_acc
            out.loc[mask, "delta_rmse_vs_item"] = out.loc[mask, "rmse_mean"] - i_rmse

        base = out[mask & (out["config"] == "BASE")]
        if not base.empty:
            b_auc = float(base.iloc[0]["auc_mean"])
            b_acc = float(base.iloc[0]["acc_mean"])
            b_rmse = float(base.iloc[0]["rmse_mean"])

            out.loc[mask, "delta_auc_vs_base"] = out.loc[mask, "auc_mean"] - b_auc
            out.loc[mask, "delta_acc_vs_base"] = out.loc[mask, "acc_mean"] - b_acc
            out.loc[mask, "delta_rmse_vs_base"] = out.loc[mask, "rmse_mean"] - b_rmse

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="SHNU", type=str)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026])
    parser.add_argument("--backbones", nargs="+", choices=["ncd", "kancd"], default=["ncd", "kancd"])

    # This round fixes beta instead of sweeping it.
    parser.add_argument("--beta", default=0.005, type=float)

    # Optional context baseline.
    parser.add_argument("--include-base", default=True, type=str2bool)

    parser.add_argument("--epoch", default=20, type=int)
    parser.add_argument("--learning-rate", default=1e-3, type=float)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--gpu", default="cuda", type=str)
    parser.add_argument("--early-stop", default=True, type=str2bool)
    parser.add_argument("--patience", default=3, type=int)
    parser.add_argument("--min-delta", default=1e-4, type=float)
    parser.add_argument("--monitor", default="auc", choices=["auc", "accuracy", "rmse"], type=str)

    parser.add_argument("--student-sem-file", default="student_semantics.jsonl", type=str)
    parser.add_argument("--question-sem-file", default="question_semantics.jsonl", type=str)

    parser.add_argument("--python", default=sys.executable, type=str)
    parser.add_argument("--main", default=None, type=str)
    parser.add_argument("--out-dir", default=None, type=str)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")
    parser.add_argument("--stream-output", default=True, type=str2bool)
    parser.add_argument("--silence-child", action="store_true")

    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    scheduler_dir = script_path.parent
    project_root = scheduler_dir.parent

    main_path = Path(args.main).resolve() if args.main else project_root / "main_new.py"
    if not main_path.exists():
        raise FileNotFoundError(f"Cannot find main_new.py: {main_path}")

    timestamp = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    out_dir = Path(args.out_dir).resolve() if args.out_dir else scheduler_dir / f"next_2x2_multibackbone_round_{timestamp}"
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
    print(f"Beta         : {args.beta}")
    print(f"Include base : {args.include_base}")
    print(f"Jobs/configs : {len(jobs)}")
    print(f"Stream output: {args.stream_output}")
    print("=" * 100)

    rows = []
    total = len(jobs) * len(args.seeds)
    job_idx = 0

    for backbone, config, model_name, extra_args in jobs:
        for seed in args.seeds:
            job_idx += 1

            run_tag = f"{backbone}_{config}_seed{seed}".replace("/", "_")
            cmd = [
                args.python,
                str(main_path),
                *build_common_args(args, model_name=model_name),
                "--seed", str(seed),
                "--run-tag", run_tag,
                *extra_args,
            ]

            out_file = logs_dir / f"{run_tag}.out.txt"

            print("\n" + "-" * 100)
            print(f"[{job_idx}/{total}] backbone={backbone}, config={config}, seed={seed}")
            print(quote_cmd(cmd))
            print(f"[LOG] {out_file}")
            print("-" * 100)

            start = time.time()
            returncode, output_text = run_one_stream(
                cmd=cmd,
                stdout_path=out_file,
                cwd=project_root,
                dry_run=args.dry_run,
                stream_output=args.stream_output,
            )
            elapsed = time.time() - start

            metrics = parse_metrics(output_text)
            auc = acc = rmse = None

            if metrics is not None:
                auc, acc, rmse = metrics
                print(
                    f"\n[OK] backbone={backbone}, config={config}, seed={seed}, "
                    f"auc={auc:.6f}, acc={acc:.6f}, rmse={rmse:.6f}, time={elapsed:.1f}s"
                )
            else:
                print(f"\n[WARN] Metrics not parsed. returncode={returncode}, time={elapsed:.1f}s")
                print(f"       log: {out_file}")

            rows.append({
                "backbone": backbone,
                "config": config,
                "model_name": model_name,
                "seed": seed,
                "auc": auc,
                "acc": acc,
                "rmse": rmse,
                "returncode": returncode,
                "seconds": elapsed,
                "run_tag": run_tag,
                "cmd": quote_cmd(cmd),
                "stdout_file": str(out_file),
            })

            per_seed_df = pd.DataFrame(rows)
            per_seed_path = out_dir / "per_seed_results.csv"
            per_seed_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

            summary_df = add_delta_columns(summarize(per_seed_df))
            summary_path = out_dir / "mean_std_results.csv"
            summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

            if returncode != 0 and args.stop_on_fail:
                print("[STOP] returncode != 0 and --stop-on-fail enabled.")
                print(f"Per-seed results: {per_seed_path}")
                print(f"Summary results : {summary_path}")
                return

    per_seed_df = pd.DataFrame(rows)
    per_seed_path = out_dir / "per_seed_results.csv"
    per_seed_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    summary_df = add_delta_columns(summarize(per_seed_df))
    summary_path = out_dir / "mean_std_results.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100)
    print(f"Per-seed results saved to:\n{per_seed_path}")
    print(f"\nMean/std results saved to:\n{summary_path}")

    if not summary_df.empty:
        print("\n=== Ranking by backbone, AUC mean desc, RMSE mean asc ===")
        print(summary_df.to_string(index=False))
    else:
        print("\n[WARN] No successful results to summarize.")

    print("=" * 100)


if __name__ == "__main__":
    main()
