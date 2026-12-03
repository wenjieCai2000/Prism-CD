"""
Multi-backbone scheduler for semantic method generalization.

Recommended placement:
    Alignment/schedulers/schedule_semantic_multibackbone.py

Purpose:
    Run the same semantic strategy on multiple backbones:
        - NCD backbone:     --model-name def
        - NCD-SEM-NEW:      --model-name sem
        - KaNCD backbone:   --model-name kancd
        - KaNCD-SEM-NEW:    --model-name kancd_sem

Outputs:
    schedulers/semantic_multibackbone_round_<timestamp>/
        per_seed_results.csv
        mean_std_results.csv
        logs/

Example:
    python schedulers/schedule_semantic_multibackbone.py --dataset SHNU --seeds 2024 2025 2026 --suite core

Smoke test:
    python schedulers/schedule_semantic_multibackbone.py --dataset SHNU --seeds 2024 --epoch 1 --suite smoke
"""

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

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


def sem_item_only_args():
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
        "--use-node-loss", "false",
        "--use-pair-loss", "false",
    ]


def sem_stat_prior_args():
    return [
        "--use-item-sem", "true",
        "--use-item-emb-sem", "true",
        "--use-item-disc-sem", "true",
        "--item-alpha-init", "0.01",
        "--item-alpha-trainable", "false",
        "--item-disc-alpha-init", "0.05",
        "--item-disc-alpha-trainable", "false",

        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "stat_prior",
        "--stu-stat-source", "sem_mlp",
        "--stu-stat-fusion", "count_sqrt",
        "--stu-stat-w-max", "0.10",

        "--use-pair-gap", "false",
        "--use-node-loss", "false",
        "--use-pair-loss", "false",
    ]


def sem_pair_gap_logit_args(beta):
    return [
        "--use-item-sem", "true",
        "--use-item-emb-sem", "true",
        "--use-item-disc-sem", "true",
        "--item-alpha-init", "0.01",
        "--item-alpha-trainable", "false",
        "--item-disc-alpha-init", "0.05",
        "--item-disc-alpha-trainable", "false",

        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "stat_prior",
        "--stu-stat-source", "sem_mlp",
        "--stu-stat-fusion", "count_sqrt",
        "--stu-stat-w-max", "0.10",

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


def sem_pair_gap_with_pair_loss_args(beta, lambda_pair):
    cfg = sem_pair_gap_logit_args(beta)
    cfg = remove_arg_pair(cfg, "--use-pair-loss")
    cfg += [
        "--use-pair-loss", "true",
        "--pair-loss-type", "smooth_l1",
        "--pair-loss-target-transform", "batch_minmax",
        "--lambda-pair", str(lambda_pair),
        "--pair-loss-warmup-epoch", "3",
        "--pair-loss-ramp-epoch", "3",
    ]
    return cfg


def sem_item_node_args(lambda_node):
    cfg = sem_stat_prior_args()
    cfg = remove_arg_pair(cfg, "--use-node-loss")
    cfg += [
        "--use-node-loss", "true",
        "--node-loss-mode", "item_adapter",
        "--use-item-node-loss", "true",
        "--use-stu-node-loss", "false",
        "--lambda-node", str(lambda_node),
        "--node-loss-warmup-epoch", "3",
        "--node-loss-ramp-epoch", "3",
    ]
    return cfg


def remove_arg_pair(args_list, key):
    out = []
    i = 0
    while i < len(args_list):
        if args_list[i] == key:
            i += 2
            continue
        out.append(args_list[i])
        i += 1
    return out


def make_jobs(args):
    """
    Return list of:
        (backbone, config_name, model_name, extra_args)
    """
    jobs = []

    backbones = args.backbones
    beta = args.beta
    lambda_pair = args.lambda_pair
    lambda_node = args.lambda_node

    if "ncd" in backbones:
        jobs.append(("NCD", "BASE", "def", []))

        if args.suite in {"smoke", "core", "all"}:
            jobs.append(("NCD", "ITEM_ONLY", "sem", sem_item_only_args()))
            jobs.append(("NCD", "STAT_SEMMLP_COUNT_0p1", "sem", sem_stat_prior_args()))
            jobs.append((f"NCD", f"PG_LOGIT_SAFE_SIG_B{fmt_float_tag(beta)}_NOLOSS", "sem", sem_pair_gap_logit_args(beta)))

        if args.suite in {"all"}:
            jobs.append(("NCD", f"PAIRLOSS_SMOOTHL1_B{fmt_float_tag(beta)}_L{fmt_float_tag(lambda_pair)}", "sem",
                         sem_pair_gap_with_pair_loss_args(beta, lambda_pair)))
            jobs.append(("NCD", f"ITEMNODE_L{fmt_float_tag(lambda_node)}", "sem",
                         sem_item_node_args(lambda_node)))

    if "kancd" in backbones:
        jobs.append(("KaNCD", "BASE", "kancd", []))

        if args.suite in {"smoke", "core", "all"}:
            jobs.append(("KaNCD", "ITEM_ONLY", "kancd_sem", sem_item_only_args()))
            jobs.append(("KaNCD", "STAT_SEMMLP_COUNT_0p1", "kancd_sem", sem_stat_prior_args()))
            jobs.append(("KaNCD", f"PG_LOGIT_SAFE_SIG_B{fmt_float_tag(beta)}_NOLOSS", "kancd_sem", sem_pair_gap_logit_args(beta)))

        if args.suite in {"all"}:
            jobs.append(("KaNCD", f"PAIRLOSS_SMOOTHL1_B{fmt_float_tag(beta)}_L{fmt_float_tag(lambda_pair)}", "kancd_sem",
                         sem_pair_gap_with_pair_loss_args(beta, lambda_pair)))
            jobs.append(("KaNCD", f"ITEMNODE_L{fmt_float_tag(lambda_node)}", "kancd_sem",
                         sem_item_node_args(lambda_node)))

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
            "backbone", "config", "auc_mean", "auc_std", "acc_mean", "acc_std",
            "rmse_mean", "rmse_std", "n"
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
    Add delta vs BASE within each backbone.
    """
    if summary_df.empty:
        return summary_df

    out = summary_df.copy()
    out["delta_auc_vs_base"] = None
    out["delta_acc_vs_base"] = None
    out["delta_rmse_vs_base"] = None

    for backbone in out["backbone"].unique():
        mask = out["backbone"] == backbone
        base = out[mask & (out["config"] == "BASE")]
        if base.empty:
            continue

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
    parser.add_argument("--suite", choices=["smoke", "core", "all"], default="core")

    parser.add_argument("--beta", default=0.005, type=float)
    parser.add_argument("--lambda-pair", default=0.0003, type=float)
    parser.add_argument("--lambda-node", default=0.0003, type=float)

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
    out_dir = Path(args.out_dir).resolve() if args.out_dir else scheduler_dir / f"semantic_multibackbone_round_{timestamp}"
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
    print(f"Suite        : {args.suite}")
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
