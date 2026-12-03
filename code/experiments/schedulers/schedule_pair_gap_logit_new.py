"""
Scheduler for KaNCD-SEM-NEW pair-gap logit-penalty experiments.

Recommended placement:
    Alignment/schedulers/schedule_pair_gap_logit_new.py

Assumed project structure:
    Alignment/
        main_new.py
        model_KaNCD_sem_new.py
        schedulers/
            schedule_pair_gap_logit_new.py

Outputs:
    schedulers/pair_gap_logit_round_<timestamp>/
        per_seed_results.csv
        mean_std_results.csv
        logs/
            <config>_seed<seed>.out.txt
            <config>_seed<seed>.err.txt

Example:
    python schedulers/schedule_pair_gap_logit_new.py --dataset SHNU --seeds 2024 2025 2026 --epoch 20 --gpu cuda

Dry run:
    python schedulers/schedule_pair_gap_logit_new.py --dataset SHNU --dry-run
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
    """
    0.005 -> 0005
    0.01  -> 001
    0.1   -> 01
    """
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


def build_common_args(args):
    common = [
        "--model-name", "kancd_sem",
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

    return common


def base_k1_item_only():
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


def base_stat_semmlp_count_no_gap():
    """
    Safer stat prior when semantic KC vocab may not equal Q-matrix concept_cnt.
    Uses sem_mlp to map student semantic latent to knowledge_n.
    """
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


def pair_gap_logit_no_loss(beta):
    """
    Most recommended first-round new design:
      K1 item semantics
      + student stat prior via sem_mlp/count_sqrt
      + pair-level gap penalty
      + safe gap features
      + sigmoid bounded gap_score
      + zero-init
      + no pair_loss/node_loss
    """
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


def pair_gap_logit_with_pair_loss(beta, lambda_pair):
    """
    Second-round candidate. Use only after no-loss logit penalty is stable.
    """
    cfg = pair_gap_logit_no_loss(beta)
    # Remove false pair loss flag pair and append enabled pair loss controls.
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


def pair_gap_logit_with_item_node(beta, lambda_node):
    """
    Third-round candidate. Use only after pair-gap no-loss is stable.
    """
    cfg = pair_gap_logit_no_loss(beta)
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


def make_experiments(args):
    experiments = []

    # Always include baselines.
    experiments.append(("K1_ITEM_ONLY", base_k1_item_only()))
    experiments.append(("STAT_SEMMLP_COUNT_0p1", base_stat_semmlp_count_no_gap()))

    if args.suite in {"minimal", "beta", "all"}:
        betas = args.betas
        for beta in betas:
            tag = fmt_float_tag(beta)
            experiments.append((f"PG_LOGIT_SAFE_SIG_B{tag}_NOLOSS", pair_gap_logit_no_loss(beta)))

    if args.suite in {"pair_loss", "all"}:
        for beta in args.pair_loss_betas:
            btag = fmt_float_tag(beta)
            for lam in args.lambda_pairs:
                ltag = fmt_float_tag(lam)
                experiments.append((
                    f"PG_LOGIT_SAFE_SIG_B{btag}_PL_SMOOTHL1_L{ltag}",
                    pair_gap_logit_with_pair_loss(beta, lam)
                ))

    if args.suite in {"node", "all"}:
        for beta in args.node_betas:
            btag = fmt_float_tag(beta)
            for lam in args.lambda_nodes:
                ltag = fmt_float_tag(lam)
                experiments.append((
                    f"PG_LOGIT_SAFE_SIG_B{btag}_ITEMNODE_L{ltag}",
                    pair_gap_logit_with_item_node(beta, lam)
                ))

    return experiments


def run_one(cmd, stdout_path, stderr_path, cwd, dry_run=False):
    if dry_run:
        print("[DRY-RUN]", quote_cmd(cmd))
        return 0, "", ""

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")

    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    stdout_path.write_text(proc.stdout or "", encoding="utf-8")
    stderr_path.write_text(proc.stderr or "", encoding="utf-8")

    return proc.returncode, proc.stdout or "", proc.stderr or ""


def summarize(per_seed_df):
    ok = per_seed_df[
        (per_seed_df["returncode"] == 0)
        & per_seed_df["auc"].notna()
        & per_seed_df["acc"].notna()
        & per_seed_df["rmse"].notna()
    ].copy()

    if ok.empty:
        return pd.DataFrame(columns=[
            "config", "auc_mean", "auc_std", "acc_mean", "acc_std",
            "rmse_mean", "rmse_std", "n"
        ])

    summary = (
        ok.groupby("config", as_index=False)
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
        by=["auc_mean", "rmse_mean"],
        ascending=[False, True]
    ).reset_index(drop=True)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="SHNU", type=str)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026])
    parser.add_argument("--suite", default="beta", choices=["minimal", "beta", "pair_loss", "node", "all"])
    parser.add_argument("--betas", nargs="+", type=float, default=[0.001, 0.003, 0.005, 0.01, 0.03])
    parser.add_argument("--pair-loss-betas", nargs="+", type=float, default=[0.005])
    parser.add_argument("--node-betas", nargs="+", type=float, default=[0.005])
    parser.add_argument("--lambda-pairs", nargs="+", type=float, default=[0.0001, 0.0003, 0.001])
    parser.add_argument("--lambda-nodes", nargs="+", type=float, default=[0.0001, 0.0003, 0.001])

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
    parser.add_argument("--main", default=None, type=str, help="Path to main_new.py. Defaults to ../main_new.py relative to this script.")
    parser.add_argument("--out-dir", default=None, type=str)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")

    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    scheduler_dir = script_path.parent
    project_root = scheduler_dir.parent

    main_path = Path(args.main).resolve() if args.main else project_root / "main_new.py"
    if not main_path.exists():
        raise FileNotFoundError(f"Cannot find main_new.py: {main_path}")

    timestamp = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    out_dir = Path(args.out_dir).resolve() if args.out_dir else scheduler_dir / f"pair_gap_logit_round_{timestamp}"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    experiments = make_experiments(args)
    common_args = build_common_args(args)

    print("=" * 100)
    print(f"Project root : {project_root}")
    print(f"Main script  : {main_path}")
    print(f"Output dir   : {out_dir}")
    print(f"Dataset      : {args.dataset}")
    print(f"Seeds        : {args.seeds}")
    print(f"Suite        : {args.suite}")
    print(f"Experiments  : {len(experiments)}")
    print("=" * 100)

    rows = []
    total_jobs = len(experiments) * len(args.seeds)
    job_idx = 0

    for config_name, config_args in experiments:
        for seed in args.seeds:
            job_idx += 1
            run_tag = f"{config_name}_seed{seed}"

            cmd = [
                args.python,
                str(main_path),
                *common_args,
                "--seed", str(seed),
                "--run-tag", run_tag,
                *config_args,
            ]

            out_file = logs_dir / f"{run_tag}.out.txt"
            err_file = logs_dir / f"{run_tag}.err.txt"

            print("\n" + "-" * 100)
            print(f"[{job_idx}/{total_jobs}] config={config_name}, seed={seed}")
            print(quote_cmd(cmd))

            returncode, stdout, stderr = run_one(
                cmd=cmd,
                stdout_path=out_file,
                stderr_path=err_file,
                cwd=project_root,
                dry_run=args.dry_run,
            )

            metrics = parse_metrics(stdout)
            auc = acc = rmse = None

            if metrics is not None:
                auc, acc, rmse = metrics
                print(f"[OK] auc={auc:.6f}, acc={acc:.6f}, rmse={rmse:.6f}")
            else:
                print(f"[WARN] Metrics not parsed. returncode={returncode}")
                print(f"       stdout: {out_file}")
                print(f"       stderr: {err_file}")

            rows.append({
                "config": config_name,
                "seed": seed,
                "auc": auc,
                "acc": acc,
                "rmse": rmse,
                "returncode": returncode,
                "run_tag": run_tag,
                "cmd": quote_cmd(cmd),
                "stdout_file": str(out_file),
                "stderr_file": str(err_file),
            })

            per_seed_df = pd.DataFrame(rows)
            per_seed_path = out_dir / "per_seed_results.csv"
            per_seed_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

            summary_df = summarize(per_seed_df)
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

    summary_df = summarize(per_seed_df)
    summary_path = out_dir / "mean_std_results.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100)
    print(f"Per-seed results saved to:\n{per_seed_path}")
    print(f"\nMean/std results saved to:\n{summary_path}")

    if not summary_df.empty:
        print("\n=== Ranking by AUC mean desc, RMSE mean asc ===")
        print(summary_df.to_string(index=False))
    else:
        print("\n[WARN] No successful results to summarize.")

    print("=" * 100)


if __name__ == "__main__":
    main()
