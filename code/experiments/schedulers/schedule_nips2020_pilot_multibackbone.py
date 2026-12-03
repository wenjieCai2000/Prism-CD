"""
schedule_nips2020_pilot_multibackbone.py

Goal:
  NIPs2020 pilot experiment on TWO backbones:
    - NCD      base model-name=def, semantic model-name=sem
    - KaNCD    base model-name=kancd, semantic model-name=kancd_sem

Pilot suite:
  2 backbones x 7 configs x 3 seeds = 42 runs by default

Configs:
  BASE
  ITEM_ONLY
  ITEM_STUSTAT
  FULL_MAIN_PATH_B001
  FULL_SAFE_SMOOTHL1
  FULL_SAFE_RANK
  FULL_LEGACY_DISC

Recommended smoke:
  python schedulers/schedule_nips2020_pilot_multibackbone.py ^
    --seeds 2024 ^
    --epoch 1 ^
    --gpu cuda ^
    --main main_new.py

Recommended pilot:
  python schedulers/schedule_nips2020_pilot_multibackbone.py ^
    --seeds 2024 2025 2026 ^
    --epoch 20 ^
    --gpu cuda ^
    --main main_new.py

If your current entrypoint is mainV2.py:
  python schedulers/schedule_nips2020_pilot_multibackbone.py ^
    --main mainV2.py ^
    --gpu cuda

Resume behavior:
  If --resume true, an already completed run_tag log with parsed metrics will be reused.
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


def model_name_for(backbone, use_semantic_model):
    if backbone == "ncd":
        return "sem" if use_semantic_model else "def"
    if backbone == "kancd":
        return "kancd_sem" if use_semantic_model else "kancd"
    raise ValueError(f"Unsupported backbone: {backbone}")


def backbone_label(backbone):
    if backbone == "ncd":
        return "NCD"
    if backbone == "kancd":
        return "KaNCD"
    raise ValueError(f"Unsupported backbone: {backbone}")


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


def no_item_flags():
    return [
        "--use-item-sem", "false",
        "--use-item-emb-sem", "false",
        "--use-item-disc-sem", "false",
    ]


def stu_stat_flags(args):
    return [
        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "stat_prior",
        "--stu-stat-source", "kc_mastery",
        "--stu-stat-fusion", "count_sqrt",
        "--stu-stat-w-max", str(args.stu_stat_w_max),
    ]


def no_stu_flags():
    return ["--use-stu-sem", "false"]


def no_pair_no_aux_flags():
    return [
        "--use-pair-gap", "false",
        "--use-pair-loss", "false",
        "--use-node-loss", "false",
    ]


def pair_main_flags(args):
    return [
        "--use-pair-gap", "true",
        "--pair-gap-mode", "logit_penalty",
        "--pair-gap-feature-mode", args.pair_gap_feature_mode,
        "--pair-gap-score-activation", args.pair_gap_score_activation,
        "--pair-gap-beta-init", str(args.pair_gap_beta),
        "--pair-gap-beta-trainable", "false",
        "--pair-gap-zero-init", "true",
    ]


def maybe_pair_gap_score_source_flags(args):
    if not args.pass_pair_gap_score_source:
        return []
    if args.pair_gap_score_source == "mlp":
        return []
    return ["--pair-gap-score-source", args.pair_gap_score_source]


def no_aux_flags():
    return [
        "--use-pair-loss", "false",
        "--use-node-loss", "false",
    ]


def pair_smoothl1_flags(args):
    return [
        "--use-pair-loss", "true",
        "--pair-loss-type", "smooth_l1",
        "--pair-loss-target-transform", args.pair_loss_target_transform,
        "--lambda-pair", str(args.lambda_pair),
        "--pair-loss-warmup-epoch", str(args.pair_loss_warmup_epoch),
        "--pair-loss-ramp-epoch", str(args.pair_loss_ramp_epoch),
    ]


def pair_rank_flags(args):
    return [
        "--use-pair-loss", "true",
        "--pair-loss-type", "rank",
        "--pair-loss-target-transform", args.pair_loss_target_transform,
        "--lambda-pair", str(args.lambda_pair),
        "--pair-loss-warmup-epoch", str(args.pair_loss_warmup_epoch),
        "--pair-loss-ramp-epoch", str(args.pair_loss_ramp_epoch),
    ]


def item_node_flags(args):
    return [
        "--use-node-loss", "true",
        "--node-loss-mode", "item_adapter",
        "--use-item-node-loss", "true",
        "--use-stu-node-loss", "false",
        "--lambda-node", str(args.lambda_node),
        "--node-loss-warmup-epoch", str(args.node_loss_warmup_epoch),
        "--node-loss-ramp-epoch", str(args.node_loss_ramp_epoch),
    ]


def legacy_full_flags(args):
    return [
        *item_flags(args),

        # Old student embedding injection path.
        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "emb",
        "--student-sem-fusion", "residual",
        "--stu-alpha-init", str(args.legacy_stu_alpha),
        "--stu-alpha-trainable", "true",

        # Old pair-gap discrimination path.
        "--use-pair-gap", "true",
        "--pair-gap-mode", "disc",
        "--pair-gap-alpha-init", str(args.legacy_pair_gap_alpha),
        "--pair-gap-alpha-trainable", "true",

        # Old strong auxiliary losses.
        "--use-pair-loss", "true",
        "--pair-loss-type", "mse",
        "--lambda-pair", str(args.legacy_lambda_pair),
        "--use-node-loss", "true",
        "--node-loss-mode", "legacy",
        "--lambda-node", str(args.legacy_lambda_node),
    ]


def config_extra_args(config, args):
    if config == "BASE":
        return []

    if config == "ITEM_ONLY":
        return [
            *item_flags(args),
            *no_stu_flags(),
            *no_pair_no_aux_flags(),
        ]

    if config == "ITEM_STUSTAT":
        return [
            *item_flags(args),
            *stu_stat_flags(args),
            *no_pair_no_aux_flags(),
        ]

    if config == "FULL_MAIN_PATH_B001":
        return [
            *item_flags(args),
            *stu_stat_flags(args),
            *pair_main_flags(args),
            *maybe_pair_gap_score_source_flags(args),
            *no_aux_flags(),
        ]

    if config == "FULL_SAFE_SMOOTHL1":
        return [
            *item_flags(args),
            *stu_stat_flags(args),
            *pair_main_flags(args),
            *maybe_pair_gap_score_source_flags(args),
            *pair_smoothl1_flags(args),
            *item_node_flags(args),
        ]

    if config == "FULL_SAFE_RANK":
        return [
            *item_flags(args),
            *stu_stat_flags(args),
            *pair_main_flags(args),
            *maybe_pair_gap_score_source_flags(args),
            *pair_rank_flags(args),
            *item_node_flags(args),
        ]

    if config == "FULL_LEGACY_DISC":
        return legacy_full_flags(args)

    raise ValueError(f"Unsupported config: {config}")


def make_jobs(args):
    jobs = []
    for bb in args.backbones:
        for cfg in args.configs:
            use_semantic_model = cfg != "BASE"
            model_name = model_name_for(bb, use_semantic_model)
            jobs.append((backbone_label(bb), bb, cfg, model_name, config_extra_args(cfg, args)))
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
        return pd.DataFrame(columns=[
            "backbone", "config", "auc_mean", "auc_std", "acc_mean", "acc_std",
            "rmse_mean", "rmse_std", "n", "seconds_mean",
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
            seconds_mean=("seconds", "mean"),
        )
    )

    for col in ["auc_std", "acc_std", "rmse_std"]:
        s[col] = s[col].fillna(0.0)

    s = s.sort_values(["backbone", "auc_mean", "rmse_mean"], ascending=[True, False, True])
    return s.reset_index(drop=True)


def add_internal_deltas(summary):
    if summary.empty:
        return summary

    out = summary.copy()
    out["delta_auc_vs_base"] = np.nan
    out["delta_auc_vs_item_only"] = np.nan
    out["delta_auc_vs_item_stustat"] = np.nan
    out["delta_auc_vs_full_main"] = np.nan
    out["target_hit_vs_base"] = False
    out["target_hit_vs_item_only"] = False

    for backbone in out["backbone"].unique():
        mask = out["backbone"] == backbone
        sub = out[mask].set_index("config")

        base_auc = sub.loc["BASE", "auc_mean"] if "BASE" in sub.index else np.nan
        item_auc = sub.loc["ITEM_ONLY", "auc_mean"] if "ITEM_ONLY" in sub.index else np.nan
        item_stu_auc = sub.loc["ITEM_STUSTAT", "auc_mean"] if "ITEM_STUSTAT" in sub.index else np.nan
        full_main_auc = sub.loc["FULL_MAIN_PATH_B001", "auc_mean"] if "FULL_MAIN_PATH_B001" in sub.index else np.nan

        if not pd.isna(base_auc):
            out.loc[mask, "delta_auc_vs_base"] = out.loc[mask, "auc_mean"] - float(base_auc)

        if not pd.isna(item_auc):
            out.loc[mask, "delta_auc_vs_item_only"] = out.loc[mask, "auc_mean"] - float(item_auc)

        if not pd.isna(item_stu_auc):
            out.loc[mask, "delta_auc_vs_item_stustat"] = out.loc[mask, "auc_mean"] - float(item_stu_auc)

        if not pd.isna(full_main_auc):
            out.loc[mask, "delta_auc_vs_full_main"] = out.loc[mask, "auc_mean"] - float(full_main_auc)

    return out


def add_reference_deltas(summary, args):
    if summary.empty:
        return summary

    out = summary.copy()

    if "delta_auc_vs_ref_base" not in out.columns:
        out["delta_auc_vs_ref_base"] = np.nan
    if "delta_auc_vs_ref_item" not in out.columns:
        out["delta_auc_vs_ref_item"] = np.nan

    ref_base = {
        "KaNCD": args.ref_kancd_base_auc,
        "NCD": args.ref_ncd_base_auc,
    }
    ref_item = {
        "KaNCD": args.ref_kancd_item_auc,
        "NCD": args.ref_ncd_item_auc,
    }

    for backbone in out["backbone"].unique():
        mask = out["backbone"] == backbone

        if backbone in ref_base and ref_base[backbone] is not None:
            out.loc[mask, "delta_auc_vs_ref_base"] = out.loc[mask, "auc_mean"] - float(ref_base[backbone])

        if backbone in ref_item and ref_item[backbone] is not None:
            out.loc[mask, "delta_auc_vs_ref_item"] = out.loc[mask, "auc_mean"] - float(ref_item[backbone])

    if "delta_auc_vs_base" in out.columns:
        out["target_hit_vs_base"] = out["delta_auc_vs_base"] >= args.target_auc_gain
    if "delta_auc_vs_item_only" in out.columns:
        out["target_hit_vs_item_only"] = out["delta_auc_vs_item_only"] >= 0.0

    return out


def write_progress(rows, out_dir, args):
    per_seed = pd.DataFrame(rows)
    per_seed_path = out_dir / "per_seed_results.csv"
    per_seed.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    summary = summarize(per_seed)
    summary = add_internal_deltas(summary)
    summary = add_reference_deltas(summary, args)

    summary_path = out_dir / "mean_std_results.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    return per_seed_path, summary_path, summary


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--dataset", default="NIPs2020")
    p.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026])
    p.add_argument("--backbones", nargs="+", choices=["ncd", "kancd"], default=["ncd", "kancd"])
    p.add_argument(
        "--configs",
        nargs="+",
        choices=[
            "BASE",
            "ITEM_ONLY",
            "ITEM_STUSTAT",
            "FULL_MAIN_PATH_B001",
            "FULL_SAFE_SMOOTHL1",
            "FULL_SAFE_RANK",
            "FULL_LEGACY_DISC",
        ],
        default=[
            "BASE",
            "ITEM_ONLY",
            "ITEM_STUSTAT",
            "FULL_MAIN_PATH_B001",
            "FULL_SAFE_SMOOTHL1",
            "FULL_SAFE_RANK",
            "FULL_LEGACY_DISC",
        ],
    )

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

    # Safe semantic defaults.
    p.add_argument("--item-alpha", type=float, default=0.01)
    p.add_argument("--item-disc-alpha", type=float, default=0.05)
    p.add_argument("--stu-stat-w-max", type=float, default=0.10)

    # Pair-gap defaults for FULL_MAIN_PATH_B001 and safe full.
    p.add_argument("--pair-gap-beta", type=float, default=0.001)
    p.add_argument("--pair-gap-feature-mode", default="safe")
    p.add_argument("--pair-gap-score-activation", default="sigmoid")
    p.add_argument("--pair-gap-score-source", choices=["mlp", "heuristic"], default="heuristic")
    p.add_argument("--pass-pair-gap-score-source", default=True, type=str2bool)

    # Pair loss.
    p.add_argument("--lambda-pair", type=float, default=0.0001)
    p.add_argument("--pair-loss-target-transform", default="batch_minmax")
    p.add_argument("--pair-loss-warmup-epoch", type=int, default=3)
    p.add_argument("--pair-loss-ramp-epoch", type=int, default=3)

    # Node loss.
    p.add_argument("--lambda-node", type=float, default=0.0001)
    p.add_argument("--node-loss-warmup-epoch", type=int, default=5)
    p.add_argument("--node-loss-ramp-epoch", type=int, default=3)

    # Legacy full controls.
    p.add_argument("--legacy-stu-alpha", type=float, default=0.5)
    p.add_argument("--legacy-pair-gap-alpha", type=float, default=0.7)
    p.add_argument("--legacy-lambda-pair", type=float, default=0.10)
    p.add_argument("--legacy-lambda-node", type=float, default=0.05)

    # Runtime controls.
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--main", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stop-on-fail", action="store_true")
    p.add_argument("--stream-output", default=True, type=str2bool)
    p.add_argument("--silence-child", action="store_true")
    p.add_argument("--resume", default=True, type=str2bool)

    # Optional external references. For NIPs2020 these are usually unknown,
    # so defaults are None and internal deltas are preferred.
    p.add_argument("--ref-kancd-base-auc", type=float, default=None)
    p.add_argument("--ref-kancd-item-auc", type=float, default=None)
    p.add_argument("--ref-ncd-base-auc", type=float, default=None)
    p.add_argument("--ref-ncd-item-auc", type=float, default=None)

    p.add_argument("--target-auc-gain", type=float, default=0.0)

    args = p.parse_args()

    script_path = Path(__file__).resolve()
    scheduler_dir = script_path.parent
    project_root = scheduler_dir.parent

    if args.main:
        main_path = Path(args.main)
        if not main_path.is_absolute():
            main_path = project_root / main_path
        main_path = main_path.resolve()
    else:
        # Keep the same style as the uploaded scheduler.
        main_path = project_root / "main_new.py"

    if not main_path.exists():
        raise FileNotFoundError(
            f"Cannot find main script: {main_path}. "
            f"Pass --main mainV2.py or --main main_new.py explicitly."
        )

    ts = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    out_dir = Path(args.out_dir).resolve() if args.out_dir else scheduler_dir / f"nips2020_pilot_{ts}"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    jobs = make_jobs(args)
    total = len(jobs) * len(args.seeds)

    print("=" * 100)
    print(f"Project root       : {project_root}")
    print(f"Main script        : {main_path}")
    print(f"Output dir         : {out_dir}")
    print(f"Dataset            : {args.dataset}")
    print(f"Backbones          : {args.backbones}")
    print(f"Configs            : {args.configs}")
    print(f"Seeds              : {args.seeds}")
    print(f"Total jobs         : {total}")
    print(f"Pair beta          : {args.pair_gap_beta}")
    print(f"Pair score source  : {args.pair_gap_score_source}")
    print(f"Target AUC gain    : {args.target_auc_gain}")
    print("=" * 100)

    rows = []
    idx = 0

    for backbone, bb_key, cfg_name, model_name, extra_args in jobs:
        for seed in args.seeds:
            idx += 1
            run_tag = f"{args.dataset}_{backbone}_{cfg_name}_seed{seed}".replace("/", "_")
            log_path = logs_dir / f"{run_tag}.out.txt"

            reused = False
            metrics = None
            rc = None
            seconds = None

            if args.resume:
                completed = find_completed_log(logs_dir, run_tag)
                if completed is not None:
                    _, text, metrics = completed
                    rc = 0
                    reused = True
                    seconds = 0.0

            cmd = [
                args.python,
                str(main_path),
                *common_args(args, model_name),
                "--seed", str(seed),
                "--run-tag", run_tag,
                *extra_args,
            ]

            print("\n" + "-" * 100)
            print(f"[{idx}/{total}] backbone={backbone}, config={cfg_name}, seed={seed}")
            print(quote_cmd(cmd))
            print(f"[LOG] {log_path}")
            print("-" * 100)

            if reused:
                auc, acc, rmse = metrics
                print(f"[RESUME] reused existing metrics: auc={auc:.6f}, acc={acc:.6f}, rmse={rmse:.6f}")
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

                if metrics:
                    auc, acc, rmse = metrics
                    print(f"\n[OK] auc={auc:.6f}, acc={acc:.6f}, rmse={rmse:.6f}, time={seconds:.1f}s")
                else:
                    auc = acc = rmse = None
                    print(f"\n[WARN] Metrics not parsed. returncode={rc}, time={seconds:.1f}s")
                    print(f"       log: {log_path}")

            row = {
                "dataset": args.dataset,
                "backbone": backbone,
                "config": cfg_name,
                "model_name": model_name,
                "seed": seed,
                "auc": auc,
                "acc": acc,
                "rmse": rmse,
                "returncode": rc,
                "seconds": seconds,
                "run_tag": run_tag,
                "cmd": quote_cmd(cmd),
                "stdout_file": str(log_path),

                # key config metadata
                "item_alpha": args.item_alpha if cfg_name != "BASE" else None,
                "item_disc_alpha": args.item_disc_alpha if cfg_name != "BASE" else None,
                "stu_stat_w_max": args.stu_stat_w_max if cfg_name in {
                    "ITEM_STUSTAT", "FULL_MAIN_PATH_B001", "FULL_SAFE_SMOOTHL1", "FULL_SAFE_RANK"
                } else None,
                "pair_gap_beta": args.pair_gap_beta if cfg_name in {
                    "FULL_MAIN_PATH_B001", "FULL_SAFE_SMOOTHL1", "FULL_SAFE_RANK"
                } else None,
                "pair_gap_score_source": args.pair_gap_score_source if cfg_name in {
                    "FULL_MAIN_PATH_B001", "FULL_SAFE_SMOOTHL1", "FULL_SAFE_RANK"
                } else None,
                "lambda_pair": args.lambda_pair if cfg_name in {
                    "FULL_SAFE_SMOOTHL1", "FULL_SAFE_RANK"
                } else None,
                "lambda_node": args.lambda_node if cfg_name in {
                    "FULL_SAFE_SMOOTHL1", "FULL_SAFE_RANK"
                } else None,
            }
            rows.append(row)

            per_seed_path, summary_path, summary = write_progress(rows, out_dir, args)

            if rc != 0 and args.stop_on_fail:
                print("[STOP] returncode != 0 and --stop-on-fail enabled.")
                print(f"Per-seed results: {per_seed_path}")
                print(f"Summary results : {summary_path}")
                return

    per_seed_path, summary_path, summary = write_progress(rows, out_dir, args)

    print("\n" + "=" * 100)
    print(f"Per-seed results saved to:\n{per_seed_path}")
    print(f"\nMean/std results saved to:\n{summary_path}")

    if not summary.empty:
        print("\n=== Top results by backbone ===")
        print(summary.groupby("backbone", group_keys=False).head(10).to_string(index=False))

        full_main_hits = summary[
            (summary["config"] == "FULL_MAIN_PATH_B001")
            & (summary["delta_auc_vs_item_only"] > 0)
        ]
        if not full_main_hits.empty:
            print("\n=== FULL_MAIN_PATH_B001 beats ITEM_ONLY ===")
            print(full_main_hits.to_string(index=False))
        else:
            print("\n[INFO] FULL_MAIN_PATH_B001 did not beat ITEM_ONLY, or ITEM_ONLY is missing.")

        base_hits = summary[summary["target_hit_vs_base"] == True]
        if not base_hits.empty:
            print("\n=== Target hits vs internal BASE ===")
            print(base_hits.to_string(index=False))
    else:
        print("\n[WARN] No successful results to summarize.")

    print("=" * 100)


if __name__ == "__main__":
    main()
