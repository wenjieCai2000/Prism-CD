"""
schedule_fullmodule_grid_multibackbone.py

Goal:
  Large but controllable grid search on TWO backbones:
    - NCD-SEM-NEW      model-name=sem
    - KaNCD-SEM-NEW    model-name=kancd_sem

This scheduler focuses on "use all modules":
  item semantic
  + student_kc_mastery stat prior
  + pair-gap logit penalty
  + pair_loss
  + node_loss

It does NOT rerun BASE by default. Instead it writes reference deltas using prior results.

Default suite:
  balanced

Suites:
  compact:
    small sanity grid, good for first smoke on 3 seeds

  balanced:
    recommended first real grid

  full:
    larger grid; use only when compact/balanced show promise

Placement:
  Alignment/schedulers/schedule_fullmodule_grid_multibackbone.py

Recommended smoke:
  python schedulers/schedule_fullmodule_grid_multibackbone.py ^
    --dataset SHNU ^
    --suite compact ^
    --seeds 2024 ^
    --epoch 1 ^
    --gpu cuda

Recommended first real run:
  python schedulers/schedule_fullmodule_grid_multibackbone.py ^
    --dataset SHNU ^
    --suite balanced ^
    --seeds 2024 2025 2026 ^
    --epoch 20 ^
    --gpu cuda

If heuristic is not supported in your current model/main_new:
  python schedulers/schedule_fullmodule_grid_multibackbone.py ^
    --dataset SHNU ^
    --suite balanced ^
    --pair-gap-score-sources mlp ^
    --seeds 2024 2025 2026 ^
    --epoch 20 ^
    --gpu cuda

Resume behavior:
  If --resume true, an already completed run_tag log with parsed metrics will be reused.
"""

import argparse
import itertools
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


def get_grid(args):
    """
    Returns a dict of lists.
    All generated configs use all modules:
      item semantic ON
      student kc_mastery prior ON
      pair-gap ON
      pair_loss ON
      node_loss ON
    """
    if args.suite == "compact":
        return {
            "stat_w": [0.03, 0.05, 0.10],
            "beta": [0.001, 0.003],
            "score_source": args.pair_gap_score_sources,
            "lambda_pair": [0.0001],
            "lambda_node": [0.0001],
            "item_alpha": [0.01],
            "item_disc_alpha": [0.05],
            "pair_loss_type": ["smooth_l1"],
            "pair_target": ["batch_minmax"],
            "node_mode": ["item_adapter"],
            "pair_feature": ["safe"],
            "pair_activation": ["sigmoid"],
        }

    if args.suite == "balanced":
        return {
            "stat_w": [0.03, 0.05, 0.07, 0.10],
            "beta": [0.001, 0.003, 0.005],
            "score_source": args.pair_gap_score_sources,
            "lambda_pair": [0.0001, 0.0003],
            "lambda_node": [0.0001, 0.0003],
            "item_alpha": [0.005, 0.01],
            "item_disc_alpha": [0.03, 0.05],
            "pair_loss_type": ["smooth_l1"],
            "pair_target": ["batch_minmax"],
            "node_mode": ["item_adapter"],
            "pair_feature": ["safe"],
            "pair_activation": ["sigmoid"],
        }

    if args.suite == "full":
        return {
            "stat_w": [0.02, 0.03, 0.05, 0.07, 0.10],
            "beta": [0.0005, 0.001, 0.003, 0.005],
            "score_source": args.pair_gap_score_sources,
            "lambda_pair": [0.00005, 0.0001, 0.0003],
            "lambda_node": [0.00005, 0.0001, 0.0003],
            "item_alpha": [0.003, 0.005, 0.01],
            "item_disc_alpha": [0.01, 0.03, 0.05],
            "pair_loss_type": ["smooth_l1", "rank"],
            "pair_target": ["batch_minmax"],
            "node_mode": ["item_adapter"],
            "pair_feature": ["safe", "safe_error"],
            "pair_activation": ["sigmoid"],
        }

    raise ValueError(f"Unsupported suite: {args.suite}")


def config_name(g):
    """
    Keep name short enough for Windows paths.
    """
    parts = [
        f"ALL",
        f"W{tag_float(g['stat_w'])}",
        f"B{tag_float(g['beta'])}",
        f"SRC{str(g['score_source']).upper()}",
        f"LP{tag_float(g['lambda_pair'])}",
        f"LN{tag_float(g['lambda_node'])}",
        f"IA{tag_float(g['item_alpha'])}",
        f"ID{tag_float(g['item_disc_alpha'])}",
    ]

    if g["pair_loss_type"] != "smooth_l1":
        parts.append(f"PL{g['pair_loss_type'].upper()}")

    if g["pair_feature"] != "safe":
        parts.append(f"F{g['pair_feature'].upper()}")

    return "_".join(parts)


def full_module_args(g, args):
    """
    Use all modules:
      item semantic ON
      student kc_mastery stat prior ON
      pair-gap ON
      pair_loss ON
      node_loss ON

    NOTE:
      pair_gap_score_source=mlp is the implicit default in old model code.
      For heuristic, pass --pair-gap-score-source heuristic.
    """
    out = [
        # item semantics
        "--use-item-sem", "true",
        "--use-item-emb-sem", "true",
        "--use-item-disc-sem", "true",
        "--item-alpha-init", str(g["item_alpha"]),
        "--item-alpha-trainable", "false",
        "--item-disc-alpha-init", str(g["item_disc_alpha"]),
        "--item-disc-alpha-trainable", "false",

        # student kc mastery stat prior
        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "stat_prior",
        "--stu-stat-source", "kc_mastery",
        "--stu-stat-fusion", "count_sqrt",
        "--stu-stat-w-max", str(g["stat_w"]),

        # pair gap
        "--use-pair-gap", "true",
        "--pair-gap-mode", args.pair_gap_mode,
        "--pair-gap-feature-mode", g["pair_feature"],
        "--pair-gap-score-activation", g["pair_activation"],
        "--pair-gap-beta-init", str(g["beta"]),
        "--pair-gap-beta-trainable", "false",
        "--pair-gap-zero-init", "true",

        # pair loss
        "--use-pair-loss", "true",
        "--pair-loss-type", g["pair_loss_type"],
        "--pair-loss-target-transform", g["pair_target"],
        "--lambda-pair", str(g["lambda_pair"]),
        "--pair-loss-warmup-epoch", str(args.pair_loss_warmup_epoch),
        "--pair-loss-ramp-epoch", str(args.pair_loss_ramp_epoch),

        # node loss
        "--use-node-loss", "true",
        "--node-loss-mode", g["node_mode"],
        "--use-item-node-loss", "true",
        "--use-stu-node-loss", "false",
        "--lambda-node", str(g["lambda_node"]),
        "--node-loss-warmup-epoch", str(args.node_loss_warmup_epoch),
        "--node-loss-ramp-epoch", str(args.node_loss_ramp_epoch),
    ]

    if g["score_source"] != "mlp" and args.pass_pair_gap_score_source:
        out.extend(["--pair-gap-score-source", str(g["score_source"])])

    return out


def make_grid_configs(args):
    grid = get_grid(args)
    keys = list(grid.keys())
    configs = []

    for values in itertools.product(*(grid[k] for k in keys)):
        g = dict(zip(keys, values))
        configs.append((config_name(g), g))

    # Optional cap for quick experiments.
    if args.max_configs is not None and args.max_configs > 0:
        configs = configs[: args.max_configs]

    return configs


def make_jobs(args):
    jobs = []
    configs = make_grid_configs(args)

    for bb in args.backbones:
        if bb == "ncd":
            backbone = "NCD"
            model_name = "sem"
        elif bb == "kancd":
            backbone = "KaNCD"
            model_name = "kancd_sem"
        else:
            raise ValueError(f"Unsupported backbone: {bb}")

        for cfg_name, g in configs:
            jobs.append((backbone, cfg_name, model_name, full_module_args(g, args), g))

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
            seconds_mean=("seconds", "mean"),
        )
    )

    for col in ["auc_std", "acc_std", "rmse_std"]:
        s[col] = s[col].fillna(0.0)

    s = s.sort_values(["backbone", "auc_mean", "rmse_mean"], ascending=[True, False, True])
    return s.reset_index(drop=True)


def add_reference_deltas(summary, args):
    if summary.empty:
        return summary

    out = summary.copy()
    out["delta_auc_vs_ref_base"] = np.nan
    out["delta_auc_vs_ref_item"] = np.nan
    out["target_hit_vs_base"] = False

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
            b = float(ref_base[backbone])
            out.loc[mask, "delta_auc_vs_ref_base"] = out.loc[mask, "auc_mean"] - b
            out.loc[mask, "target_hit_vs_base"] = out.loc[mask, "delta_auc_vs_ref_base"] >= args.target_auc_gain

        if backbone in ref_item and ref_item[backbone] is not None:
            i = float(ref_item[backbone])
            out.loc[mask, "delta_auc_vs_ref_item"] = out.loc[mask, "auc_mean"] - i

    return out


def write_progress(rows, out_dir, args):
    per_seed = pd.DataFrame(rows)
    per_seed_path = out_dir / "per_seed_results.csv"
    per_seed.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    summary = add_reference_deltas(summarize(per_seed), args)
    summary_path = out_dir / "mean_std_results.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    return per_seed_path, summary_path, summary


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--dataset", default="SHNU")
    p.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026])
    p.add_argument("--backbones", nargs="+", choices=["ncd", "kancd"], default=["ncd", "kancd"])

    p.add_argument("--suite", choices=["compact", "balanced", "full"], default="compact")
    p.add_argument("--max-configs", type=int, default=None, help="Optional cap on configs per backbone.")

    # Pair gap controls.
    p.add_argument("--pair-gap-mode", choices=["logit_penalty", "both"], default="logit_penalty")
    p.add_argument("--pair-gap-score-sources", nargs="+", choices=["mlp", "heuristic"], default=["heuristic"])
    p.add_argument("--pass-pair-gap-score-source", default=True, type=str2bool)

    # Warmup/ramp for auxiliary losses.
    p.add_argument("--pair-loss-warmup-epoch", type=int, default=3)
    p.add_argument("--pair-loss-ramp-epoch", type=int, default=3)
    p.add_argument("--node-loss-warmup-epoch", type=int, default=3)
    p.add_argument("--node-loss-ramp-epoch", type=int, default=3)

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

    # Prior references from your previous SHNU results.
    p.add_argument("--ref-kancd-base-auc", type=float, default=0.7452546666666667)
    p.add_argument("--ref-kancd-item-auc", type=float, default=0.748779)
    p.add_argument("--ref-ncd-base-auc", type=float, default=0.747916)
    p.add_argument("--ref-ncd-item-auc", type=float, default=0.7448896666666668)

    # Target gain: 2% to 2.5% absolute AUC gain means 0.02 to 0.025.
    # Change to 0.015 etc if you mean relative percent.
    p.add_argument("--target-auc-gain", type=float, default=0.02)

    args = p.parse_args()

    script_path = Path(__file__).resolve()
    scheduler_dir = script_path.parent
    project_root = scheduler_dir.parent

    main_path = Path(args.main).resolve() if args.main else project_root / "main_new.py"
    if not main_path.exists():
        raise FileNotFoundError(f"Cannot find main_new.py: {main_path}")

    ts = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    out_dir = Path(args.out_dir).resolve() if args.out_dir else scheduler_dir / f"fullmodule_grid_{args.suite}_{ts}"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    jobs = make_jobs(args)
    config_count_per_backbone = len(make_grid_configs(args))

    print("=" * 100)
    print(f"Project root       : {project_root}")
    print(f"Main script        : {main_path}")
    print(f"Output dir         : {out_dir}")
    print(f"Dataset            : {args.dataset}")
    print(f"Backbones          : {args.backbones}")
    print(f"Seeds              : {args.seeds}")
    print(f"Suite              : {args.suite}")
    print(f"Configs/backbone   : {config_count_per_backbone}")
    print(f"Total jobs         : {len(jobs) * len(args.seeds)}")
    print(f"Pair score sources : {args.pair_gap_score_sources}")
    print(f"Target AUC gain    : {args.target_auc_gain}")
    print("=" * 100)

    rows = []
    total = len(jobs) * len(args.seeds)
    idx = 0

    for backbone, cfg_name, model_name, extra_args, g in jobs:
        for seed in args.seeds:
            idx += 1
            run_tag = f"{backbone}_{cfg_name}_seed{seed}".replace("/", "_")
            log_path = logs_dir / f"{run_tag}.out.txt"

            reused = False
            if args.resume:
                completed = find_completed_log(logs_dir, run_tag)
                if completed is not None:
                    _, text, metrics = completed
                    rc = 0
                    reused = True
                    seconds = 0.0
                else:
                    metrics = None
            else:
                metrics = None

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

                # grid metadata
                "stat_w": g.get("stat_w"),
                "beta": g.get("beta"),
                "score_source": g.get("score_source"),
                "lambda_pair": g.get("lambda_pair"),
                "lambda_node": g.get("lambda_node"),
                "item_alpha": g.get("item_alpha"),
                "item_disc_alpha": g.get("item_disc_alpha"),
                "pair_loss_type": g.get("pair_loss_type"),
                "pair_target": g.get("pair_target"),
                "node_mode": g.get("node_mode"),
                "pair_feature": g.get("pair_feature"),
                "pair_activation": g.get("pair_activation"),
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
        print("\n=== Top results ===")
        print(summary.groupby("backbone", group_keys=False).head(10).to_string(index=False))

        hits = summary[summary["target_hit_vs_base"] == True]
        if not hits.empty:
            print("\n=== Target hits ===")
            print(hits.to_string(index=False))
        else:
            print("\n[INFO] No config reached target_auc_gain vs reference base.")
    else:
        print("\n[WARN] No successful results to summarize.")

    print("=" * 100)


if __name__ == "__main__":
    main()
