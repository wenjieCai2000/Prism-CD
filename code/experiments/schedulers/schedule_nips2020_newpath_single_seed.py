"""
schedule_nips2020_newpath_single_seed.py

Goal:
  Single-seed pilot scheduler for NIPs2020 full-new-path experiments.

Routes:
  A = safe full new path
      item semantic
      + student stat_prior using sem_mlp
      + pair-gap logit_penalty
      + smooth_l1 pair_loss
      + item_adapter node_loss

  B = stronger student new path
      item semantic
      + count-aware student residual + sem_mlp stat_prior
      + pair-gap logit_penalty
      + smooth_l1 pair_loss
      + item_adapter node_loss

Default:
  dataset = NIPs2020
  seed = 2024
  backbones = ncd kancd
  routes = A B

Placement:
  Alignment/schedulers/schedule_nips2020_newpath_single_seed.py

Example:
  python schedulers/schedule_nips2020_newpath_single_seed.py ^
    --dataset NIPs2020 ^
    --seed 2024 ^
    --gpu cuda ^
    --epoch 20 ^
    --routes A B

If Route B is not supported by your current code:
  python schedulers/schedule_nips2020_newpath_single_seed.py ^
    --routes A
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


def common_args(args, model_name, run_tag):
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
        "--seed", str(args.seed),
        "--run-tag", run_tag,
    ]

    if args.early_stop:
        out.append("--early-stop")

    if args.silence_child:
        out.append("--silence")

    return out


def base_item_flags():
    return [
        "--use-item-sem", "true",
        "--use-item-emb-sem", "true",
        "--use-item-disc-sem", "true",
        "--item-alpha-init", "0.01",
        "--item-alpha-trainable", "false",
        "--item-disc-alpha-init", "0.05",
        "--item-disc-alpha-trainable", "false",
    ]


def pair_logit_flags(beta, args):
    return [
        "--use-pair-gap", "true",
        "--pair-gap-mode", "logit_penalty",
        "--pair-gap-feature-mode", args.pair_gap_feature_mode,
        "--pair-gap-score-source", args.pair_gap_score_source,
        "--pair-gap-score-activation", "sigmoid",
        "--pair-gap-beta-init", str(beta),
        "--pair-gap-beta-trainable", "false",
        "--pair-gap-zero-init", str(args.pair_gap_zero_init).lower(),
    ]


def pair_loss_flags(lambda_pair):
    return [
        "--use-pair-loss", "true",
        "--pair-loss-type", "smooth_l1",
        "--pair-loss-target-transform", "batch_minmax",
        "--lambda-pair", str(lambda_pair),
        "--pair-loss-warmup-epoch", "3",
        "--pair-loss-ramp-epoch", "3",
    ]


def item_node_flags(lambda_node):
    return [
        "--use-node-loss", "true",
        "--node-loss-mode", "item_adapter",
        "--use-item-node-loss", "true",
        "--use-stu-node-loss", "false",
        "--lambda-node", str(lambda_node),
        "--node-loss-warmup-epoch", "3",
        "--node-loss-ramp-epoch", "3",
    ]


def route_a_flags(beta, lambda_pair, lambda_node, stat_w, args):
    """
    Route A:
      safe full new path.
    """
    return [
        *base_item_flags(),

        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "stat_prior",
        "--stu-stat-source", "sem_mlp",
        "--stu-stat-fusion", "count_sqrt",
        "--stu-stat-w-max", str(stat_w),

        *pair_logit_flags(beta, args),
        *pair_loss_flags(lambda_pair),
        *item_node_flags(lambda_node),
    ]


def route_b_flags(beta, lambda_pair, lambda_node, stat_w, emb_count_w, args):
    """
    Route B:
      stronger student new path.

    Requires code support:
      --student-sem-inject-mode emb_count_residual_plus_stat_prior
      --stu-emb-count-w-max
    """
    return [
        *base_item_flags(),

        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "emb_count_residual_plus_stat_prior",
        "--stu-alpha-init", "0.5",
        "--stu-alpha-trainable", "true",
        "--stu-emb-count-w-max", str(emb_count_w),

        "--stu-stat-source", "sem_mlp",
        "--stu-stat-fusion", "count_sqrt",
        "--stu-stat-w-max", str(stat_w),

        *pair_logit_flags(beta, args),
        *pair_loss_flags(lambda_pair),
        *item_node_flags(lambda_node),
    ]


def model_name_for(backbone):
    if backbone == "ncd":
        return "sem", "NCD"
    if backbone == "kancd":
        return "kancd_sem", "KaNCD"
    raise ValueError(f"Unsupported backbone: {backbone}")


def make_jobs(args):
    jobs = []

    for backbone in args.backbones:
        model_name, backbone_label = model_name_for(backbone)

        if "A" in args.routes:
            for beta in args.route_a_betas:
                cfg = f"FULL_NEW_A_B{tag_float(beta)}_SW{tag_float(args.route_a_stat_w)}"
                extra = route_a_flags(
                    beta=beta,
                    lambda_pair=args.lambda_pair,
                    lambda_node=args.lambda_node,
                    stat_w=args.route_a_stat_w,
                    args=args,
                )
                jobs.append({
                    "backbone": backbone_label,
                    "model_name": model_name,
                    "config": cfg,
                    "extra_args": extra,
                    "route": "A",
                    "beta": beta,
                    "stat_w": args.route_a_stat_w,
                    "emb_count_w": None,
                    "lambda_pair": args.lambda_pair,
                    "lambda_node": args.lambda_node,
                })

        if "B" in args.routes:
            for beta in args.route_b_betas:
                for emb_count_w in args.route_b_emb_count_w:
                    cfg = (
                        f"FULL_NEW_B_COUNTRES"
                        f"_B{tag_float(beta)}"
                        f"_SW{tag_float(args.route_b_stat_w)}"
                        f"_EW{tag_float(emb_count_w)}"
                    )
                    extra = route_b_flags(
                        beta=beta,
                        lambda_pair=args.lambda_pair,
                        lambda_node=args.lambda_node,
                        stat_w=args.route_b_stat_w,
                        emb_count_w=emb_count_w,
                        args=args,
                    )
                    jobs.append({
                        "backbone": backbone_label,
                        "model_name": model_name,
                        "config": cfg,
                        "extra_args": extra,
                        "route": "B",
                        "beta": beta,
                        "stat_w": args.route_b_stat_w,
                        "emb_count_w": emb_count_w,
                        "lambda_pair": args.lambda_pair,
                        "lambda_node": args.lambda_node,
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


def add_reference_deltas(df, args):
    if df.empty:
        return df

    out = df.copy()

    ref_base = {
        "NCD": args.ref_ncd_base_auc,
        "KaNCD": args.ref_kancd_base_auc,
    }

    ref_item = {
        "NCD": args.ref_ncd_item_auc,
        "KaNCD": args.ref_kancd_item_auc,
    }

    ref_legacy = {
        "NCD": args.ref_ncd_legacy_auc,
        "KaNCD": args.ref_kancd_legacy_auc,
    }

    out["delta_auc_vs_ref_base"] = None
    out["delta_auc_vs_ref_item"] = None
    out["delta_auc_vs_ref_legacy"] = None
    out["hit_base"] = False
    out["hit_item"] = False
    out["hit_legacy"] = False

    for i, row in out.iterrows():
        bb = row["backbone"]
        auc = row["auc"]

        if pd.notna(auc):
            if ref_base.get(bb) is not None:
                d = float(auc) - float(ref_base[bb])
                out.loc[i, "delta_auc_vs_ref_base"] = d
                out.loc[i, "hit_base"] = d > 0

            if ref_item.get(bb) is not None:
                d = float(auc) - float(ref_item[bb])
                out.loc[i, "delta_auc_vs_ref_item"] = d
                out.loc[i, "hit_item"] = d > 0

            if ref_legacy.get(bb) is not None:
                d = float(auc) - float(ref_legacy[bb])
                out.loc[i, "delta_auc_vs_ref_legacy"] = d
                out.loc[i, "hit_legacy"] = d > 0

    return out


def write_results(rows, out_dir, args):
    df = pd.DataFrame(rows)
    df = add_reference_deltas(df, args)

    path = out_dir / "single_seed_results.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")

    if not df.empty:
        rank = df.sort_values(
            ["backbone", "auc", "rmse"],
            ascending=[True, False, True]
        )
        rank_path = out_dir / "single_seed_ranked.csv"
        rank.to_csv(rank_path, index=False, encoding="utf-8-sig")
    else:
        rank_path = out_dir / "single_seed_ranked.csv"

    return path, rank_path, df


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--dataset", default="NIPs2020")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--backbones", nargs="+", choices=["ncd", "kancd"], default=["ncd", "kancd"])
    p.add_argument("--routes", nargs="+", choices=["A", "B"], default=["A", "B"])

    # Route A grid.
    p.add_argument("--route-a-betas", nargs="+", type=float, default=[0.001, 0.003, 0.005])
    p.add_argument("--route-a-stat-w", type=float, default=0.30)

    # Route B grid.
    p.add_argument("--route-b-betas", nargs="+", type=float, default=[0.003, 0.005])
    p.add_argument("--route-b-stat-w", type=float, default=0.30)
    p.add_argument("--route-b-emb-count-w", nargs="+", type=float, default=[1.0, 2.0])

    # Shared full-new-path settings.
    p.add_argument("--lambda-pair", type=float, default=0.0003)
    p.add_argument("--lambda-node", type=float, default=0.0003)
    p.add_argument(
        "--pair-gap-feature-mode",
        choices=["legacy", "safe", "safe_error"],
        default="safe"
    )
    p.add_argument(
        "--pair-gap-score-source",
        choices=["mlp", "heuristic"],
        default="mlp"
    )
    p.add_argument("--pair-gap-zero-init", default=True, type=str2bool)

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

    # References from your current NIPs2020 single results.
    p.add_argument("--ref-ncd-base-auc", type=float, default=0.7916116666666667)
    p.add_argument("--ref-ncd-item-auc", type=float, default=0.7896673333333334)
    p.add_argument("--ref-ncd-legacy-auc", type=float, default=0.8299280000000001)

    p.add_argument("--ref-kancd-base-auc", type=float, default=0.7891213333333335)
    p.add_argument("--ref-kancd-item-auc", type=float, default=0.7894236666666666)
    p.add_argument("--ref-kancd-legacy-auc", type=float, default=0.827729)

    args = p.parse_args()

    script_path = Path(__file__).resolve()
    scheduler_dir = script_path.parent
    project_root = scheduler_dir.parent

    main_path = Path(args.main).resolve() if args.main else project_root / "main_new.py"

    if not main_path.exists():
        raise FileNotFoundError(f"Cannot find main script: {main_path}")

    ts = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())

    if args.out_dir is None:
        out_dir = scheduler_dir / f"nips2020_newpath_single_seed_{ts}"
    else:
        out_dir = Path(args.out_dir).resolve()

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    jobs = make_jobs(args)

    print("=" * 100)
    print(f"Project root       : {project_root}")
    print(f"Main script        : {main_path}")
    print(f"Output dir         : {out_dir}")
    print(f"Dataset            : {args.dataset}")
    print(f"Seed               : {args.seed}")
    print(f"Backbones          : {args.backbones}")
    print(f"Routes             : {args.routes}")
    print(f"Total jobs         : {len(jobs)}")
    print(f"Pair feature mode  : {args.pair_gap_feature_mode}")
    print(f"Pair score source  : {args.pair_gap_score_source}")
    print(f"Zero init pair gap : {args.pair_gap_zero_init}")
    print("=" * 100)

    rows = []

    for idx, job in enumerate(jobs, start=1):
        backbone = job["backbone"]
        model_name = job["model_name"]
        config = job["config"]

        run_tag = f"{args.dataset}_{backbone}_{config}_seed{args.seed}".replace("/", "_")
        log_path = logs_dir / f"{run_tag}.out.txt"

        cmd = [
            args.python,
            str(main_path),
            *common_args(args, model_name, run_tag),
            *job["extra_args"],
        ]

        print("\n" + "-" * 100)
        print(f"[{idx}/{len(jobs)}] backbone={backbone}, route={job['route']}, config={config}")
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
            "seed": args.seed,
            "backbone": backbone,
            "model_name": model_name,
            "route": job["route"],
            "config": config,
            "auc": auc,
            "acc": acc,
            "rmse": rmse,
            "returncode": rc,
            "seconds": seconds,
            "run_tag": run_tag,
            "stdout_file": str(log_path),
            "cmd": quote_cmd(cmd),

            "beta": job["beta"],
            "stat_w": job["stat_w"],
            "emb_count_w": job["emb_count_w"],
            "lambda_pair": job["lambda_pair"],
            "lambda_node": job["lambda_node"],
            "pair_gap_feature_mode": args.pair_gap_feature_mode,
            "pair_gap_score_source": args.pair_gap_score_source,
            "pair_gap_zero_init": args.pair_gap_zero_init,
        })

        result_path, rank_path, df = write_results(rows, out_dir, args)

        if rc != 0 and args.stop_on_fail:
            print("[STOP] returncode != 0 and --stop-on-fail enabled.")
            print(f"Results: {result_path}")
            return

    result_path, rank_path, df = write_results(rows, out_dir, args)

    print("\n" + "=" * 100)
    print(f"Results saved to:\n{result_path}")
    print(f"Ranked results saved to:\n{rank_path}")

    if not df.empty:
        show_cols = [
            "backbone",
            "route",
            "config",
            "auc",
            "acc",
            "rmse",
            "delta_auc_vs_ref_base",
            "delta_auc_vs_ref_item",
            "delta_auc_vs_ref_legacy",
            "hit_legacy",
            "returncode",
        ]

        print("\n=== Ranked results ===")
        ranked = df.sort_values(["backbone", "auc", "rmse"], ascending=[True, False, True])
        print(ranked[show_cols].to_string(index=False))

    print("=" * 100)


if __name__ == "__main__":
    main()
