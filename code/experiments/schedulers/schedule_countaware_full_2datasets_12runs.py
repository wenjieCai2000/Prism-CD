"""
schedule_countaware_full_2datasets_12runs.py

Goal:
  Single-seed scheduler for count-aware full paths on TWO datasets and TWO backbones.

Datasets:
  - SHNU
  - NIPs2020

Backbones:
  - NCD      model-name=sem
  - KaNCD    model-name=kancd_sem

Configs per dataset/backbone:
  - FULL_COUNTRES_DISC_EW2
  - FULL_COUNTRES_DISC_EW4
  - FULL_COUNTGATE_DISC_EW4_GS05

Total default runs:
  2 datasets x 2 backbones x 3 configs = 12 runs

Important:
  This scheduler does NOT rerun FULL_OLD_LEGACY_DISC.
  It only runs count-aware residual/gate full paths.

Requires code support:
  --student-sem-inject-mode emb_count_residual
  --student-sem-inject-mode emb_count_gate
  --stu-emb-count-fusion
  --stu-emb-count-w-max

Recommended dry run:
  python schedulers/schedule_countaware_full_2datasets_12runs.py ^
    --datasets SHNU NIPs2020 ^
    --seed 2024 ^
    --epoch 20 ^
    --gpu cuda ^
    --dry-run

Recommended run:
  python schedulers/schedule_countaware_full_2datasets_12runs.py ^
    --datasets SHNU NIPs2020 ^
    --seed 2024 ^
    --epoch 20 ^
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

import pandas as pd


METRIC_RE = re.compile(
    r"on test data:\s*auc:\s*([0-9.]+),\s*accuracy:\s*([0-9.]+),\s*rmse:\s*([0-9.]+)",
    re.I,
)


DEFAULT_REFS = {
    # SHNU new semantic references from latest 3-seed summary.
    ("SHNU", "KaNCD"): {
        "base_auc": 0.7452546666666667,
        "item_auc": 0.748779,
        "old_full_auc": 0.91872,
    },
    ("SHNU", "NCD"): {
        "base_auc": 0.747916,
        "item_auc": 0.7448896666666668,
        "old_full_auc": 0.9103249999999999,
    },

    # NIPs2020 references from previous 3-seed / legacy summary.
    ("NIPs2020", "KaNCD"): {
        "base_auc": 0.7891213333333335,
        "item_auc": 0.7894236666666666,
        "old_full_auc": 0.827729,
    },
    ("NIPs2020", "NCD"): {
        "base_auc": 0.7916116666666667,
        "item_auc": 0.7896673333333334,
        "old_full_auc": 0.8299280000000001,
    },
}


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


def model_name_for(backbone):
    if backbone == "ncd":
        return "sem", "NCD"

    if backbone == "kancd":
        return "kancd_sem", "KaNCD"

    raise ValueError(f"Unsupported backbone: {backbone}")


def common_args(args, dataset, model_name, run_tag):
    out = [
        "--model-name", model_name,
        "--dataset", dataset,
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


def old_full_pair_aux_flags(args):
    return [
        "--use-pair-gap", "true",
        "--pair-gap-mode", "disc",
        "--pair-gap-feature-mode", args.pair_gap_feature_mode,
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


def full_countres_flags(args, emb_count_w):
    return [
        *item_flags(args),

        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "emb_count_residual",
        "--student-sem-fusion", "residual",
        "--stu-alpha-init", str(args.old_stu_alpha),
        "--stu-alpha-trainable", "true",
        "--stu-emb-count-fusion", args.stu_emb_count_fusion,
        "--stu-emb-count-w-max", str(emb_count_w),

        *old_full_pair_aux_flags(args),
    ]


def full_countgate_flags(args, emb_count_w, gate_scale):
    return [
        *item_flags(args),

        "--use-stu-sem", "true",
        "--student-sem-inject-mode", "emb_count_gate",
        "--student-sem-fusion", "gate",
        "--stu-gate-scale", str(gate_scale),
        "--stu-alpha-init", str(args.old_stu_alpha),
        "--stu-alpha-trainable", "true",
        "--stu-emb-count-fusion", args.stu_emb_count_fusion,
        "--stu-emb-count-w-max", str(emb_count_w),

        *old_full_pair_aux_flags(args),
    ]


def make_jobs(args):
    jobs = []

    for dataset in args.datasets:
        for backbone in args.backbones:
            model_name, backbone_label = model_name_for(backbone)

            if "residual" in args.modes:
                for ew in args.residual_emb_count_w_values:
                    config = f"FULL_COUNTRES_DISC_EW{tag_float(ew)}"
                    jobs.append({
                        "dataset": dataset,
                        "backbone": backbone_label,
                        "model_name": model_name,
                        "mode": "count_residual",
                        "config": config,
                        "extra_args": full_countres_flags(args, ew),
                        "emb_count_w": ew,
                        "gate_scale": None,
                    })

            if "gate" in args.modes:
                for ew in args.gate_emb_count_w_values:
                    for gs in args.gate_scale_values:
                        config = f"FULL_COUNTGATE_DISC_EW{tag_float(ew)}_GS{tag_float(gs)}"
                        jobs.append({
                            "dataset": dataset,
                            "backbone": backbone_label,
                            "model_name": model_name,
                            "mode": "count_gate",
                            "config": config,
                            "extra_args": full_countgate_flags(args, ew, gs),
                            "emb_count_w": ew,
                            "gate_scale": gs,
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


def add_reference_deltas(df):
    if df.empty:
        return df

    out = df.copy()
    out["delta_auc_vs_ref_base"] = None
    out["delta_auc_vs_ref_item"] = None
    out["delta_auc_vs_ref_old_full"] = None
    out["hit_base"] = False
    out["hit_item"] = False
    out["hit_old_full"] = False

    for i, row in out.iterrows():
        auc = row["auc"]

        if pd.isna(auc):
            continue

        ref = DEFAULT_REFS.get((row["dataset"], row["backbone"]))

        if ref is None:
            continue

        d_base = float(auc) - float(ref["base_auc"])
        d_item = float(auc) - float(ref["item_auc"])
        d_old = float(auc) - float(ref["old_full_auc"])

        out.loc[i, "delta_auc_vs_ref_base"] = d_base
        out.loc[i, "delta_auc_vs_ref_item"] = d_item
        out.loc[i, "delta_auc_vs_ref_old_full"] = d_old
        out.loc[i, "hit_base"] = d_base > 0
        out.loc[i, "hit_item"] = d_item > 0
        out.loc[i, "hit_old_full"] = d_old > 0

    return out


def write_results(rows, out_dir):
    df = add_reference_deltas(pd.DataFrame(rows))

    result_path = out_dir / "single_seed_results.csv"
    ranked_path = out_dir / "single_seed_ranked.csv"

    df.to_csv(result_path, index=False, encoding="utf-8-sig")

    if not df.empty:
        ranked = df.sort_values(
            ["dataset", "backbone", "auc", "rmse"],
            ascending=[True, True, False, True],
        )
        ranked.to_csv(ranked_path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(ranked_path, index=False, encoding="utf-8-sig")

    return result_path, ranked_path, df


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--datasets", nargs="+", default=["SHNUV2", "NIPs2020V2"])
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--backbones", nargs="+", choices=["ncd", "kancd"], default=["ncd", "kancd"])
    p.add_argument("--modes", nargs="+", choices=["residual", "gate"], default=["residual", "gate"])

    # 12-run defaults:
    # per dataset/backbone = residual EW2 + residual EW4 + gate EW4 GS0.5
    p.add_argument("--stu-emb-count-fusion", choices=["fixed", "count_sqrt"], default="count_sqrt")
    p.add_argument("--residual-emb-count-w-values", nargs="+", type=float, default=[2.0, 4.0])
    p.add_argument("--gate-emb-count-w-values", nargs="+", type=float, default=[4.0])
    p.add_argument("--gate-scale-values", nargs="+", type=float, default=[0.5])

    # Shared old-full semantic path settings.
    p.add_argument("--item-alpha", type=float, default=0.01)
    p.add_argument("--item-disc-alpha", type=float, default=0.05)
    p.add_argument("--old-stu-alpha", type=float, default=0.5)
    p.add_argument("--old-pair-gap-alpha", type=float, default=0.7)
    p.add_argument("--old-lambda-pair", type=float, default=0.10)
    p.add_argument("--old-lambda-node", type=float, default=0.05)
    p.add_argument("--pair-gap-feature-mode", choices=["legacy", "safe", "safe_error"], default="legacy")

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
        out_dir = scheduler_dir / f"countaware_full_2datasets_12runs_{ts}"
    else:
        out_dir = Path(args.out_dir).resolve()

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    jobs = make_jobs(args)

    print("=" * 100)
    print(f"Project root          : {project_root}")
    print(f"Main script           : {main_path}")
    print(f"Output dir            : {out_dir}")
    print(f"Datasets              : {args.datasets}")
    print(f"Seed                  : {args.seed}")
    print(f"Backbones             : {args.backbones}")
    print(f"Modes                 : {args.modes}")
    print(f"Residual EW values    : {args.residual_emb_count_w_values}")
    print(f"Gate EW values        : {args.gate_emb_count_w_values}")
    print(f"Gate scale values     : {args.gate_scale_values}")
    print(f"Total jobs            : {len(jobs)}")
    print("=" * 100)

    rows = []

    for idx, job in enumerate(jobs, start=1):
        dataset = job["dataset"]
        backbone = job["backbone"]
        config = job["config"]
        model_name = job["model_name"]

        run_tag = f"{dataset}_{backbone}_{config}_seed{args.seed}".replace("/", "_")
        log_path = logs_dir / f"{run_tag}.out.txt"

        cmd = [
            args.python,
            str(main_path),
            *common_args(args, dataset, model_name, run_tag),
            *job["extra_args"],
        ]

        print("\n" + "-" * 100)
        print(f"[{idx}/{len(jobs)}] dataset={dataset}, backbone={backbone}, config={config}")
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
                _, _, metrics = completed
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
            "dataset": dataset,
            "seed": args.seed,
            "backbone": backbone,
            "model_name": model_name,
            "mode": job["mode"],
            "config": config,
            "auc": auc,
            "acc": acc,
            "rmse": rmse,
            "returncode": rc,
            "seconds": seconds,
            "run_tag": run_tag,
            "stdout_file": str(log_path),
            "cmd": quote_cmd(cmd),
            "emb_count_w": job["emb_count_w"],
            "gate_scale": job["gate_scale"],
            "stu_emb_count_fusion": args.stu_emb_count_fusion,
            "pair_gap_feature_mode": args.pair_gap_feature_mode,
        })

        result_path, ranked_path, df = write_results(rows, out_dir)

        if rc != 0 and args.stop_on_fail:
            print("[STOP] returncode != 0 and --stop-on-fail enabled.")
            print(f"Results: {result_path}")
            return

    result_path, ranked_path, df = write_results(rows, out_dir)

    print("\n" + "=" * 100)
    print(f"Results saved to:\n{result_path}")
    print(f"Ranked results saved to:\n{ranked_path}")

    if not df.empty:
        show_cols = [
            "dataset",
            "backbone",
            "mode",
            "config",
            "auc",
            "acc",
            "rmse",
            "delta_auc_vs_ref_base",
            "delta_auc_vs_ref_item",
            "delta_auc_vs_ref_old_full",
            "hit_base",
            "hit_item",
            "hit_old_full",
            "returncode",
        ]

        print("\n=== Ranked results ===")
        ranked = df.sort_values(
            ["dataset", "backbone", "auc", "rmse"],
            ascending=[True, True, False, True],
        )
        print(ranked[show_cols].to_string(index=False))

    print("=" * 100)


if __name__ == "__main__":
    main()
