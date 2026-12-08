import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json
import time
import ast
import pickle
import argparse
import inspect

import pandas as pd
import random
import numpy as np

import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'))

from model_KCD import NCD_con, NCD_gen, DINA
from model_NCD import NCD
from model_NCD_prism_cd import NCD_prism_cd
from model_NCD_legacy import NCD_sem
from model_ACD import ACD, ACD_sem
from model_KAN2CD import KAN2CD, KAN2CDE_QKAN, KAN2CDE_FastKAN
from model_KaNCD import KaNCD
from model_KaNCD_prism_cd import KaNCD_prism_cd
from model_IRT import IRT
from model_MIRT import MIRT
from model_DINA import DINA as EduDINA
from model_KaNCD_legacy import KaNCD_sem
from model_ORCDF import ORCDF
from model_ORCDF_prism_cd import ORCDF_prism_cd
from model_DMC import DMC_STRICT
from model_DMC_prism_cd import DMC_prism_cd
from model_IRT_prism_cd import IRT_prism_cd
from model_MIRT_prism_cd import MIRT_prism_cd

from utils import *


def compatible_model(model_class):
    """Reject unsupported experiments; omit only inactive legacy options."""
    def construct(*positional, **kwargs):
        supported = inspect.signature(model_class).parameters
        unknown = set(kwargs) - set(supported)
        defaults = globals()["argparser"]
        for key in unknown:
            if kwargs[key] != defaults.get_default(key):
                raise ValueError(f"{model_class.__name__} does not implement option {key}")
        for flag, prefix in (("use_student_kcd_align", "student_kcd_align_"),
                             ("use_item_kcd_align", "item_kcd_align_"),
                             ("use_stu_prior_reg", "stu_prior_reg_")):
            if flag in unknown and kwargs.get(flag):
                raise ValueError(f"{model_class.__name__} does not implement {flag}")
        return model_class(*positional, **{k: v for k, v in kwargs.items() if k in supported})
    return construct


KaNCD_sem = compatible_model(KaNCD_sem)
NCD_sem = compatible_model(NCD_sem)

logger = Logger()


def str2bool(v):
    if isinstance(v, bool):
        return v

    v = str(v).lower()

    if v in ["yes", "true", "t", "1", "y"]:
        return True

    if v in ["no", "false", "f", "0", "n"]:
        return False

    raise argparse.ArgumentTypeError("Boolean value expected.")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log(s):
    print(s)
    logger.log(s + "\n")


def train_with_optional_early_stop(
    cdm,
    train_set,
    valid_set,
    epoch,
    device,
    learning_rate,
    early_stop,
    patience,
    min_delta,
    monitor
):
    train_signature = inspect.signature(cdm.train)
    train_params = train_signature.parameters

    if "early_stop" in train_params:
        cdm.train(
            train_set,
            valid_set,
            epoch=epoch,
            device=device,
            lr=learning_rate,
            early_stop=early_stop,
            patience=patience,
            min_delta=min_delta,
            monitor=monitor
        )
    else:
        if early_stop:
            log(
                f"[WARN] Current model class {cdm.__class__.__name__} "
                f"does not support early_stop yet. Fallback to original training."
            )

        cdm.train(
            train_set,
            valid_set,
            epoch=epoch,
            device=device,
            lr=learning_rate
        )


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("-e", "--epoch", default=100, type=int)
    argparser.add_argument("-lr", "--learning-rate", default=1e-4, type=float)
    argparser.add_argument("-b", "--batch-size", default=256, type=int)
    argparser.add_argument("--mirt-dim", default=32, type=int, help="latent dimension for EduCDM MIRT; default=knowledge_n")
    argparser.add_argument("--irt-value-range", default=None, type=float, help="value_range for EduCDM GDIRT")
    argparser.add_argument("--irt-a-range", default=None, type=float, help="a_range for EduCDM GDIRT")
    argparser.add_argument("--mirt-a-range", default=None, type=float, help="a_range for EduCDM MIRT")
    argparser.add_argument("--dina-ste", default=False, type=str2bool, help="use STE variant for EduCDM GDDINA")
    argparser.add_argument("-g", "--gpu", type=str, default="cuda")
    argparser.add_argument("-i", "--index", default=0, type=int)
    argparser.add_argument("-mn", "--model-name", default="mirt", type=str,
                           help="Backbone name (e.g. kancd) or PriSM-CD variant (e.g. kancd_prism_cd).")
    argparser.add_argument("-ds", "--dataset", default="NIPs2020", choices=["SHNUV3", "NIPs2020", "XES3G5M"], type=str)
    argparser.add_argument("--student-sem-file", default="student_semantics.jsonl", type=str)
    argparser.add_argument("--question-sem-file", default="question_semantics.jsonl", type=str)
    argparser.add_argument(
        "--kc-map-file",
        default="kc_map.json",
        type=str,
        help="KC map file under data directory. Required for SEM models by default."
    )
    argparser.add_argument(
        "--require-kc-map",
        default=True,
        type=str2bool,
        help="If true, SEM models must use kc_map.json to align semantic KC order with Q-matrix order."
    )
    argparser.add_argument(
        "--strict-kc-coverage",
        default=True,
        type=str2bool,
        help="If true, canonical KCs and semantic KC vocab must match exactly."
    )

    # early stopping
    argparser.add_argument("--early-stop", action="store_true",default=True, help="enable early stopping")
    argparser.add_argument("--patience", default=3, type=int, help="early stopping patience")
    argparser.add_argument("--min-delta", default=1e-4, type=float, help="minimum improvement for early stopping")
    argparser.add_argument(
        "--monitor",
        default="auc",
        choices=["auc", "accuracy", "rmse"],
        type=str,
        help="metric used for early stopping"
    )

    # reproducibility
    argparser.add_argument("--seed", default=2026, type=int)
    argparser.add_argument("--run-tag", default="baseline", type=str)

    # KaNCD-SEM ablation switches
    argparser.add_argument("--use-stu-sem", default=True, type=str2bool)
    argparser.add_argument("--use-item-sem", default=True, type=str2bool)
    argparser.add_argument("--use-pair-gap", default=True, type=str2bool)
    argparser.add_argument("--use-node-loss", default=True, type=str2bool)
    argparser.add_argument("--use-pair-loss", default=True, type=str2bool)
    argparser.add_argument(
        "--student-sem-fusion",
        default="residual",
        choices=["residual", "gate"],
        type=str
    )

    argparser.add_argument("--stu-alpha-init", default=0.01, type=float)
    argparser.add_argument("--stu-alpha-trainable", default=True, type=str2bool)
    argparser.add_argument("--stu-gate-scale", default=0.1, type=float)

    argparser.add_argument("--use-item-emb-sem", default=None, type=str2bool)
    argparser.add_argument("--use-item-disc-sem", default=None, type=str2bool)

    argparser.add_argument("--item-alpha-init", default=0.01, type=float)
    argparser.add_argument("--item-alpha-trainable", default=True, type=str2bool)
    argparser.add_argument("--item-disc-alpha-init", default=0.01, type=float)
    argparser.add_argument("--item-disc-alpha-trainable", default=True, type=str2bool)

    argparser.add_argument("--pair-gap-alpha-init", default=0.05, type=float)
    argparser.add_argument("--pair-gap-alpha-trainable", default=True, type=str2bool)

    # Student semantic routing
    argparser.add_argument(
        "--student-sem-inject-mode",
        default="emb_count_residual",
        choices=[
            "none",
            "emb",
            "emb_gate",
            "emb_residual",
            "stat_prior",
            "emb_plus_stat_prior",
            "emb_gate_plus_stat_prior",
            "emb_count_residual",
            "emb_count_gate",
            "emb_count_residual_plus_stat_prior",
            "emb_count_gate_plus_stat_prior",
        ],
        type=str
    )
    argparser.add_argument(
        "--stu-stat-source",
        default="kc_mastery",
        choices=["kc_mastery", "sem_mlp"],
        type=str
    )
    argparser.add_argument(
        "--stu-stat-fusion",
        default="fixed",
        choices=["fixed", "count_sqrt", "learnable"],
        type=str
    )
    argparser.add_argument("--stu-stat-weight", default=0.05, type=float)
    argparser.add_argument("--stu-stat-w-max", default=0.10, type=float)

    # NEW: count-aware student embedding semantic injection.
    # Only used by student_sem_inject_mode values containing emb_count_*.
    argparser.add_argument(
        "--stu-emb-count-fusion",
        default="count_sqrt",
        choices=["fixed", "count_sqrt"],
        type=str
    )
    argparser.add_argument("--stu-emb-count-w-max", default=1.0, type=float)

    # Auxiliary loss split
    argparser.add_argument("--use-stu-node-loss", default=None, type=str2bool)
    argparser.add_argument("--use-item-node-loss", default=None, type=str2bool)
    argparser.add_argument("--lambda-node", default=0.005, type=float)
    argparser.add_argument("--lambda-pair", default=0.010, type=float)

    # NEW: pair-gap route control.
    # Defaults preserve the old route. logit_match_risk/logit_match_risk_gate use signed match-risk correction; *_center variants remove batch-level pair bias.
    argparser.add_argument(
        "--pair-gap-mode",
        default="disc",
        choices=["disc", "disc_gate", "logit_penalty", "logit_gate", "both", "logit_match_risk", "logit_match_risk_gate", "logit_match_risk_center", "logit_match_risk_center_gate", "none"],
        type=str
    )
    argparser.add_argument(
        "--pair-gap-feature-mode",
        default="legacy",
        choices=["legacy", "safe", "safe_error", "lmcd"],
        type=str
    )
    argparser.add_argument(
        "--pair-gap-score-source",
        default="mlp",
        choices=["mlp", "heuristic"],
        type=str
    )
    argparser.add_argument(
        "--pair-gap-score-activation",
        default="raw",
        choices=["raw", "softplus", "sigmoid", "softplus_clamp"],
        type=str
    )
    argparser.add_argument("--pair-gap-score-max", default=5.0, type=float)
    argparser.add_argument(
        "--pair-gap-target-norm",
        default="batch_zscore",
        choices=["batch_zscore", "raw", "raw_clamp", "batch_minmax"],
        type=str,
        help="How to normalize heuristic gap_target. raw_clamp is recommended for new pair-gap routes."
    )
    argparser.add_argument("--pair-gap-target-max", default=3.0, type=float)
    argparser.add_argument("--pair-gap-beta-init", default=0.005, type=float)
    argparser.add_argument("--pair-gap-beta-trainable", default=False, type=str2bool)
    argparser.add_argument("--pair-gap-zero-init", default=False, type=str2bool)
    argparser.add_argument("--pair-gap-penalty-warmup-epoch", default=0, type=int, help="Warmup epochs for LMCD-style pair relative-difficulty logit penalty.")
    argparser.add_argument("--pair-gap-penalty-ramp-epoch", default=0, type=int, help="Ramp epochs for LMCD-style pair relative-difficulty logit penalty.")

    # NEW: pair-loss control.
    argparser.add_argument(
        "--pair-loss-type",
        default="mse",
        choices=["mse", "smooth_l1", "rank"],
        type=str
    )
    argparser.add_argument(
        "--pair-loss-target-transform",
        default="none",
        choices=["none", "sigmoid", "batch_minmax"],
        type=str
    )
    argparser.add_argument("--pair-loss-warmup-epoch", default=0, type=int)
    argparser.add_argument("--pair-loss-ramp-epoch", default=0, type=int)

    # NEW: node-loss control.
    argparser.add_argument(
        "--node-loss-mode",
        default="legacy",
        choices=["legacy", "item_adapter", "off"],
        type=str
    )
    argparser.add_argument("--node-loss-warmup-epoch", default=0, type=int)
    argparser.add_argument("--node-loss-ramp-epoch", default=0, type=int)
    argparser.add_argument("--stu-node-low-count-threshold", default=-1, type=int)

    # Bayesian-style student prior/posterior regularization.
    # Prediction path stays unchanged; semantics only add auxiliary prior loss.
    argparser.add_argument("--use-stu-prior-reg", default=False, type=str2bool)
    argparser.add_argument("--stu-prior-reg-source", default="kc_mastery", choices=["kc_mastery", "sem_mlp"], type=str)
    argparser.add_argument("--stu-prior-reg-loss", default="kl", choices=["kl", "l2"], type=str)
    argparser.add_argument("--stu-prior-reg-weight", default=1.0, type=float)
    argparser.add_argument("--stu-prior-reg-w-max", default=0.10, type=float)
    argparser.add_argument("--stu-prior-reg-fusion", default="count_sqrt", choices=["fixed", "count_sqrt"], type=str)
    argparser.add_argument("--stu-prior-reg-warmup-epoch", default=0, type=int)
    argparser.add_argument("--stu-prior-reg-ramp-epoch", default=0, type=int)
    argparser.add_argument("--stu-prior-reg-detach-prior", default=True, type=str2bool)
    argparser.add_argument("--stu-prior-reg-sigma", default=1.0, type=float)
    argparser.add_argument("--stu-prior-reg-posterior-sigma", default=1.0, type=float)

    # Student-only KCD-Beh alignment.
    # This path does not directly inject student semantics into prediction.
    # It uses external student semantics as a teacher and aligns CDM student
    # behavior representation with InfoNCE.
    argparser.add_argument("--use-student-kcd-align", default=False, type=str2bool)
    argparser.add_argument("--student-kcd-align-lambda", default=0.02, type=float)
    argparser.add_argument("--student-kcd-align-temperature", default=0.1, type=float)
    argparser.add_argument("--student-kcd-align-dim", default=64, type=int)
    argparser.add_argument("--student-kcd-align-hidden-dim", default=128, type=int)
    argparser.add_argument("--student-kcd-align-dropout", default=0.2, type=float)
    argparser.add_argument("--student-kcd-align-fixed-semantic-teacher", default=True, type=str2bool)

    # Local contrast. First run should usually keep it false.
    argparser.add_argument("--student-kcd-align-local", default=False, type=str2bool)
    argparser.add_argument("--student-kcd-align-local-k", default=20, type=int)
    argparser.add_argument("--student-kcd-align-local-weight", default=0.5, type=float)
    argparser.add_argument("--student-kcd-align-local-diff-weight", default=0.5, type=float)

    # Optional count-aware weighting.
    argparser.add_argument("--student-kcd-align-count-aware", default=False, type=str2bool)
    argparser.add_argument("--student-kcd-align-count-w-min", default=0.5, type=float)
    argparser.add_argument("--student-kcd-align-count-w-max", default=2.0, type=float)

    argparser.add_argument("--student-kcd-align-warmup-epoch", default=3, type=int)
    argparser.add_argument("--student-kcd-align-ramp-epoch", default=5, type=int)

    # Item-only KCD-Beh alignment.
    # This path does not directly inject item semantics into prediction.
    # It uses external item semantics as a teacher and aligns CDM item
    # behavior representation with InfoNCE.
    argparser.add_argument("--use-item-kcd-align", default=False, type=str2bool)
    argparser.add_argument("--item-kcd-align-lambda", default=0.01, type=float)
    argparser.add_argument("--item-kcd-align-temperature", default=0.1, type=float)
    argparser.add_argument("--item-kcd-align-dim", default=64, type=int)
    argparser.add_argument("--item-kcd-align-hidden-dim", default=128, type=int)
    argparser.add_argument("--item-kcd-align-dropout", default=0.2, type=float)
    argparser.add_argument("--item-kcd-align-fixed-semantic-teacher", default=True, type=str2bool)
    argparser.add_argument("--item-kcd-align-local", default=False, type=str2bool)
    argparser.add_argument("--item-kcd-align-local-k", default=20, type=int)
    argparser.add_argument("--item-kcd-align-local-weight", default=0.5, type=float)
    argparser.add_argument("--item-kcd-align-local-diff-weight", default=0.5, type=float)
    argparser.add_argument("--item-kcd-align-count-aware", default=False, type=str2bool)
    argparser.add_argument("--item-kcd-align-count-w-min", default=0.5, type=float)
    argparser.add_argument("--item-kcd-align-count-w-max", default=2.0, type=float)
    argparser.add_argument("--item-kcd-align-warmup-epoch", default=3, type=int)
    argparser.add_argument("--item-kcd-align-ramp-epoch", default=5, type=int)

    args = argparser.parse_args()
    set_seed(args.seed)

    model_aliases = {
        "ncd": "def",
        "dmc": "dmc_strict",
        "ncd_edu_sem": "ncd_prism_cd",
        "ncdm_edu_sem": "ncd_prism_cd",
        "kancd_edu_sem": "kancd_prism_cd",
        "irt_sem": "irt_prism_cd",
        "mirt_sem": "mirt_prism_cd",
        "orcdf_sem": "orcdf_prism_cd",
        "dmc_sem_stable": "dmc_prism_cd",
    }
    model_arch = model_aliases.get(args.model_name, args.model_name)

    if model_arch == "irt":
        model_name = "IRT"
    elif model_arch == "mirt":
        model_name = "MIRT"
    elif model_arch in ["ncd_prism_cd", "ncd_prism_cd"]:
        model_name = "NCD-PriSM-CD"
    elif model_arch == "kancd_prism_cd":
        model_name = "KaNCD-PriSM-CD"
    elif model_arch in ["gddina", "dina_educdm"]:
        model_name = "GDDINA"
    elif model_arch == "dina":
        model_name = "DINA"
    elif model_arch == "acd":
        model_name = "ACD"
    elif model_arch == "acd_sem":
        model_name = "ACD-SEM"
    elif model_arch == "kan2cd":
        model_name = "KAN2CD"
    elif model_arch == "kan2cd_e_q":
        model_name = "KAN2CD-e-QKAN"
    elif model_arch == "kan2cd_e_fast":
        model_name = "KAN2CD-e-FastKAN"
    elif model_arch == "kancd":
        model_name = "KaNCD"
    elif model_arch == "kancd_sem":
        model_name = "KaNCD-SEM-NEW"
    elif model_arch == "orcdf":
        model_name = "ORCDF"
    elif model_arch == "orcdf_prism_cd":
        model_name = "ORCDF-PriSM-CD"
    elif model_arch == "dmc_strict":
        model_name = "DMC-CDM"
    elif model_arch == "dmc_prism_cd":
        model_name = "DMC-PriSM-CD"
    elif model_arch == "irt_prism_cd":
        model_name = "IRT-PriSM-CD"
    elif model_arch == "mirt_prism_cd":
        model_name = "MIRT-PriSM-CD"

    else:
        model_name = model_arch + "-NCD"

    if model_arch.endswith("_prism_cd"):
        model_name = model_arch.removesuffix("_prism_cd").upper() + "-PriSM-CD"

    dataset_name = args.dataset
    batch_size = args.batch_size
    epoch = args.epoch
    index = args.index
    learning_rate = args.learning_rate
    device = torch.device(args.gpu if torch.cuda.is_available() else "cpu")

    current_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    run_tag = args.run_tag.strip().replace(" ", "_")

    log_dir = f"../logs/{model_name}/"
    os.makedirs(log_dir, exist_ok=True)

    if run_tag:
        log_name = os.path.join(log_dir, f"{model_name}_{current_time}_{run_tag}.log")
    else:
        log_name = os.path.join(log_dir, f"{model_name}_{current_time}.log")

    logger.set_filename(log_name)

    log(
        f"start training {model_name}, "
        f"batchsize: {batch_size}, epoch: {epoch}, lr: {learning_rate}, device: {device}"
    )
    log(f"log file saved in {log_name}")
    log(
        f"early_stop: {args.early_stop}, "
        f"patience: {args.patience}, min_delta: {args.min_delta}, monitor: {args.monitor}"
    )
    log(f"seed: {args.seed}")
    log(f"run_tag: {run_tag}")

    log(
        "student_kcd_align: "
        f"use={args.use_student_kcd_align}, "
        f"lambda={args.student_kcd_align_lambda}, "
        f"temp={args.student_kcd_align_temperature}, "
        f"dim={args.student_kcd_align_dim}, "
        f"teacher={args.student_kcd_align_fixed_semantic_teacher}, "
        f"local={args.student_kcd_align_local}, "
        f"local_k={args.student_kcd_align_local_k}, "
        f"local_w={args.student_kcd_align_local_weight}, "
        f"count_aware={args.student_kcd_align_count_aware}, "
        f"warmup={args.student_kcd_align_warmup_epoch}, "
        f"ramp={args.student_kcd_align_ramp_epoch}"
    )

    log(
        "item_kcd_align: "
        f"use={args.use_item_kcd_align}, "
        f"lambda={args.item_kcd_align_lambda}, "
        f"temp={args.item_kcd_align_temperature}, "
        f"dim={args.item_kcd_align_dim}, "
        f"teacher={args.item_kcd_align_fixed_semantic_teacher}, "
        f"local={args.item_kcd_align_local}, "
        f"local_k={args.item_kcd_align_local_k}, "
        f"local_w={args.item_kcd_align_local_weight}, "
        f"count_aware={args.item_kcd_align_count_aware}, "
        f"warmup={args.item_kcd_align_warmup_epoch}, "
        f"ramp={args.item_kcd_align_ramp_epoch}"
    )

    if model_arch == "kancd_sem":
        log(
            "KaNCD-SEM-NEW config: "
            f"use_stu_sem={args.use_stu_sem}, "
            f"use_item_sem={args.use_item_sem}, "
            f"use_item_emb_sem={args.use_item_emb_sem}, "
            f"use_item_disc_sem={args.use_item_disc_sem}, "
            f"use_pair_gap={args.use_pair_gap}, "
            f"use_node_loss={args.use_node_loss}, "
            f"use_pair_loss={args.use_pair_loss}, "
            f"student_sem_fusion={args.student_sem_fusion}, "
            f"stu_alpha_init={args.stu_alpha_init}, "
            f"stu_alpha_trainable={args.stu_alpha_trainable}, "
            f"stu_gate_scale={args.stu_gate_scale}, "
            f"item_alpha_init={args.item_alpha_init}, "
            f"item_alpha_trainable={args.item_alpha_trainable}, "
            f"item_disc_alpha_init={args.item_disc_alpha_init}, "
            f"item_disc_alpha_trainable={args.item_disc_alpha_trainable}, "
            f"pair_gap_alpha_init={args.pair_gap_alpha_init}, "
            f"pair_gap_alpha_trainable={args.pair_gap_alpha_trainable}, "
            f"student_sem_inject_mode={args.student_sem_inject_mode}, "
            f"stu_stat_source={args.stu_stat_source}, "
            f"stu_stat_fusion={args.stu_stat_fusion}, "
            f"stu_stat_weight={args.stu_stat_weight}, "
            f"stu_stat_w_max={args.stu_stat_w_max}, "
            f"stu_emb_count_fusion={args.stu_emb_count_fusion}, "
            f"stu_emb_count_w_max={args.stu_emb_count_w_max}, "
            f"use_stu_node_loss={args.use_stu_node_loss}, "
            f"use_item_node_loss={args.use_item_node_loss}, "
            f"lambda_node={args.lambda_node}, "
            f"lambda_pair={args.lambda_pair}, "
            f"pair_gap_mode={args.pair_gap_mode}, "
            f"pair_gap_feature_mode={args.pair_gap_feature_mode}, "
            f"pair_gap_score_source={args.pair_gap_score_source}, "
            f"pair_gap_score_activation={args.pair_gap_score_activation}, "
            f"pair_gap_score_max={args.pair_gap_score_max}, "
            f"pair_gap_beta_init={args.pair_gap_beta_init}, "
            f"pair_gap_beta_trainable={args.pair_gap_beta_trainable}, "
            f"pair_gap_zero_init={args.pair_gap_zero_init}, "
            f"pair_gap_penalty_warmup_epoch={args.pair_gap_penalty_warmup_epoch}, "
            f"pair_gap_penalty_ramp_epoch={args.pair_gap_penalty_ramp_epoch}, "
            f"pair_loss_type={args.pair_loss_type}, "
            f"pair_loss_target_transform={args.pair_loss_target_transform}, "
            f"pair_loss_warmup_epoch={args.pair_loss_warmup_epoch}, "
            f"pair_loss_ramp_epoch={args.pair_loss_ramp_epoch}, "
            f"node_loss_mode={args.node_loss_mode}, "
            f"node_loss_warmup_epoch={args.node_loss_warmup_epoch}, "
            f"node_loss_ramp_epoch={args.node_loss_ramp_epoch}, "
            f"stu_node_low_count_threshold={args.stu_node_low_count_threshold}"
        )

    # Q-matrix mapping
    df_item = pd.read_csv(f"../data/{dataset_name}/item.csv")
    item2knowledge = {}
    knowledge_set = set()

    for _, s in df_item.iterrows():
        item_id = int(s["item_id"])
        knowledge_codes = list(set(ast.literal_eval(s["knowledge_code"])))
        item2knowledge[item_id] = knowledge_codes
        knowledge_set.update(knowledge_codes)

    dst_info = f"../data/{dataset_name}/info.json"
    with open(dst_info, "r", encoding="utf-8") as f:
        info = json.load(f)

    user_n = info["student_cnt"]
    item_n = info["problem_cnt"]
    knowledge_n = info["concept_cnt"]

    log(f"dst_data: user_n: {user_n}, item_n: {item_n}, knowledge_n: {knowledge_n}")

    q_stats = validate_q_matrix_item2knowledge(item2knowledge, knowledge_n)
    log(
        "[KC] Q-matrix check: "
        f"observed_count={q_stats['observed_count']}, "
        f"observed_min={q_stats['observed_min']}, "
        f"observed_max={q_stats['observed_max']}"
    )

    semantic_model_archs = [
        "sem",
        "ncd_prism_cd",
        "ncd_prism_cd",
        "irt_prism_cd",
        "mirt_prism_cd",
        "acd_sem",
        "kancd_sem",
        "kancd_prism_cd",
        "orcdf_prism_cd",
        "dmc_prism_cd",
    ]

    canonical_kc_list = None
    kc_map_path = os.path.join(f"../data/{dataset_name}/", args.kc_map_file)

    if model_arch in semantic_model_archs:
        if os.path.exists(kc_map_path):
            _, canonical_kc_list = load_kc_map(kc_map_path, knowledge_n)
            log(f"[KC] using kc_map_file: {kc_map_path}")
            log(f"[KC] canonical_kc_list length: {len(canonical_kc_list)}")
            log(f"[KC] first canonical KCs: {canonical_kc_list[:min(20, len(canonical_kc_list))]}")
        else:
            msg = (
                f"kc_map_file not found: {kc_map_path}. "
                "SEM models should use kc_map.json so semantic KC vectors follow "
                "Q-matrix concept-id order."
            )
            if args.require_kc_map:
                raise FileNotFoundError(msg)
            log("[WARN][KC] " + msg)
            log("[WARN][KC] Falling back to sorted semantic KC vocab. This may cause KC-order mismatch.")

    test_data = pd.read_csv(f"../data/{dataset_name}/test.csv")
    test_set = transform(
        test_data["user_id"],
        test_data["item_id"],
        item2knowledge,
        test_data["score"],
        batch_size,
        knowledge_n,
        shuffle=False
    )
    log("transform test_data done.")

    dir_path = f"../data/{dataset_name}/"
    train_data = pd.read_csv(os.path.join(dir_path, "train.csv"))
    valid_data = pd.read_csv(os.path.join(dir_path, "valid.csv"))

    student_inter_count = np.zeros(user_n, dtype=np.float32)
    train_user_ids = train_data["user_id"].astype(int).values
    np.add.at(student_inter_count, train_user_ids, 1.0)

    log(
        "student_inter_count: "
        f"min={student_inter_count.min():.1f}, "
        f"max={student_inter_count.max():.1f}, "
        f"mean={student_inter_count.mean():.2f}"
    )

    item_inter_count = np.zeros(item_n, dtype=np.float32)
    train_item_ids = train_data["item_id"].astype(int).values
    np.add.at(item_inter_count, train_item_ids, 1.0)

    log(
        "item_inter_count: "
        f"min={item_inter_count.min():.1f}, "
        f"max={item_inter_count.max():.1f}, "
        f"mean={item_inter_count.mean():.2f}"
    )

    similar_students = None
    similar_exercises = None

    if model_arch == "con":
        log("Loading similarity data for CON model...")
        similar_students = load_from_json(os.path.join(dir_path, "similar_students.json"))
        similar_exercises = load_from_json(os.path.join(dir_path, "similar_exercises.json"))

    log(f"data_dir: {dir_path}")

    train_set = transform(
        train_data["user_id"],
        train_data["item_id"],
        item2knowledge,
        train_data["score"],
        batch_size,
        knowledge_n,
        shuffle=True
    )
    log("transform train_data done.")

    valid_set = transform(
        valid_data["user_id"],
        valid_data["item_id"],
        item2knowledge,
        valid_data["score"],
        batch_size,
        knowledge_n,
        shuffle=False
    )
    log("transform valid_data done.")

    sem_resources = None

    if model_arch in semantic_model_archs:
        student_sem_path = os.path.join(dir_path, args.student_sem_file)
        question_sem_path = os.path.join(dir_path, args.question_sem_file)

        log("Loading semantic resources...")
        log(f"student semantic file: {student_sem_path}")
        log(f"question semantic file: {question_sem_path}")

        sem_resources = build_semantic_resources(
            student_jsonl_path=student_sem_path,
            question_jsonl_path=question_sem_path,
            student_n=user_n,
            item_n=item_n,
            canonical_kc_list=canonical_kc_list,
            strict_kc_coverage=args.strict_kc_coverage
        )

        log("semantic resources loaded.")
        log(f"[SEM] kc_order_source: {sem_resources.get('kc_order_source', 'unknown')}")
        log(f"[SEM] first semantic KCs: {sem_resources.get('kc_list', [])[:min(20, len(sem_resources.get('kc_list', [])))]}")

        if canonical_kc_list is not None and sem_resources.get("kc_list", None) != canonical_kc_list:
            raise ValueError(
                "Semantic KC order is not identical to canonical_kc_list. "
                "Please check build_semantic_resources and kc_map.json."
            )

        if sem_resources["student_kc_mastery"].shape[1] != knowledge_n:
            raise ValueError(
                "student_kc_mastery dimension must equal knowledge_n after KC alignment. "
                f"got={sem_resources['student_kc_mastery'].shape[1]}, expected={knowledge_n}"
            )

        if sem_resources["item_kc_requirements"].shape[1] != knowledge_n:
            raise ValueError(
                "item_kc_requirements dimension must equal knowledge_n after KC alignment. "
                f"got={sem_resources['item_kc_requirements'].shape[1]}, expected={knowledge_n}"
            )

        # Important check for stat_prior with kc_mastery.
        if (
            model_arch in ["sem", "kancd_sem"]
            and args.use_stu_sem
            and args.student_sem_inject_mode in [
                "stat_prior",
                "emb_plus_stat_prior",
                "emb_gate_plus_stat_prior",
                "emb_count_residual_plus_stat_prior",
                "emb_count_gate_plus_stat_prior",
            ]
            and args.stu_stat_source == "kc_mastery"
            and sem_resources["student_kc_mastery"].shape[1] != knowledge_n
        ):
            log(
                "[WARN] student_kc_mastery dimension does not equal knowledge_n. "
                f"student_kc_mastery_dim={sem_resources['student_kc_mastery'].shape[1]}, "
                f"knowledge_n={knowledge_n}. "
                "Switching stu_stat_source from kc_mastery to sem_mlp is recommended unless "
                "your semantic KC vocab is exactly aligned to Q-matrix concept ids."
            )

    # profile embeddings: only required by GEN / CON
    usr_emb, itm_emb = None, None

    if model_arch in ["gen", "con"]:
        usrprf_embeds_path = os.path.join(dir_path, "user_emb.pkl")
        itmprf_embeds_path = os.path.join(dir_path, "item_emb.pkl")

        with open(usrprf_embeds_path, "rb") as f:
            usr_emb = pickle.load(f)

        with open(itmprf_embeds_path, "rb") as f:
            itm_emb = pickle.load(f)

        log("profile embeddings loaded.")

    stu_ratio, exer_ratio = None, None

    if model_arch == "gen":
        with open(os.path.join(dir_path, "stu_activity.json"), "r", encoding="utf-8") as f:
            stu_ratio = json.load(f)

        with open(os.path.join(dir_path, "exer_activity.json"), "r", encoding="utf-8") as f:
            exer_ratio = json.load(f)

        stu_ratio = [1 - x for x in stu_ratio]
        exer_ratio = [1 - x for x in exer_ratio]

        log("activity ratio loaded.")

    model_dir = f"../model/{model_name}/"
    os.makedirs(model_dir, exist_ok=True)

    ratio = 0.05

    if run_tag:
        best_model = os.path.join(model_dir, f"{current_time}_{run_tag}_{ratio}_{index}_best_model.pt")
    else:
        best_model = os.path.join(model_dir, f"{current_time}_{ratio}_{index}_best_model.pt")

    if model_arch == "def":
        cdm = NCD(knowledge_n, item_n, user_n, log_name, best_model)

    elif model_arch in ["ncd_prism_cd", "ncd_prism_cd"]:
        cdm = NCD_prism_cd(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,

            student_semantics=sem_resources["student_semantics"],
            item_semantics=sem_resources["item_semantics"],
            student_kc_mastery=sem_resources["student_kc_mastery"],
            item_kc_requirements=sem_resources["item_kc_requirements"],
            student_reasoning=sem_resources["student_reasoning"],
            item_reasoning=sem_resources["item_reasoning"],
            student_error=sem_resources["student_error"],
            item_error=sem_resources["item_error"],
            student_traits=sem_resources["student_traits"],
            student_steps=sem_resources["student_steps"],
            item_steps=sem_resources["item_steps"],

            use_stu_sem=args.use_stu_sem,
            use_item_sem=args.use_item_sem,
            use_item_emb_sem=args.use_item_emb_sem,
            use_item_disc_sem=args.use_item_disc_sem,
            use_pair_gap=args.use_pair_gap,
            use_node_loss=args.use_node_loss,
            use_pair_loss=args.use_pair_loss,

            student_sem_fusion=args.student_sem_fusion,
            stu_alpha_init=args.stu_alpha_init,
            stu_alpha_trainable=args.stu_alpha_trainable,
            stu_gate_scale=args.stu_gate_scale,

            item_alpha_init=args.item_alpha_init,
            item_alpha_trainable=args.item_alpha_trainable,
            item_disc_alpha_init=args.item_disc_alpha_init,
            item_disc_alpha_trainable=args.item_disc_alpha_trainable,

            pair_gap_alpha_init=args.pair_gap_alpha_init,
            pair_gap_alpha_trainable=args.pair_gap_alpha_trainable,

            student_sem_inject_mode=args.student_sem_inject_mode,
            stu_stat_source=args.stu_stat_source,
            stu_stat_fusion=args.stu_stat_fusion,
            stu_stat_weight=args.stu_stat_weight,
            stu_stat_w_max=args.stu_stat_w_max,
            stu_emb_count_fusion=args.stu_emb_count_fusion,
            stu_emb_count_w_max=args.stu_emb_count_w_max,
            student_inter_count=student_inter_count,
            item_inter_count=item_inter_count,

            use_stu_node_loss=args.use_stu_node_loss,
            use_item_node_loss=args.use_item_node_loss,
            lambda_node=args.lambda_node,
            lambda_pair=args.lambda_pair,

            pair_gap_mode=args.pair_gap_mode,
            pair_gap_feature_mode=args.pair_gap_feature_mode,
            pair_gap_score_source=args.pair_gap_score_source,
            pair_gap_score_activation=args.pair_gap_score_activation,
            pair_gap_score_max=args.pair_gap_score_max,
            pair_gap_target_norm=args.pair_gap_target_norm,
            pair_gap_target_max=args.pair_gap_target_max,
            pair_gap_beta_init=args.pair_gap_beta_init,
            pair_gap_beta_trainable=args.pair_gap_beta_trainable,
            pair_gap_zero_init=args.pair_gap_zero_init,
            pair_gap_penalty_warmup_epoch=args.pair_gap_penalty_warmup_epoch,
            pair_gap_penalty_ramp_epoch=args.pair_gap_penalty_ramp_epoch,

            pair_loss_type=args.pair_loss_type,
            pair_loss_target_transform=args.pair_loss_target_transform,
            pair_loss_warmup_epoch=args.pair_loss_warmup_epoch,
            pair_loss_ramp_epoch=args.pair_loss_ramp_epoch,

            node_loss_mode=args.node_loss_mode,
            node_loss_warmup_epoch=args.node_loss_warmup_epoch,
            node_loss_ramp_epoch=args.node_loss_ramp_epoch,
            stu_node_low_count_threshold=args.stu_node_low_count_threshold,

            use_stu_prior_reg=args.use_stu_prior_reg,
            stu_prior_reg_source=args.stu_prior_reg_source,
            stu_prior_reg_loss=args.stu_prior_reg_loss,
            stu_prior_reg_weight=args.stu_prior_reg_weight,
            stu_prior_reg_w_max=args.stu_prior_reg_w_max,
            stu_prior_reg_fusion=args.stu_prior_reg_fusion,
            stu_prior_reg_warmup_epoch=args.stu_prior_reg_warmup_epoch,
            stu_prior_reg_ramp_epoch=args.stu_prior_reg_ramp_epoch,
            stu_prior_reg_detach_prior=args.stu_prior_reg_detach_prior,
            stu_prior_reg_sigma=args.stu_prior_reg_sigma,
            stu_prior_reg_posterior_sigma=args.stu_prior_reg_posterior_sigma,

            use_student_kcd_align=args.use_student_kcd_align,
            student_kcd_align_lambda=args.student_kcd_align_lambda,
            student_kcd_align_temperature=args.student_kcd_align_temperature,
            student_kcd_align_dim=args.student_kcd_align_dim,
            student_kcd_align_hidden_dim=args.student_kcd_align_hidden_dim,
            student_kcd_align_dropout=args.student_kcd_align_dropout,
            student_kcd_align_fixed_semantic_teacher=args.student_kcd_align_fixed_semantic_teacher,
            student_kcd_align_local=args.student_kcd_align_local,
            student_kcd_align_local_k=args.student_kcd_align_local_k,
            student_kcd_align_local_weight=args.student_kcd_align_local_weight,
            student_kcd_align_local_diff_weight=args.student_kcd_align_local_diff_weight,
            student_kcd_align_count_aware=args.student_kcd_align_count_aware,
            student_kcd_align_count_w_min=args.student_kcd_align_count_w_min,
            student_kcd_align_count_w_max=args.student_kcd_align_count_w_max,
            student_kcd_align_warmup_epoch=args.student_kcd_align_warmup_epoch,
            student_kcd_align_ramp_epoch=args.student_kcd_align_ramp_epoch,

            use_item_kcd_align=args.use_item_kcd_align,
            item_kcd_align_lambda=args.item_kcd_align_lambda,
            item_kcd_align_temperature=args.item_kcd_align_temperature,
            item_kcd_align_dim=args.item_kcd_align_dim,
            item_kcd_align_hidden_dim=args.item_kcd_align_hidden_dim,
            item_kcd_align_dropout=args.item_kcd_align_dropout,
            item_kcd_align_fixed_semantic_teacher=args.item_kcd_align_fixed_semantic_teacher,
            item_kcd_align_local=args.item_kcd_align_local,
            item_kcd_align_local_k=args.item_kcd_align_local_k,
            item_kcd_align_local_weight=args.item_kcd_align_local_weight,
            item_kcd_align_local_diff_weight=args.item_kcd_align_local_diff_weight,
            item_kcd_align_count_aware=args.item_kcd_align_count_aware,
            item_kcd_align_count_w_min=args.item_kcd_align_count_w_min,
            item_kcd_align_count_w_max=args.item_kcd_align_count_w_max,
            item_kcd_align_warmup_epoch=args.item_kcd_align_warmup_epoch,
            item_kcd_align_ramp_epoch=args.item_kcd_align_ramp_epoch,
        )

    elif model_arch == "irt":
        cdm = IRT(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            value_range=args.irt_value_range,
            a_range=args.irt_a_range
        )
    elif model_arch == "irt_prism_cd":
        cdm = IRT_prism_cd(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,

            student_semantics=sem_resources["student_semantics"],
            item_semantics=sem_resources["item_semantics"],
            student_kc_mastery=sem_resources["student_kc_mastery"],
            item_kc_requirements=sem_resources["item_kc_requirements"],
            student_reasoning=sem_resources["student_reasoning"],
            item_reasoning=sem_resources["item_reasoning"],
            student_error=sem_resources["student_error"],
            item_error=sem_resources["item_error"],
            student_traits=sem_resources["student_traits"],
            student_steps=sem_resources["student_steps"],
            item_steps=sem_resources["item_steps"],

            use_stu_sem=args.use_stu_sem,
            use_item_sem=args.use_item_sem,
            use_item_emb_sem=args.use_item_emb_sem,
            use_item_disc_sem=args.use_item_disc_sem,
            use_pair_gap=args.use_pair_gap,
            use_node_loss=args.use_node_loss,
            use_pair_loss=args.use_pair_loss,

            student_sem_fusion=args.student_sem_fusion,
            stu_alpha_init=args.stu_alpha_init,
            stu_alpha_trainable=args.stu_alpha_trainable,
            stu_gate_scale=args.stu_gate_scale,

            item_alpha_init=args.item_alpha_init,
            item_alpha_trainable=args.item_alpha_trainable,
            item_disc_alpha_init=args.item_disc_alpha_init,
            item_disc_alpha_trainable=args.item_disc_alpha_trainable,

            pair_gap_alpha_init=args.pair_gap_alpha_init,
            pair_gap_alpha_trainable=args.pair_gap_alpha_trainable,

            student_sem_inject_mode=args.student_sem_inject_mode,
            stu_stat_source=args.stu_stat_source,
            stu_stat_fusion=args.stu_stat_fusion,
            stu_stat_weight=args.stu_stat_weight,
            stu_stat_w_max=args.stu_stat_w_max,
            stu_emb_count_fusion=args.stu_emb_count_fusion,
            stu_emb_count_w_max=args.stu_emb_count_w_max,
            student_inter_count=student_inter_count,
            item_inter_count=item_inter_count,

            use_stu_node_loss=args.use_stu_node_loss,
            use_item_node_loss=args.use_item_node_loss,
            lambda_node=args.lambda_node,
            lambda_pair=args.lambda_pair,

            pair_gap_mode=args.pair_gap_mode,
            pair_gap_feature_mode=args.pair_gap_feature_mode,
            pair_gap_score_source=args.pair_gap_score_source,
            pair_gap_score_activation=args.pair_gap_score_activation,
            pair_gap_score_max=args.pair_gap_score_max,
            pair_gap_target_norm=args.pair_gap_target_norm,
            pair_gap_target_max=args.pair_gap_target_max,
            pair_gap_beta_init=args.pair_gap_beta_init,
            pair_gap_beta_trainable=args.pair_gap_beta_trainable,
            pair_gap_zero_init=args.pair_gap_zero_init,
            pair_gap_penalty_warmup_epoch=args.pair_gap_penalty_warmup_epoch,
            pair_gap_penalty_ramp_epoch=args.pair_gap_penalty_ramp_epoch,

            pair_loss_type=args.pair_loss_type,
            pair_loss_target_transform=args.pair_loss_target_transform,
            pair_loss_warmup_epoch=args.pair_loss_warmup_epoch,
            pair_loss_ramp_epoch=args.pair_loss_ramp_epoch,

            node_loss_mode=args.node_loss_mode,
            node_loss_warmup_epoch=args.node_loss_warmup_epoch,
            node_loss_ramp_epoch=args.node_loss_ramp_epoch,
            stu_node_low_count_threshold=args.stu_node_low_count_threshold,

            use_stu_prior_reg=args.use_stu_prior_reg,
            stu_prior_reg_source=args.stu_prior_reg_source,
            stu_prior_reg_loss=args.stu_prior_reg_loss,
            stu_prior_reg_weight=args.stu_prior_reg_weight,
            stu_prior_reg_w_max=args.stu_prior_reg_w_max,
            stu_prior_reg_fusion=args.stu_prior_reg_fusion,
            stu_prior_reg_warmup_epoch=args.stu_prior_reg_warmup_epoch,
            stu_prior_reg_ramp_epoch=args.stu_prior_reg_ramp_epoch,
            stu_prior_reg_detach_prior=args.stu_prior_reg_detach_prior,
            stu_prior_reg_sigma=args.stu_prior_reg_sigma,
            stu_prior_reg_posterior_sigma=args.stu_prior_reg_posterior_sigma,

            use_student_kcd_align=args.use_student_kcd_align,
            student_kcd_align_lambda=args.student_kcd_align_lambda,
            student_kcd_align_temperature=args.student_kcd_align_temperature,
            student_kcd_align_dim=args.student_kcd_align_dim,
            student_kcd_align_hidden_dim=args.student_kcd_align_hidden_dim,
            student_kcd_align_dropout=args.student_kcd_align_dropout,
            student_kcd_align_fixed_semantic_teacher=args.student_kcd_align_fixed_semantic_teacher,
            student_kcd_align_local=args.student_kcd_align_local,
            student_kcd_align_local_k=args.student_kcd_align_local_k,
            student_kcd_align_local_weight=args.student_kcd_align_local_weight,
            student_kcd_align_local_diff_weight=args.student_kcd_align_local_diff_weight,
            student_kcd_align_count_aware=args.student_kcd_align_count_aware,
            student_kcd_align_count_w_min=args.student_kcd_align_count_w_min,
            student_kcd_align_count_w_max=args.student_kcd_align_count_w_max,
            student_kcd_align_warmup_epoch=args.student_kcd_align_warmup_epoch,
            student_kcd_align_ramp_epoch=args.student_kcd_align_ramp_epoch,

            use_item_kcd_align=args.use_item_kcd_align,
            item_kcd_align_lambda=args.item_kcd_align_lambda,
            item_kcd_align_temperature=args.item_kcd_align_temperature,
            item_kcd_align_dim=args.item_kcd_align_dim,
            item_kcd_align_hidden_dim=args.item_kcd_align_hidden_dim,
            item_kcd_align_dropout=args.item_kcd_align_dropout,
            item_kcd_align_fixed_semantic_teacher=args.item_kcd_align_fixed_semantic_teacher,
            item_kcd_align_local=args.item_kcd_align_local,
            item_kcd_align_local_k=args.item_kcd_align_local_k,
            item_kcd_align_local_weight=args.item_kcd_align_local_weight,
            item_kcd_align_local_diff_weight=args.item_kcd_align_local_diff_weight,
            item_kcd_align_count_aware=args.item_kcd_align_count_aware,
            item_kcd_align_count_w_min=args.item_kcd_align_count_w_min,
            item_kcd_align_count_w_max=args.item_kcd_align_count_w_max,
            item_kcd_align_warmup_epoch=args.item_kcd_align_warmup_epoch,
            item_kcd_align_ramp_epoch=args.item_kcd_align_ramp_epoch
        )


    elif model_arch == "mirt":
        cdm = MIRT(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            latent_dim=args.mirt_dim if args.mirt_dim is not None else knowledge_n,
            a_range=args.mirt_a_range
        )
    elif model_arch == "mirt_prism_cd":
        latent_dim = args.mirt_dim if args.mirt_dim is not None else knowledge_n

        cdm = MIRT_prism_cd(
            knowledge_n=knowledge_n,
            latent_dim=latent_dim,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,

            student_semantics=sem_resources["student_semantics"],
            item_semantics=sem_resources["item_semantics"],
            student_kc_mastery=sem_resources["student_kc_mastery"],
            item_kc_requirements=sem_resources["item_kc_requirements"],
            student_reasoning=sem_resources["student_reasoning"],
            item_reasoning=sem_resources["item_reasoning"],
            student_error=sem_resources["student_error"],
            item_error=sem_resources["item_error"],
            student_traits=sem_resources["student_traits"],
            student_steps=sem_resources["student_steps"],
            item_steps=sem_resources["item_steps"],

            use_stu_sem=args.use_stu_sem,
            use_item_sem=args.use_item_sem,
            use_item_emb_sem=args.use_item_emb_sem,
            use_item_disc_sem=args.use_item_disc_sem,
            use_pair_gap=args.use_pair_gap,
            use_node_loss=args.use_node_loss,
            use_pair_loss=args.use_pair_loss,

            student_sem_fusion=args.student_sem_fusion,
            stu_alpha_init=args.stu_alpha_init,
            stu_alpha_trainable=args.stu_alpha_trainable,
            stu_gate_scale=args.stu_gate_scale,

            item_alpha_init=args.item_alpha_init,
            item_alpha_trainable=args.item_alpha_trainable,
            item_disc_alpha_init=args.item_disc_alpha_init,
            item_disc_alpha_trainable=args.item_disc_alpha_trainable,

            pair_gap_alpha_init=args.pair_gap_alpha_init,
            pair_gap_alpha_trainable=args.pair_gap_alpha_trainable,

            student_sem_inject_mode=args.student_sem_inject_mode,
            stu_stat_source=args.stu_stat_source,
            stu_stat_fusion=args.stu_stat_fusion,
            stu_stat_weight=args.stu_stat_weight,
            stu_stat_w_max=args.stu_stat_w_max,
            stu_emb_count_fusion=args.stu_emb_count_fusion,
            stu_emb_count_w_max=args.stu_emb_count_w_max,
            student_inter_count=student_inter_count,
            item_inter_count=item_inter_count,

            use_stu_node_loss=args.use_stu_node_loss,
            use_item_node_loss=args.use_item_node_loss,
            lambda_node=args.lambda_node,
            lambda_pair=args.lambda_pair,

            pair_gap_mode=args.pair_gap_mode,
            pair_gap_feature_mode=args.pair_gap_feature_mode,
            pair_gap_score_source=args.pair_gap_score_source,
            pair_gap_score_activation=args.pair_gap_score_activation,
            pair_gap_score_max=args.pair_gap_score_max,
            pair_gap_target_norm=args.pair_gap_target_norm,
            pair_gap_target_max=args.pair_gap_target_max,
            pair_gap_beta_init=args.pair_gap_beta_init,
            pair_gap_beta_trainable=args.pair_gap_beta_trainable,
            pair_gap_zero_init=args.pair_gap_zero_init,
            pair_gap_penalty_warmup_epoch=args.pair_gap_penalty_warmup_epoch,
            pair_gap_penalty_ramp_epoch=args.pair_gap_penalty_ramp_epoch,

            pair_loss_type=args.pair_loss_type,
            pair_loss_target_transform=args.pair_loss_target_transform,
            pair_loss_warmup_epoch=args.pair_loss_warmup_epoch,
            pair_loss_ramp_epoch=args.pair_loss_ramp_epoch,

            node_loss_mode=args.node_loss_mode,
            node_loss_warmup_epoch=args.node_loss_warmup_epoch,
            node_loss_ramp_epoch=args.node_loss_ramp_epoch,
            stu_node_low_count_threshold=args.stu_node_low_count_threshold,

            use_stu_prior_reg=args.use_stu_prior_reg,
            stu_prior_reg_source=args.stu_prior_reg_source,
            stu_prior_reg_loss=args.stu_prior_reg_loss,
            stu_prior_reg_weight=args.stu_prior_reg_weight,
            stu_prior_reg_w_max=args.stu_prior_reg_w_max,
            stu_prior_reg_fusion=args.stu_prior_reg_fusion,
            stu_prior_reg_warmup_epoch=args.stu_prior_reg_warmup_epoch,
            stu_prior_reg_ramp_epoch=args.stu_prior_reg_ramp_epoch,
            stu_prior_reg_detach_prior=args.stu_prior_reg_detach_prior,
            stu_prior_reg_sigma=args.stu_prior_reg_sigma,
            stu_prior_reg_posterior_sigma=args.stu_prior_reg_posterior_sigma,

            use_student_kcd_align=args.use_student_kcd_align,
            student_kcd_align_lambda=args.student_kcd_align_lambda,
            student_kcd_align_temperature=args.student_kcd_align_temperature,
            student_kcd_align_dim=args.student_kcd_align_dim,
            student_kcd_align_hidden_dim=args.student_kcd_align_hidden_dim,
            student_kcd_align_dropout=args.student_kcd_align_dropout,
            student_kcd_align_fixed_semantic_teacher=args.student_kcd_align_fixed_semantic_teacher,
            student_kcd_align_local=args.student_kcd_align_local,
            student_kcd_align_local_k=args.student_kcd_align_local_k,
            student_kcd_align_local_weight=args.student_kcd_align_local_weight,
            student_kcd_align_local_diff_weight=args.student_kcd_align_local_diff_weight,
            student_kcd_align_count_aware=args.student_kcd_align_count_aware,
            student_kcd_align_count_w_min=args.student_kcd_align_count_w_min,
            student_kcd_align_count_w_max=args.student_kcd_align_count_w_max,
            student_kcd_align_warmup_epoch=args.student_kcd_align_warmup_epoch,
            student_kcd_align_ramp_epoch=args.student_kcd_align_ramp_epoch,

            use_item_kcd_align=args.use_item_kcd_align,
            item_kcd_align_lambda=args.item_kcd_align_lambda,
            item_kcd_align_temperature=args.item_kcd_align_temperature,
            item_kcd_align_dim=args.item_kcd_align_dim,
            item_kcd_align_hidden_dim=args.item_kcd_align_hidden_dim,
            item_kcd_align_dropout=args.item_kcd_align_dropout,
            item_kcd_align_fixed_semantic_teacher=args.item_kcd_align_fixed_semantic_teacher,
            item_kcd_align_local=args.item_kcd_align_local,
            item_kcd_align_local_k=args.item_kcd_align_local_k,
            item_kcd_align_local_weight=args.item_kcd_align_local_weight,
            item_kcd_align_local_diff_weight=args.item_kcd_align_local_diff_weight,
            item_kcd_align_count_aware=args.item_kcd_align_count_aware,
            item_kcd_align_count_w_min=args.item_kcd_align_count_w_min,
            item_kcd_align_count_w_max=args.item_kcd_align_count_w_max,
            item_kcd_align_warmup_epoch=args.item_kcd_align_warmup_epoch,
            item_kcd_align_ramp_epoch=args.item_kcd_align_ramp_epoch
        )


    elif model_arch in ["gddina", "dina_educdm"]:
        cdm = EduDINA(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            ste=args.dina_ste
        )

    elif model_arch == "dina":
        cdm = DINA(knowledge_n, item_n, user_n, log_name, best_model, ste=False)

    elif model_arch == "acd":
        cdm = ACD(knowledge_n, item_n, user_n, log_name, best_model)

    elif model_arch == "gen":
        cdm = NCD_gen(
            knowledge_n,
            item_n,
            user_n,
            log_name,
            best_model,
            usr_emb,
            itm_emb,
            stu_ratio,
            exer_ratio
        )

    elif model_arch == "con":
        cdm = NCD_con(
            knowledge_n,
            item_n,
            user_n,
            log_name,
            best_model,
            usr_emb,
            itm_emb,
            similar_students,
            similar_exercises
        )


    elif model_arch == "sem":

        cdm = NCD_sem(

            knowledge_n=knowledge_n,

            exer_n=item_n,

            student_n=user_n,

            log_name=log_name,

            best_model=best_model,

            student_semantics=sem_resources["student_semantics"],

            item_semantics=sem_resources["item_semantics"],

            student_kc_mastery=sem_resources["student_kc_mastery"],

            item_kc_requirements=sem_resources["item_kc_requirements"],

            student_reasoning=sem_resources["student_reasoning"],

            item_reasoning=sem_resources["item_reasoning"],

            student_error=sem_resources["student_error"],

            item_error=sem_resources["item_error"],

            student_traits=sem_resources["student_traits"],

            student_steps=sem_resources["student_steps"],

            item_steps=sem_resources["item_steps"],

            use_stu_sem=args.use_stu_sem,

            use_item_sem=args.use_item_sem,

            use_item_emb_sem=args.use_item_emb_sem,

            use_item_disc_sem=args.use_item_disc_sem,

            use_pair_gap=args.use_pair_gap,

            use_node_loss=args.use_node_loss,

            use_pair_loss=args.use_pair_loss,

            student_sem_fusion=args.student_sem_fusion,

            stu_alpha_init=args.stu_alpha_init,

            stu_alpha_trainable=args.stu_alpha_trainable,

            stu_gate_scale=args.stu_gate_scale,

            item_alpha_init=args.item_alpha_init,

            item_alpha_trainable=args.item_alpha_trainable,

            item_disc_alpha_init=args.item_disc_alpha_init,

            item_disc_alpha_trainable=args.item_disc_alpha_trainable,

            pair_gap_alpha_init=args.pair_gap_alpha_init,

            pair_gap_alpha_trainable=args.pair_gap_alpha_trainable,

            student_sem_inject_mode=args.student_sem_inject_mode,

            stu_stat_source=args.stu_stat_source,

            stu_stat_fusion=args.stu_stat_fusion,

            stu_stat_weight=args.stu_stat_weight,

            stu_stat_w_max=args.stu_stat_w_max,

            stu_emb_count_fusion=args.stu_emb_count_fusion,

            stu_emb_count_w_max=args.stu_emb_count_w_max,

            student_inter_count=student_inter_count,

            use_stu_node_loss=args.use_stu_node_loss,

            use_item_node_loss=args.use_item_node_loss,

            lambda_node=args.lambda_node,

            lambda_pair=args.lambda_pair,

            pair_gap_mode=args.pair_gap_mode,

            pair_gap_feature_mode=args.pair_gap_feature_mode,

            pair_gap_score_source=args.pair_gap_score_source,

            pair_gap_score_activation=args.pair_gap_score_activation,

            pair_gap_score_max=args.pair_gap_score_max,

            pair_gap_beta_init=args.pair_gap_beta_init,

            pair_gap_beta_trainable=args.pair_gap_beta_trainable,

            pair_gap_zero_init=args.pair_gap_zero_init,
            pair_gap_penalty_warmup_epoch=args.pair_gap_penalty_warmup_epoch,
            pair_gap_penalty_ramp_epoch=args.pair_gap_penalty_ramp_epoch,

            pair_loss_type=args.pair_loss_type,

            pair_loss_target_transform=args.pair_loss_target_transform,

            pair_loss_warmup_epoch=args.pair_loss_warmup_epoch,

            pair_loss_ramp_epoch=args.pair_loss_ramp_epoch,

            node_loss_mode=args.node_loss_mode,

            node_loss_warmup_epoch=args.node_loss_warmup_epoch,

            node_loss_ramp_epoch=args.node_loss_ramp_epoch,

            stu_node_low_count_threshold=args.stu_node_low_count_threshold

        )


    elif model_arch == "kan2cd":
        cdm = KAN2CD(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model
        )

    elif model_arch == "kan2cd_e_q":
        cdm = KAN2CDE_QKAN(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            num_branches=5
        )

    elif model_arch == "kan2cd_e_fast":
        cdm = KAN2CDE_FastKAN(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            num_branches=5
        )

    elif model_arch == "acd_sem":
        cdm = ACD_sem(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            student_semantics=sem_resources["student_semantics"],
            item_semantics=sem_resources["item_semantics"],
            student_kc_mastery=sem_resources["student_kc_mastery"],
            item_kc_requirements=sem_resources["item_kc_requirements"],
            student_reasoning=sem_resources["student_reasoning"],
            item_reasoning=sem_resources["item_reasoning"],
            student_error=sem_resources["student_error"],
            item_error=sem_resources["item_error"],
            student_traits=sem_resources["student_traits"],
            student_steps=sem_resources["student_steps"],
            item_steps=sem_resources["item_steps"],
        )

    elif model_arch == "kancd":
        cdm = KaNCD(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            mf_type="gmf",
            dim=knowledge_n
        )

    elif model_arch == "kancd_prism_cd":
        cdm = KaNCD_prism_cd(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,

            student_semantics=sem_resources["student_semantics"],
            item_semantics=sem_resources["item_semantics"],
            student_kc_mastery=sem_resources["student_kc_mastery"],
            item_kc_requirements=sem_resources["item_kc_requirements"],
            student_reasoning=sem_resources["student_reasoning"],
            item_reasoning=sem_resources["item_reasoning"],
            student_error=sem_resources["student_error"],
            item_error=sem_resources["item_error"],
            student_traits=sem_resources["student_traits"],
            student_steps=sem_resources["student_steps"],
            item_steps=sem_resources["item_steps"],
            warm_item_mask=None,
            item_base_mode="normal",
            mf_type="gmf",
            dim=knowledge_n,

            use_stu_sem=args.use_stu_sem,
            use_item_sem=args.use_item_sem,
            use_item_emb_sem=args.use_item_emb_sem,
            use_item_disc_sem=args.use_item_disc_sem,
            use_pair_gap=args.use_pair_gap,
            use_node_loss=args.use_node_loss,
            use_pair_loss=args.use_pair_loss,

            student_sem_fusion=args.student_sem_fusion,
            stu_alpha_init=args.stu_alpha_init,
            stu_alpha_trainable=args.stu_alpha_trainable,
            stu_gate_scale=args.stu_gate_scale,

            item_alpha_init=args.item_alpha_init,
            item_alpha_trainable=args.item_alpha_trainable,
            item_disc_alpha_init=args.item_disc_alpha_init,
            item_disc_alpha_trainable=args.item_disc_alpha_trainable,

            pair_gap_alpha_init=args.pair_gap_alpha_init,
            pair_gap_alpha_trainable=args.pair_gap_alpha_trainable,

            student_sem_inject_mode=args.student_sem_inject_mode,
            stu_stat_source=args.stu_stat_source,
            stu_stat_fusion=args.stu_stat_fusion,
            stu_stat_weight=args.stu_stat_weight,
            stu_stat_w_max=args.stu_stat_w_max,
            stu_emb_count_fusion=args.stu_emb_count_fusion,
            stu_emb_count_w_max=args.stu_emb_count_w_max,
            student_inter_count=student_inter_count,
            item_inter_count=item_inter_count,

            use_stu_node_loss=args.use_stu_node_loss,
            use_item_node_loss=args.use_item_node_loss,
            lambda_node=args.lambda_node,
            lambda_pair=args.lambda_pair,

            pair_gap_mode=args.pair_gap_mode,
            pair_gap_feature_mode=args.pair_gap_feature_mode,
            pair_gap_score_source=args.pair_gap_score_source,
            pair_gap_score_activation=args.pair_gap_score_activation,
            pair_gap_score_max=args.pair_gap_score_max,
            pair_gap_target_norm=args.pair_gap_target_norm,
            pair_gap_target_max=args.pair_gap_target_max,
            pair_gap_beta_init=args.pair_gap_beta_init,
            pair_gap_beta_trainable=args.pair_gap_beta_trainable,
            pair_gap_zero_init=args.pair_gap_zero_init,
            pair_gap_penalty_warmup_epoch=args.pair_gap_penalty_warmup_epoch,
            pair_gap_penalty_ramp_epoch=args.pair_gap_penalty_ramp_epoch,

            pair_loss_type=args.pair_loss_type,
            pair_loss_target_transform=args.pair_loss_target_transform,
            pair_loss_warmup_epoch=args.pair_loss_warmup_epoch,
            pair_loss_ramp_epoch=args.pair_loss_ramp_epoch,

            node_loss_mode=args.node_loss_mode,
            node_loss_warmup_epoch=args.node_loss_warmup_epoch,
            node_loss_ramp_epoch=args.node_loss_ramp_epoch,
            stu_node_low_count_threshold=args.stu_node_low_count_threshold,

            use_stu_prior_reg=args.use_stu_prior_reg,
            stu_prior_reg_source=args.stu_prior_reg_source,
            stu_prior_reg_loss=args.stu_prior_reg_loss,
            stu_prior_reg_weight=args.stu_prior_reg_weight,
            stu_prior_reg_w_max=args.stu_prior_reg_w_max,
            stu_prior_reg_fusion=args.stu_prior_reg_fusion,
            stu_prior_reg_warmup_epoch=args.stu_prior_reg_warmup_epoch,
            stu_prior_reg_ramp_epoch=args.stu_prior_reg_ramp_epoch,
            stu_prior_reg_detach_prior=args.stu_prior_reg_detach_prior,
            stu_prior_reg_sigma=args.stu_prior_reg_sigma,
            stu_prior_reg_posterior_sigma=args.stu_prior_reg_posterior_sigma,

            use_student_kcd_align=args.use_student_kcd_align,
            student_kcd_align_lambda=args.student_kcd_align_lambda,
            student_kcd_align_temperature=args.student_kcd_align_temperature,
            student_kcd_align_dim=args.student_kcd_align_dim,
            student_kcd_align_hidden_dim=args.student_kcd_align_hidden_dim,
            student_kcd_align_dropout=args.student_kcd_align_dropout,
            student_kcd_align_fixed_semantic_teacher=args.student_kcd_align_fixed_semantic_teacher,
            student_kcd_align_local=args.student_kcd_align_local,
            student_kcd_align_local_k=args.student_kcd_align_local_k,
            student_kcd_align_local_weight=args.student_kcd_align_local_weight,
            student_kcd_align_local_diff_weight=args.student_kcd_align_local_diff_weight,
            student_kcd_align_count_aware=args.student_kcd_align_count_aware,
            student_kcd_align_count_w_min=args.student_kcd_align_count_w_min,
            student_kcd_align_count_w_max=args.student_kcd_align_count_w_max,
            student_kcd_align_warmup_epoch=args.student_kcd_align_warmup_epoch,
            student_kcd_align_ramp_epoch=args.student_kcd_align_ramp_epoch,

            use_item_kcd_align=args.use_item_kcd_align,
            item_kcd_align_lambda=args.item_kcd_align_lambda,
            item_kcd_align_temperature=args.item_kcd_align_temperature,
            item_kcd_align_dim=args.item_kcd_align_dim,
            item_kcd_align_hidden_dim=args.item_kcd_align_hidden_dim,
            item_kcd_align_dropout=args.item_kcd_align_dropout,
            item_kcd_align_fixed_semantic_teacher=args.item_kcd_align_fixed_semantic_teacher,
            item_kcd_align_local=args.item_kcd_align_local,
            item_kcd_align_local_k=args.item_kcd_align_local_k,
            item_kcd_align_local_weight=args.item_kcd_align_local_weight,
            item_kcd_align_local_diff_weight=args.item_kcd_align_local_diff_weight,
            item_kcd_align_count_aware=args.item_kcd_align_count_aware,
            item_kcd_align_count_w_min=args.item_kcd_align_count_w_min,
            item_kcd_align_count_w_max=args.item_kcd_align_count_w_max,
            item_kcd_align_warmup_epoch=args.item_kcd_align_warmup_epoch,
            item_kcd_align_ramp_epoch=args.item_kcd_align_ramp_epoch,
        )

    elif model_arch == "kancd_sem":
        cdm = KaNCD_sem(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            student_semantics=sem_resources["student_semantics"],
            item_semantics=sem_resources["item_semantics"],
            student_kc_mastery=sem_resources["student_kc_mastery"],
            item_kc_requirements=sem_resources["item_kc_requirements"],
            student_reasoning=sem_resources["student_reasoning"],
            item_reasoning=sem_resources["item_reasoning"],
            student_error=sem_resources["student_error"],
            item_error=sem_resources["item_error"],
            student_traits=sem_resources["student_traits"],
            student_steps=sem_resources["student_steps"],
            item_steps=sem_resources["item_steps"],
            warm_item_mask=None,
            item_base_mode="normal",
            mf_type="gmf",
            dim=knowledge_n,
            use_stu_sem=args.use_stu_sem,
            use_item_sem=args.use_item_sem,
            use_item_emb_sem=args.use_item_emb_sem,
            use_item_disc_sem=args.use_item_disc_sem,
            use_pair_gap=args.use_pair_gap,
            use_node_loss=args.use_node_loss,
            use_pair_loss=args.use_pair_loss,
            student_sem_fusion=args.student_sem_fusion,
            stu_alpha_init=args.stu_alpha_init,
            stu_alpha_trainable=args.stu_alpha_trainable,
            stu_gate_scale=args.stu_gate_scale,
            item_alpha_init=args.item_alpha_init,
            item_alpha_trainable=args.item_alpha_trainable,
            item_disc_alpha_init=args.item_disc_alpha_init,
            item_disc_alpha_trainable=args.item_disc_alpha_trainable,
            pair_gap_alpha_init=args.pair_gap_alpha_init,
            pair_gap_alpha_trainable=args.pair_gap_alpha_trainable,
            student_sem_inject_mode=args.student_sem_inject_mode,
            stu_stat_source=args.stu_stat_source,
            stu_stat_fusion=args.stu_stat_fusion,
            stu_stat_weight=args.stu_stat_weight,
            stu_stat_w_max=args.stu_stat_w_max,
            stu_emb_count_fusion=args.stu_emb_count_fusion,
            stu_emb_count_w_max=args.stu_emb_count_w_max,
            student_inter_count=student_inter_count,
            use_stu_node_loss=args.use_stu_node_loss,
            use_item_node_loss=args.use_item_node_loss,
            lambda_node=args.lambda_node,
            lambda_pair=args.lambda_pair,
            pair_gap_mode=args.pair_gap_mode,
            pair_gap_feature_mode=args.pair_gap_feature_mode,
            pair_gap_score_source=args.pair_gap_score_source,
            pair_gap_score_activation=args.pair_gap_score_activation,
            pair_gap_score_max=args.pair_gap_score_max,
            pair_gap_target_norm=args.pair_gap_target_norm,
            pair_gap_target_max=args.pair_gap_target_max,
            pair_gap_beta_init=args.pair_gap_beta_init,
            pair_gap_beta_trainable=args.pair_gap_beta_trainable,
            pair_gap_zero_init=args.pair_gap_zero_init,
            pair_loss_type=args.pair_loss_type,
            pair_loss_target_transform=args.pair_loss_target_transform,
            pair_loss_warmup_epoch=args.pair_loss_warmup_epoch,
            pair_loss_ramp_epoch=args.pair_loss_ramp_epoch,
            node_loss_mode=args.node_loss_mode,
            node_loss_warmup_epoch=args.node_loss_warmup_epoch,
            node_loss_ramp_epoch=args.node_loss_ramp_epoch,
            stu_node_low_count_threshold=args.stu_node_low_count_threshold,

            use_stu_prior_reg=args.use_stu_prior_reg,
            stu_prior_reg_source=args.stu_prior_reg_source,
            stu_prior_reg_loss=args.stu_prior_reg_loss,
            stu_prior_reg_weight=args.stu_prior_reg_weight,
            stu_prior_reg_w_max=args.stu_prior_reg_w_max,
            stu_prior_reg_fusion=args.stu_prior_reg_fusion,
            stu_prior_reg_warmup_epoch=args.stu_prior_reg_warmup_epoch,
            stu_prior_reg_ramp_epoch=args.stu_prior_reg_ramp_epoch,
            stu_prior_reg_detach_prior=args.stu_prior_reg_detach_prior,
            stu_prior_reg_sigma=args.stu_prior_reg_sigma,
            stu_prior_reg_posterior_sigma=args.stu_prior_reg_posterior_sigma,

            use_student_kcd_align=args.use_student_kcd_align,
            student_kcd_align_lambda=args.student_kcd_align_lambda,
            student_kcd_align_temperature=args.student_kcd_align_temperature,
            student_kcd_align_dim=args.student_kcd_align_dim,
            student_kcd_align_hidden_dim=args.student_kcd_align_hidden_dim,
            student_kcd_align_dropout=args.student_kcd_align_dropout,
            student_kcd_align_fixed_semantic_teacher=args.student_kcd_align_fixed_semantic_teacher,
            student_kcd_align_local=args.student_kcd_align_local,
            student_kcd_align_local_k=args.student_kcd_align_local_k,
            student_kcd_align_local_weight=args.student_kcd_align_local_weight,
            student_kcd_align_local_diff_weight=args.student_kcd_align_local_diff_weight,
            student_kcd_align_count_aware=args.student_kcd_align_count_aware,
            student_kcd_align_count_w_min=args.student_kcd_align_count_w_min,
            student_kcd_align_count_w_max=args.student_kcd_align_count_w_max,
            student_kcd_align_warmup_epoch=args.student_kcd_align_warmup_epoch,
            student_kcd_align_ramp_epoch=args.student_kcd_align_ramp_epoch,

            use_item_kcd_align=args.use_item_kcd_align,
            item_kcd_align_lambda=args.item_kcd_align_lambda,
            item_kcd_align_temperature=args.item_kcd_align_temperature,
            item_kcd_align_dim=args.item_kcd_align_dim,
            item_kcd_align_hidden_dim=args.item_kcd_align_hidden_dim,
            item_kcd_align_dropout=args.item_kcd_align_dropout,
            item_kcd_align_fixed_semantic_teacher=args.item_kcd_align_fixed_semantic_teacher,
            item_kcd_align_local=args.item_kcd_align_local,
            item_kcd_align_local_k=args.item_kcd_align_local_k,
            item_kcd_align_local_weight=args.item_kcd_align_local_weight,
            item_kcd_align_local_diff_weight=args.item_kcd_align_local_diff_weight,
            item_kcd_align_count_aware=args.item_kcd_align_count_aware,
            item_kcd_align_count_w_min=args.item_kcd_align_count_w_min,
            item_kcd_align_count_w_max=args.item_kcd_align_count_w_max,
            item_kcd_align_warmup_epoch=args.item_kcd_align_warmup_epoch,
            item_kcd_align_ramp_epoch=args.item_kcd_align_ramp_epoch
        )

    elif model_arch == "orcdf":
        cdm = ORCDF(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            latent_dim=knowledge_n,
            gcn_layers=2,
            keep_prob=0.9,
            mode="all",
            flip_ratio=0.1,
            ssl_temp=0.8,
            ssl_weight=1e-2
        )

    elif model_arch == "orcdf_prism_cd":
        cdm = ORCDF_prism_cd(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            student_semantics=sem_resources["student_semantics"],
            item_semantics=sem_resources["item_semantics"],
            student_kc_mastery=sem_resources["student_kc_mastery"],
            item_kc_requirements=sem_resources["item_kc_requirements"],
            student_reasoning=sem_resources["student_reasoning"],
            item_reasoning=sem_resources["item_reasoning"],
            student_error=sem_resources["student_error"],
            item_error=sem_resources["item_error"],
            student_traits=sem_resources["student_traits"],
            student_steps=sem_resources["student_steps"],
            item_steps=sem_resources["item_steps"],
            latent_dim=knowledge_n,
            gcn_layers=2,
            keep_prob=0.9,
            mode="all",
            flip_ratio=0.1,
            ssl_temp=0.8,
            ssl_weight=1e-2,
            use_stu_sem=args.use_stu_sem,
            use_item_sem=args.use_item_sem,
            use_item_emb_sem=args.use_item_emb_sem,
            use_item_disc_sem=args.use_item_disc_sem,
            use_pair_gap=args.use_pair_gap,
            use_node_loss=args.use_node_loss,
            use_pair_loss=args.use_pair_loss,
            student_sem_fusion=args.student_sem_fusion,
            stu_alpha_init=args.stu_alpha_init,
            stu_alpha_trainable=args.stu_alpha_trainable,
            stu_gate_scale=args.stu_gate_scale,
            item_alpha_init=args.item_alpha_init,
            item_alpha_trainable=args.item_alpha_trainable,
            item_disc_alpha_init=args.item_disc_alpha_init,
            item_disc_alpha_trainable=args.item_disc_alpha_trainable,
            pair_gap_alpha_init=args.pair_gap_alpha_init,
            pair_gap_alpha_trainable=args.pair_gap_alpha_trainable,
            student_sem_inject_mode=args.student_sem_inject_mode,
            stu_stat_source=args.stu_stat_source,
            stu_stat_fusion=args.stu_stat_fusion,
            stu_stat_weight=args.stu_stat_weight,
            stu_stat_w_max=args.stu_stat_w_max,
            stu_emb_count_fusion=args.stu_emb_count_fusion,
            stu_emb_count_w_max=args.stu_emb_count_w_max,
            student_inter_count=student_inter_count,
            item_inter_count=item_inter_count,
            use_stu_node_loss=args.use_stu_node_loss,
            use_item_node_loss=args.use_item_node_loss,
            lambda_node=args.lambda_node,
            lambda_pair=args.lambda_pair,
            pair_gap_mode=args.pair_gap_mode,
            pair_gap_feature_mode=args.pair_gap_feature_mode,
            pair_gap_score_source=args.pair_gap_score_source,
            pair_gap_score_activation=args.pair_gap_score_activation,
            pair_gap_score_max=args.pair_gap_score_max,
            pair_gap_target_norm=args.pair_gap_target_norm,
            pair_gap_target_max=args.pair_gap_target_max,
            pair_gap_beta_init=args.pair_gap_beta_init,
            pair_gap_beta_trainable=args.pair_gap_beta_trainable,
            pair_gap_zero_init=args.pair_gap_zero_init,
            pair_gap_penalty_warmup_epoch=args.pair_gap_penalty_warmup_epoch,
            pair_gap_penalty_ramp_epoch=args.pair_gap_penalty_ramp_epoch,
            pair_loss_type=args.pair_loss_type,
            pair_loss_target_transform=args.pair_loss_target_transform,
            pair_loss_warmup_epoch=args.pair_loss_warmup_epoch,
            pair_loss_ramp_epoch=args.pair_loss_ramp_epoch,
            node_loss_mode=args.node_loss_mode,
            node_loss_warmup_epoch=args.node_loss_warmup_epoch,
            node_loss_ramp_epoch=args.node_loss_ramp_epoch,
            stu_node_low_count_threshold=args.stu_node_low_count_threshold,
            use_stu_prior_reg=args.use_stu_prior_reg,
            stu_prior_reg_source=args.stu_prior_reg_source,
            stu_prior_reg_loss=args.stu_prior_reg_loss,
            stu_prior_reg_weight=args.stu_prior_reg_weight,
            stu_prior_reg_w_max=args.stu_prior_reg_w_max,
            stu_prior_reg_fusion=args.stu_prior_reg_fusion,
            stu_prior_reg_warmup_epoch=args.stu_prior_reg_warmup_epoch,
            stu_prior_reg_ramp_epoch=args.stu_prior_reg_ramp_epoch,
            stu_prior_reg_detach_prior=args.stu_prior_reg_detach_prior,
            stu_prior_reg_sigma=args.stu_prior_reg_sigma,
            stu_prior_reg_posterior_sigma=args.stu_prior_reg_posterior_sigma,
            use_student_kcd_align=args.use_student_kcd_align,
            student_kcd_align_lambda=args.student_kcd_align_lambda,
            student_kcd_align_temperature=args.student_kcd_align_temperature,
            student_kcd_align_dim=args.student_kcd_align_dim,
            student_kcd_align_hidden_dim=args.student_kcd_align_hidden_dim,
            student_kcd_align_dropout=args.student_kcd_align_dropout,
            student_kcd_align_fixed_semantic_teacher=args.student_kcd_align_fixed_semantic_teacher,
            student_kcd_align_local=args.student_kcd_align_local,
            student_kcd_align_local_k=args.student_kcd_align_local_k,
            student_kcd_align_local_weight=args.student_kcd_align_local_weight,
            student_kcd_align_local_diff_weight=args.student_kcd_align_local_diff_weight,
            student_kcd_align_count_aware=args.student_kcd_align_count_aware,
            student_kcd_align_count_w_min=args.student_kcd_align_count_w_min,
            student_kcd_align_count_w_max=args.student_kcd_align_count_w_max,
            student_kcd_align_warmup_epoch=args.student_kcd_align_warmup_epoch,
            student_kcd_align_ramp_epoch=args.student_kcd_align_ramp_epoch,
            use_item_kcd_align=args.use_item_kcd_align,
            item_kcd_align_lambda=args.item_kcd_align_lambda,
            item_kcd_align_temperature=args.item_kcd_align_temperature,
            item_kcd_align_dim=args.item_kcd_align_dim,
            item_kcd_align_hidden_dim=args.item_kcd_align_hidden_dim,
            item_kcd_align_dropout=args.item_kcd_align_dropout,
            item_kcd_align_fixed_semantic_teacher=args.item_kcd_align_fixed_semantic_teacher,
            item_kcd_align_local=args.item_kcd_align_local,
            item_kcd_align_local_k=args.item_kcd_align_local_k,
            item_kcd_align_local_weight=args.item_kcd_align_local_weight,
            item_kcd_align_local_diff_weight=args.item_kcd_align_local_diff_weight,
            item_kcd_align_count_aware=args.item_kcd_align_count_aware,
            item_kcd_align_count_w_min=args.item_kcd_align_count_w_min,
            item_kcd_align_count_w_max=args.item_kcd_align_count_w_max,
            item_kcd_align_warmup_epoch=args.item_kcd_align_warmup_epoch,
            item_kcd_align_ramp_epoch=args.item_kcd_align_ramp_epoch
        )

    elif model_arch == "dmc_strict":
        cdm = DMC_STRICT(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            dim=knowledge_n
        )

    elif model_arch == "dmc_prism_cd":
        cdm = DMC_prism_cd(
            knowledge_n=knowledge_n,
            exer_n=item_n,
            student_n=user_n,
            log_name=log_name,
            best_model=best_model,
            student_semantics=sem_resources["student_semantics"],
            item_semantics=sem_resources["item_semantics"],
            student_kc_mastery=sem_resources["student_kc_mastery"],
            item_kc_requirements=sem_resources["item_kc_requirements"],
            student_reasoning=sem_resources["student_reasoning"],
            item_reasoning=sem_resources["item_reasoning"],
            student_error=sem_resources["student_error"],
            item_error=sem_resources["item_error"],
            student_traits=sem_resources["student_traits"],
            student_steps=sem_resources["student_steps"],
            item_steps=sem_resources["item_steps"],
            dim=knowledge_n,
            use_stu_sem=args.use_stu_sem,
            use_item_sem=args.use_item_sem,
            use_item_emb_sem=args.use_item_emb_sem,
            use_item_disc_sem=args.use_item_disc_sem,
            use_pair_gap=args.use_pair_gap,
            use_node_loss=args.use_node_loss,
            use_pair_loss=args.use_pair_loss,
            student_sem_fusion=args.student_sem_fusion,
            stu_alpha_init=args.stu_alpha_init,
            stu_alpha_trainable=args.stu_alpha_trainable,
            stu_gate_scale=args.stu_gate_scale,
            item_alpha_init=args.item_alpha_init,
            item_alpha_trainable=args.item_alpha_trainable,
            item_disc_alpha_init=args.item_disc_alpha_init,
            item_disc_alpha_trainable=args.item_disc_alpha_trainable,
            pair_gap_alpha_init=args.pair_gap_alpha_init,
            pair_gap_alpha_trainable=args.pair_gap_alpha_trainable,
            student_sem_inject_mode=args.student_sem_inject_mode,
            stu_stat_source=args.stu_stat_source,
            stu_stat_fusion=args.stu_stat_fusion,
            stu_stat_weight=args.stu_stat_weight,
            stu_stat_w_max=args.stu_stat_w_max,
            stu_emb_count_fusion=args.stu_emb_count_fusion,
            stu_emb_count_w_max=args.stu_emb_count_w_max,
            student_inter_count=student_inter_count,
            item_inter_count=item_inter_count,
            use_stu_node_loss=args.use_stu_node_loss,
            use_item_node_loss=args.use_item_node_loss,
            lambda_node=args.lambda_node,
            lambda_pair=args.lambda_pair,
            pair_gap_mode=args.pair_gap_mode,
            pair_gap_feature_mode=args.pair_gap_feature_mode,
            pair_gap_score_source=args.pair_gap_score_source,
            pair_gap_score_activation=args.pair_gap_score_activation,
            pair_gap_score_max=args.pair_gap_score_max,
            pair_gap_target_norm=args.pair_gap_target_norm,
            pair_gap_target_max=args.pair_gap_target_max,
            pair_gap_beta_init=args.pair_gap_beta_init,
            pair_gap_beta_trainable=args.pair_gap_beta_trainable,
            pair_gap_zero_init=args.pair_gap_zero_init,
            pair_gap_penalty_warmup_epoch=args.pair_gap_penalty_warmup_epoch,
            pair_gap_penalty_ramp_epoch=args.pair_gap_penalty_ramp_epoch,
            pair_loss_type=args.pair_loss_type,
            pair_loss_target_transform=args.pair_loss_target_transform,
            pair_loss_warmup_epoch=args.pair_loss_warmup_epoch,
            pair_loss_ramp_epoch=args.pair_loss_ramp_epoch,
            node_loss_mode=args.node_loss_mode,
            node_loss_warmup_epoch=args.node_loss_warmup_epoch,
            node_loss_ramp_epoch=args.node_loss_ramp_epoch,
            stu_node_low_count_threshold=args.stu_node_low_count_threshold,
            use_stu_prior_reg=args.use_stu_prior_reg,
            stu_prior_reg_source=args.stu_prior_reg_source,
            stu_prior_reg_loss=args.stu_prior_reg_loss,
            stu_prior_reg_weight=args.stu_prior_reg_weight,
            stu_prior_reg_w_max=args.stu_prior_reg_w_max,
            stu_prior_reg_fusion=args.stu_prior_reg_fusion,
            stu_prior_reg_warmup_epoch=args.stu_prior_reg_warmup_epoch,
            stu_prior_reg_ramp_epoch=args.stu_prior_reg_ramp_epoch,
            stu_prior_reg_detach_prior=args.stu_prior_reg_detach_prior,
            stu_prior_reg_sigma=args.stu_prior_reg_sigma,
            stu_prior_reg_posterior_sigma=args.stu_prior_reg_posterior_sigma,
            use_student_kcd_align=args.use_student_kcd_align,
            student_kcd_align_lambda=args.student_kcd_align_lambda,
            student_kcd_align_temperature=args.student_kcd_align_temperature,
            student_kcd_align_dim=args.student_kcd_align_dim,
            student_kcd_align_hidden_dim=args.student_kcd_align_hidden_dim,
            student_kcd_align_dropout=args.student_kcd_align_dropout,
            student_kcd_align_fixed_semantic_teacher=args.student_kcd_align_fixed_semantic_teacher,
            student_kcd_align_local=args.student_kcd_align_local,
            student_kcd_align_local_k=args.student_kcd_align_local_k,
            student_kcd_align_local_weight=args.student_kcd_align_local_weight,
            student_kcd_align_local_diff_weight=args.student_kcd_align_local_diff_weight,
            student_kcd_align_count_aware=args.student_kcd_align_count_aware,
            student_kcd_align_count_w_min=args.student_kcd_align_count_w_min,
            student_kcd_align_count_w_max=args.student_kcd_align_count_w_max,
            student_kcd_align_warmup_epoch=args.student_kcd_align_warmup_epoch,
            student_kcd_align_ramp_epoch=args.student_kcd_align_ramp_epoch,
            use_item_kcd_align=args.use_item_kcd_align,
            item_kcd_align_lambda=args.item_kcd_align_lambda,
            item_kcd_align_temperature=args.item_kcd_align_temperature,
            item_kcd_align_dim=args.item_kcd_align_dim,
            item_kcd_align_hidden_dim=args.item_kcd_align_hidden_dim,
            item_kcd_align_dropout=args.item_kcd_align_dropout,
            item_kcd_align_fixed_semantic_teacher=args.item_kcd_align_fixed_semantic_teacher,
            item_kcd_align_local=args.item_kcd_align_local,
            item_kcd_align_local_k=args.item_kcd_align_local_k,
            item_kcd_align_local_weight=args.item_kcd_align_local_weight,
            item_kcd_align_local_diff_weight=args.item_kcd_align_local_diff_weight,
            item_kcd_align_count_aware=args.item_kcd_align_count_aware,
            item_kcd_align_count_w_min=args.item_kcd_align_count_w_min,
            item_kcd_align_count_w_max=args.item_kcd_align_count_w_max,
            item_kcd_align_warmup_epoch=args.item_kcd_align_warmup_epoch,
            item_kcd_align_ramp_epoch=args.item_kcd_align_ramp_epoch
        )


    else:
        raise ValueError(f"Unknown model-name: {model_arch}")

    train_with_optional_early_stop(
        cdm=cdm,
        train_set=train_set,
        valid_set=valid_set,
        epoch=epoch,
        device=device,
        learning_rate=learning_rate,
        early_stop=args.early_stop,
        patience=args.patience,
        min_delta=args.min_delta,
        monitor=args.monitor
    )

    if os.path.exists(best_model):
        log(f"loading best model from {best_model}")
        cdm.load(best_model)
    else:
        log(f"best model not found: {best_model}, using current model parameters.")

    auc, accuracy, rmse = cdm.eval(
        test_set,
        device=device,
        save=True
    )

    log("on test data: auc: %.6f, accuracy: %.6f, rmse: %.6f" % (auc, accuracy, rmse))
