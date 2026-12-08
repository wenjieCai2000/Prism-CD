import os
import time
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from EduCDM_local import CDM
from EduCDM import KaNCD as EduKaNCD
from student_kcd_align import StudentKCDAlign, StudentKCDAlignConfig
from item_kcd_align import ItemKCDAlign, ItemKCDAlignConfig


def cosine_mse_loss(x, y):
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    cos = 1.0 - (x * y).sum(dim=-1)
    mse = F.mse_loss(x, y, reduction="none").mean(dim=-1)
    return (cos + mse).mean()


def cosine_mse_loss_per_sample(x, y):
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    cos = 1.0 - (x * y).sum(dim=-1)
    mse = F.mse_loss(x, y, reduction="none").mean(dim=-1)
    return cos + mse


class PosLinear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)


class StudentSemanticEncoder(nn.Module):
    def __init__(self, stu_sem_dim, emb_dim, sem_hidden=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(stu_sem_dim, sem_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(sem_hidden, sem_hidden),
            nn.ReLU()
        )
        self.to_stu_emb = nn.Linear(sem_hidden, emb_dim)

    def forward(self, x):
        h = self.backbone(x)
        delta_stu_emb = self.to_stu_emb(h)
        return h, delta_stu_emb


class ItemSemanticEncoder(nn.Module):
    def __init__(self, item_sem_dim, emb_dim, sem_hidden=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(item_sem_dim, sem_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(sem_hidden, sem_hidden),
            nn.ReLU()
        )
        self.to_exer_emb = nn.Linear(sem_hidden, emb_dim)
        self.to_disc = nn.Linear(sem_hidden, 1)

    def forward(self, x):
        h = self.backbone(x)
        delta_exer_emb = self.to_exer_emb(h)
        delta_disc = self.to_disc(h)
        return h, delta_exer_emb, delta_disc


class PairGapEncoder(nn.Module):
    """
    Pair-level semantic gap encoder.

    Backward compatible:
      - to_disc keeps the old path: pair_gap -> delta_disc_gap -> discrimination.
      - to_gap_score keeps the old one-sided relative-difficulty score.

    Match-risk path:
      - to_match_score predicts a non-negative compatibility/easiness score.
      - to_risk_score predicts a non-negative mismatch/risk score.
      - The final signed correction is computed in KaNCDPrismCDNet:
            delta = tanh(match_score - risk_score)
            logit_final = logit_base + gamma * delta
    """
    def __init__(self, gap_dim, sem_hidden=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(gap_dim, sem_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(sem_hidden, sem_hidden),
            nn.ReLU()
        )

        self.to_disc = nn.Linear(sem_hidden, 1)
        self.to_gap_score = nn.Sequential(
            nn.Linear(sem_hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.to_match_score = nn.Sequential(
            nn.Linear(sem_hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.to_risk_score = nn.Sequential(
            nn.Linear(sem_hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        h = self.backbone(x)
        delta_disc = self.to_disc(h)
        gap_score_raw = self.to_gap_score(h).view(-1)
        match_score_raw = self.to_match_score(h).view(-1)
        risk_score_raw = self.to_risk_score(h).view(-1)
        return h, delta_disc, gap_score_raw, match_score_raw, risk_score_raw


class KaNCDPrismCDNet(nn.Module):
    def __init__(
        self,
        knowledge_n,
        exer_n,
        student_n,
        student_semantics,
        item_semantics,
        student_kc_mastery,
        item_kc_requirements,
        student_reasoning,
        item_reasoning,
        student_error,
        item_error,
        student_traits,
        student_steps,
        item_steps,
        warm_item_mask=None,
        item_base_mode="normal",
        cold_student_mask=None,
        student_base_mode="warm_only",
        cold_student_sem_mode="normal",
        mf_type="gmf",
        dim=None,
        sem_hidden=128,
        use_stu_sem=True,
        use_item_sem=True,
        use_item_emb_sem=None,
        use_item_disc_sem=None,
        use_pair_gap=True,
        use_node_loss=True,
        use_pair_loss=True,
        student_sem_fusion="residual",
        stu_alpha_init=0.5,
        stu_alpha_trainable=True,
        stu_gate_scale=0.1,
        item_alpha_init=0.5,
        item_alpha_trainable=True,
        item_disc_alpha_init=0.3,
        item_disc_alpha_trainable=True,
        pair_gap_alpha_init=0.7,
        pair_gap_alpha_trainable=True,

        # Student-side semantic routing.
        student_sem_inject_mode="emb",
        stu_stat_source="kc_mastery",
        stu_stat_fusion="fixed",
        stu_stat_weight=0.05,
        stu_stat_w_max=0.10,
        stu_emb_count_fusion="count_sqrt",
        stu_emb_count_w_max=1.0,
        student_inter_count=None,
        item_inter_count=None,

        # Split node loss and auxiliary weights.
        use_stu_node_loss=None,
        use_item_node_loss=None,
        lambda_node=0.05,
        lambda_pair=0.10,

        # NEW: pair-gap path control.
        pair_gap_mode="disc",
        pair_gap_feature_mode="legacy",
        pair_gap_score_source="mlp",
        pair_gap_score_activation="raw",
        pair_gap_score_max=5.0,
        pair_gap_target_norm="batch_zscore",
        pair_gap_target_max=3.0,
        pair_gap_beta_init=0.005,
        pair_gap_beta_trainable=False,
        pair_gap_zero_init=False,
        pair_gap_penalty_warmup_epoch=0,
        pair_gap_penalty_ramp_epoch=0,

        # NEW: pair-loss control.
        pair_loss_type="mse",
        pair_loss_target_transform="none",
        pair_loss_warmup_epoch=0,
        pair_loss_ramp_epoch=0,

        # NEW: node-loss control.
        node_loss_mode="legacy",
        node_loss_warmup_epoch=0,
        node_loss_ramp_epoch=0,
        stu_node_low_count_threshold=-1,
        # Bayesian-style student prior regularization.
        # Does not modify prediction state; adds count-aware prior/posterior aux loss.
        use_stu_prior_reg=False,
        stu_prior_reg_source="kc_mastery",
        stu_prior_reg_loss="kl",
        stu_prior_reg_weight=1.0,
        stu_prior_reg_w_max=0.10,
        stu_prior_reg_fusion="count_sqrt",
        stu_prior_reg_warmup_epoch=0,
        stu_prior_reg_ramp_epoch=0,
        stu_prior_reg_detach_prior=True,
        stu_prior_reg_sigma=1.0,
        stu_prior_reg_posterior_sigma=1.0,
        # Student-only KCD-Beh alignment.
        use_student_kcd_align=False,
        student_kcd_align_lambda=0.02,
        student_kcd_align_temperature=0.1,
        student_kcd_align_dim=64,
        student_kcd_align_hidden_dim=128,
        student_kcd_align_dropout=0.2,
        student_kcd_align_fixed_semantic_teacher=True,
        student_kcd_align_local=False,
        student_kcd_align_local_k=20,
        student_kcd_align_local_weight=0.5,
        student_kcd_align_local_diff_weight=0.5,
        student_kcd_align_count_aware=False,
        student_kcd_align_count_w_min=0.5,
        student_kcd_align_count_w_max=2.0,
        student_kcd_align_warmup_epoch=3,
        student_kcd_align_ramp_epoch=5,
        # Item-only KCD-Beh alignment.
        use_item_kcd_align=False,
        item_kcd_align_lambda=0.01,
        item_kcd_align_temperature=0.1,
        item_kcd_align_dim=64,
        item_kcd_align_hidden_dim=128,
        item_kcd_align_dropout=0.2,
        item_kcd_align_fixed_semantic_teacher=True,
        item_kcd_align_local=False,
        item_kcd_align_local_k=20,
        item_kcd_align_local_weight=0.5,
        item_kcd_align_local_diff_weight=0.5,
        item_kcd_align_count_aware=False,
        item_kcd_align_count_w_min=0.5,
        item_kcd_align_count_w_max=2.0,
        item_kcd_align_warmup_epoch=3,
        item_kcd_align_ramp_epoch=5,
    ):
        super().__init__()

        self.knowledge_n = int(knowledge_n)
        self.exer_n = int(exer_n)
        self.student_n = int(student_n)
        self.emb_dim = int(dim) if dim is not None else int(knowledge_n)

        self.mf_type = mf_type
        self.item_base_mode = item_base_mode
        self.student_base_mode = student_base_mode
        self.cold_student_sem_mode = cold_student_sem_mode

        self.use_stu_sem = bool(use_stu_sem)

        base_use_item_sem = bool(use_item_sem)
        if use_item_emb_sem is None:
            use_item_emb_sem = base_use_item_sem
        if use_item_disc_sem is None:
            use_item_disc_sem = base_use_item_sem

        self.use_item_emb_sem = bool(use_item_emb_sem)
        self.use_item_disc_sem = bool(use_item_disc_sem)
        self.use_item_sem = self.use_item_emb_sem or self.use_item_disc_sem

        self.use_pair_gap = bool(use_pair_gap)
        self.use_node_loss = bool(use_node_loss)
        self.use_pair_loss = bool(use_pair_loss)

        self.use_stu_node_loss = bool(use_node_loss) if use_stu_node_loss is None else bool(use_stu_node_loss)
        self.use_item_node_loss = bool(use_node_loss) if use_item_node_loss is None else bool(use_item_node_loss)

        self.lambda_node = float(lambda_node)
        self.lambda_pair = float(lambda_pair)

        self.student_sem_fusion = student_sem_fusion
        self.stu_gate_scale = float(stu_gate_scale)

        if self.student_sem_fusion not in ["residual", "gate"]:
            raise ValueError(f"Unsupported student_sem_fusion: {self.student_sem_fusion}")

        self.student_sem_inject_mode = str(student_sem_inject_mode).lower()
        valid_student_modes = [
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
        ]

        if self.student_sem_inject_mode not in valid_student_modes:
            raise ValueError(
                f"Unsupported student_sem_inject_mode: {self.student_sem_inject_mode}. "
                f"Valid modes are: {valid_student_modes}"
            )

        self.stu_stat_source = str(stu_stat_source).lower()
        if self.stu_stat_source not in ["kc_mastery", "sem_mlp"]:
            raise ValueError(f"Unsupported stu_stat_source: {self.stu_stat_source}")

        self.stu_stat_fusion = str(stu_stat_fusion).lower()
        if self.stu_stat_fusion not in ["fixed", "count_sqrt", "learnable"]:
            raise ValueError(f"Unsupported stu_stat_fusion: {self.stu_stat_fusion}")

        self.stu_stat_weight = float(stu_stat_weight)
        self.stu_stat_w_max = float(stu_stat_w_max)

        self.stu_emb_count_fusion = str(stu_emb_count_fusion).lower()
        if self.stu_emb_count_fusion not in ["fixed", "count_sqrt"]:
            raise ValueError(f"Unsupported stu_emb_count_fusion: {self.stu_emb_count_fusion}")
        self.stu_emb_count_w_max = float(stu_emb_count_w_max)

        # Pair-gap new switches. Defaults keep old behavior.
        self.pair_gap_mode = str(pair_gap_mode).lower()
        if self.pair_gap_mode not in ["disc", "disc_gate", "logit_penalty", "logit_gate", "both", "logit_match_risk", "logit_match_risk_gate", "logit_match_risk_center", "logit_match_risk_center_gate", "none"]:
            raise ValueError(f"Unsupported pair_gap_mode: {self.pair_gap_mode}")

        self.pair_gap_feature_mode = str(pair_gap_feature_mode).lower()
        if self.pair_gap_feature_mode not in ["legacy", "safe", "safe_error", "lmcd"]:
            raise ValueError(f"Unsupported pair_gap_feature_mode: {self.pair_gap_feature_mode}")

        self.pair_gap_score_source = str(pair_gap_score_source).lower()
        if self.pair_gap_score_source not in ["mlp", "heuristic"]:
            raise ValueError(f"Unsupported pair_gap_score_source: {self.pair_gap_score_source}")

        self.pair_gap_score_activation = str(pair_gap_score_activation).lower()
        if self.pair_gap_score_activation not in ["raw", "softplus", "sigmoid", "softplus_clamp"]:
            raise ValueError(f"Unsupported pair_gap_score_activation: {self.pair_gap_score_activation}")

        self.pair_gap_score_max = float(pair_gap_score_max)

        self.pair_gap_target_norm = str(pair_gap_target_norm).lower()
        if self.pair_gap_target_norm not in ["batch_zscore", "raw", "raw_clamp", "batch_minmax"]:
            raise ValueError(f"Unsupported pair_gap_target_norm: {self.pair_gap_target_norm}")
        self.pair_gap_target_max = float(pair_gap_target_max)

        self.pair_gap_beta_init = float(pair_gap_beta_init)
        self.pair_gap_beta_trainable = bool(pair_gap_beta_trainable)
        self.pair_gap_zero_init = bool(pair_gap_zero_init)
        self.pair_gap_penalty_warmup_epoch = int(pair_gap_penalty_warmup_epoch)
        self.pair_gap_penalty_ramp_epoch = int(pair_gap_penalty_ramp_epoch)

        self.pair_loss_type = str(pair_loss_type).lower()
        if self.pair_loss_type not in ["mse", "smooth_l1", "rank"]:
            raise ValueError(f"Unsupported pair_loss_type: {self.pair_loss_type}")

        self.pair_loss_target_transform = str(pair_loss_target_transform).lower()
        if self.pair_loss_target_transform not in ["none", "sigmoid", "batch_minmax"]:
            raise ValueError(f"Unsupported pair_loss_target_transform: {self.pair_loss_target_transform}")

        self.pair_loss_warmup_epoch = int(pair_loss_warmup_epoch)
        self.pair_loss_ramp_epoch = int(pair_loss_ramp_epoch)

        self.node_loss_mode = str(node_loss_mode).lower()
        if self.node_loss_mode not in ["legacy", "item_adapter", "off"]:
            raise ValueError(f"Unsupported node_loss_mode: {self.node_loss_mode}")

        self.node_loss_warmup_epoch = int(node_loss_warmup_epoch)
        self.node_loss_ramp_epoch = int(node_loss_ramp_epoch)
        self.stu_node_low_count_threshold = int(stu_node_low_count_threshold)

        # Bayesian-style student prior regularization. Unlike stat_prior
        # interpolation, this keeps theta/stat used by prediction unchanged and
        # only regularizes the learned posterior state through aux_total.
        self.use_stu_prior_reg = bool(use_stu_prior_reg)
        self.lambda_stu_prior = float(stu_prior_reg_weight)
        self.stu_prior_reg_source = str(stu_prior_reg_source).lower()
        if self.stu_prior_reg_source not in ["kc_mastery", "sem_mlp"]:
            raise ValueError(f"Unsupported stu_prior_reg_source: {self.stu_prior_reg_source}")
        self.stu_prior_reg_loss = str(stu_prior_reg_loss).lower()
        if self.stu_prior_reg_loss not in ["kl", "l2"]:
            raise ValueError(f"Unsupported stu_prior_reg_loss: {self.stu_prior_reg_loss}")
        self.stu_prior_reg_weight = float(stu_prior_reg_weight)
        self.stu_prior_reg_w_max = float(stu_prior_reg_w_max)
        self.stu_prior_reg_fusion = str(stu_prior_reg_fusion).lower()
        if self.stu_prior_reg_fusion not in ["fixed", "count_sqrt"]:
            raise ValueError(f"Unsupported stu_prior_reg_fusion: {self.stu_prior_reg_fusion}")
        self.stu_prior_reg_warmup_epoch = int(stu_prior_reg_warmup_epoch)
        self.stu_prior_reg_ramp_epoch = int(stu_prior_reg_ramp_epoch)
        self.stu_prior_reg_detach_prior = bool(stu_prior_reg_detach_prior)
        self.stu_prior_reg_sigma = float(stu_prior_reg_sigma)
        self.stu_prior_reg_posterior_sigma = float(stu_prior_reg_posterior_sigma)

        self.prednet_input_len = self.knowledge_n
        self.prednet_len1 = 256
        self.prednet_len2 = 128

        self.register_buffer("student_semantics", torch.tensor(student_semantics, dtype=torch.float32))
        self.register_buffer("item_semantics", torch.tensor(item_semantics, dtype=torch.float32))
        self.register_buffer("student_kc_mastery", torch.tensor(student_kc_mastery, dtype=torch.float32))
        self.register_buffer("item_kc_requirements", torch.tensor(item_kc_requirements, dtype=torch.float32))
        self.register_buffer("student_reasoning", torch.tensor(student_reasoning, dtype=torch.float32))
        self.register_buffer("item_reasoning", torch.tensor(item_reasoning, dtype=torch.float32))
        self.register_buffer("student_error", torch.tensor(student_error, dtype=torch.float32))
        self.register_buffer("item_error", torch.tensor(item_error, dtype=torch.float32))
        self.register_buffer("student_traits", torch.tensor(student_traits, dtype=torch.float32))
        self.register_buffer("student_steps", torch.tensor(student_steps, dtype=torch.float32))
        self.register_buffer("item_steps", torch.tensor(item_steps, dtype=torch.float32))

        if student_inter_count is None:
            student_inter_count = np.ones((self.student_n,), dtype=np.float32)
        else:
            student_inter_count = np.asarray(student_inter_count, dtype=np.float32)
            if student_inter_count.shape[0] != self.student_n:
                raise ValueError(
                    f"student_inter_count length mismatch: got {student_inter_count.shape[0]}, "
                    f"expected {self.student_n}"
                )

        self.register_buffer("student_inter_count", torch.tensor(student_inter_count, dtype=torch.float32))

        # Student-only KCD-Beh alignment switches.
        if item_inter_count is None:
            item_inter_count = np.ones((self.exer_n,), dtype=np.float32)
        else:
            item_inter_count = np.asarray(item_inter_count, dtype=np.float32)
            if item_inter_count.shape[0] != self.exer_n:
                raise ValueError(
                    f"item_inter_count length mismatch: got {item_inter_count.shape[0]}, "
                    f"expected {self.exer_n}"
                )
        self.register_buffer("item_inter_count", torch.tensor(item_inter_count, dtype=torch.float32))

        # This path does not directly
        # inject semantics into prediction; it only adds an auxiliary contrastive
        # loss between external student semantics and learned student behavior
        # representation.
        self.use_student_kcd_align = bool(use_student_kcd_align)
        self.student_kcd_align_lambda = float(student_kcd_align_lambda)
        self.student_kcd_align_warmup_epoch = int(student_kcd_align_warmup_epoch)
        self.student_kcd_align_ramp_epoch = int(student_kcd_align_ramp_epoch)
        self.student_kcd_align = None

        self.use_item_kcd_align = bool(use_item_kcd_align)
        self.item_kcd_align_lambda = float(item_kcd_align_lambda)
        self.item_kcd_align_warmup_epoch = int(item_kcd_align_warmup_epoch)
        self.item_kcd_align_ramp_epoch = int(item_kcd_align_ramp_epoch)
        self.item_kcd_align = None


        if warm_item_mask is None:
            warm_item_mask = np.ones((self.exer_n,), dtype=np.float32)
        else:
            warm_item_mask = np.asarray(warm_item_mask, dtype=np.float32)
            if warm_item_mask.shape[0] != self.exer_n:
                raise ValueError(
                    f"warm_item_mask length mismatch: got {warm_item_mask.shape[0]}, expected {self.exer_n}"
                )

        self.register_buffer("warm_item_mask", torch.tensor(warm_item_mask, dtype=torch.float32))

        if cold_student_mask is None:
            cold_student_mask = np.ones((self.student_n,), dtype=np.float32)
        else:
            cold_student_mask = np.asarray(cold_student_mask, dtype=np.float32)
            if cold_student_mask.shape[0] != self.student_n:
                raise ValueError(
                    f"cold_student_mask length mismatch: got {cold_student_mask.shape[0]}, expected {self.student_n}"
                )

        self.register_buffer("cold_student_mask", torch.tensor(cold_student_mask, dtype=torch.float32))

        if self.item_base_mode not in ["normal", "warm_only"]:
            raise ValueError(f"Unsupported item_base_mode: {self.item_base_mode}")

        if self.student_base_mode not in ["normal", "warm_only"]:
            raise ValueError(f"Unsupported student_base_mode: {self.student_base_mode}")

        if self.cold_student_sem_mode not in ["normal", "mean", "zero"]:
            raise ValueError(f"Unsupported cold_student_sem_mode: {self.cold_student_sem_mode}")

        warm_mask = self.cold_student_mask.view(-1, 1)
        warm_denom = warm_mask.sum(dim=0).clamp_min(1.0)

        self.register_buffer("student_semantics_warm_mean", (self.student_semantics * warm_mask).sum(dim=0) / warm_denom)
        self.register_buffer("student_kc_mastery_warm_mean", (self.student_kc_mastery * warm_mask).sum(dim=0) / warm_denom)
        self.register_buffer("student_reasoning_warm_mean", (self.student_reasoning * warm_mask).sum(dim=0) / warm_denom)
        self.register_buffer("student_error_warm_mean", (self.student_error * warm_mask).sum(dim=0) / warm_denom)
        self.register_buffer("student_traits_warm_mean", (self.student_traits * warm_mask).sum(dim=0) / warm_denom)
        self.register_buffer("student_steps_warm_mean", (self.student_steps * warm_mask).sum(dim=0) / warm_denom)

        # EduCDM original KaNCD backbone. The semantic branch below injects
        # deltas into these original EduCDM layers instead of redefining a
        # separate KaNCD backbone.
        self.edu_cdm = EduKaNCD(
            exer_n=self.exer_n,
            student_n=self.student_n,
            knowledge_n=self.knowledge_n,
            mf_type=self.mf_type,
            dim=self.emb_dim,
        )
        self.edu_kancd_net = self.edu_cdm.net
        self.student_emb = self.edu_kancd_net.student_emb
        self.exercise_emb = self.edu_kancd_net.exercise_emb
        self.knowledge_emb = self.edu_kancd_net.knowledge_emb
        self.e_discrimination = self.edu_kancd_net.e_discrimination
        self.prednet_full1 = self.edu_kancd_net.prednet_full1
        self.drop_1 = self.edu_kancd_net.drop_1
        self.prednet_full2 = self.edu_kancd_net.prednet_full2
        self.drop_2 = self.edu_kancd_net.drop_2
        self.prednet_full3 = self.edu_kancd_net.prednet_full3

        if self.mf_type == "gmf":
            self.k_diff_full = self.edu_kancd_net.k_diff_full
            self.stat_full = self.edu_kancd_net.stat_full
        elif self.mf_type == "ncf1":
            self.k_diff_full = self.edu_kancd_net.k_diff_full
            self.stat_full = self.edu_kancd_net.stat_full
        elif self.mf_type == "ncf2":
            self.k_diff_full1 = self.edu_kancd_net.k_diff_full1
            self.k_diff_full2 = self.edu_kancd_net.k_diff_full2
            self.stat_full1 = self.edu_kancd_net.stat_full1
            self.stat_full2 = self.edu_kancd_net.stat_full2
        elif self.mf_type == "mf":
            pass
        else:
            raise ValueError(f"Unsupported mf_type: {self.mf_type}")

        self.student_sem_encoder = StudentSemanticEncoder(
            stu_sem_dim=self.student_semantics.shape[1],
            emb_dim=self.emb_dim,
            sem_hidden=sem_hidden
        )
        self.student_sem_gate = nn.Linear(sem_hidden, self.emb_dim)
        self.student_sem_to_stat = nn.Linear(sem_hidden, self.knowledge_n)
        self.student_stat_gate = nn.Linear(sem_hidden, 1)

        self.item_sem_encoder = ItemSemanticEncoder(
            item_sem_dim=self.item_semantics.shape[1],
            emb_dim=self.emb_dim,
            sem_hidden=sem_hidden
        )

        if self.pair_gap_feature_mode == "legacy":
            gap_dim = (
                self.student_kc_mastery.shape[1]
                + self.student_reasoning.shape[1]
                + self.student_error.shape[1]
                + self.student_traits.shape[1]
                + self.student_steps.shape[1]
            )
        elif self.pair_gap_feature_mode == "safe":
            gap_dim = (
                self.student_kc_mastery.shape[1]
                + self.student_reasoning.shape[1]
                + self.student_steps.shape[1]
            )
        elif self.pair_gap_feature_mode == "safe_error":
            gap_dim = (
                self.student_kc_mastery.shape[1]
                + self.student_reasoning.shape[1]
                + self.student_steps.shape[1]
                + self.student_error.shape[1]
            )
        elif self.pair_gap_feature_mode == "lmcd":
            # LMCD-style structured feedback:
            # [kc_gap, reasoning_gap, step_risk, error_risk, trait_risk, 5 scalar scores]
            gap_dim = (
                self.student_kc_mastery.shape[1]
                + self.student_reasoning.shape[1]
                + self.student_steps.shape[1]
                + self.student_error.shape[1]
                + self.student_traits.shape[1]
                + 5
            )
        else:
            raise ValueError(f"Unsupported pair_gap_feature_mode: {self.pair_gap_feature_mode}")

        self.pair_gap_encoder = PairGapEncoder(gap_dim=gap_dim, sem_hidden=sem_hidden)

        alpha_s_tensor = torch.tensor(float(stu_alpha_init), dtype=torch.float32)
        if bool(stu_alpha_trainable):
            self.alpha_s = nn.Parameter(alpha_s_tensor)
        else:
            self.register_buffer("alpha_s", alpha_s_tensor)

        alpha_e_tensor = torch.tensor(float(item_alpha_init), dtype=torch.float32)
        if bool(item_alpha_trainable):
            self.alpha_e = nn.Parameter(alpha_e_tensor)
        else:
            self.register_buffer("alpha_e", alpha_e_tensor)

        alpha_item_disc_tensor = torch.tensor(float(item_disc_alpha_init), dtype=torch.float32)
        if bool(item_disc_alpha_trainable):
            self.alpha_item_disc = nn.Parameter(alpha_item_disc_tensor)
        else:
            self.register_buffer("alpha_item_disc", alpha_item_disc_tensor)

        alpha_gap_tensor = torch.tensor(float(pair_gap_alpha_init), dtype=torch.float32)
        if bool(pair_gap_alpha_trainable):
            self.alpha_gap_disc = nn.Parameter(alpha_gap_tensor)
        else:
            self.register_buffer("alpha_gap_disc", alpha_gap_tensor)

        beta_init = max(float(pair_gap_beta_init), 1e-8)
        if self.pair_gap_beta_trainable:
            self.beta_gap_log = nn.Parameter(torch.log(torch.tensor(beta_init, dtype=torch.float32)))
        else:
            self.register_buffer("beta_gap", torch.tensor(beta_init, dtype=torch.float32))

        self.student_node_proj = nn.Linear(self.emb_dim, sem_hidden)
        self.item_node_proj = nn.Linear(self.emb_dim + 1, sem_hidden)

        if self.use_student_kcd_align:
            student_kcd_cfg = StudentKCDAlignConfig(
                sem_dim=int(self.student_semantics.shape[1]),
                beh_dim=int(self.emb_dim),
                align_dim=int(student_kcd_align_dim),
                hidden_dim=int(student_kcd_align_hidden_dim),
                dropout=float(student_kcd_align_dropout),
                temperature=float(student_kcd_align_temperature),
                fixed_semantic_teacher=bool(student_kcd_align_fixed_semantic_teacher),
                use_local=bool(student_kcd_align_local),
                local_k=int(student_kcd_align_local_k),
                local_weight=float(student_kcd_align_local_weight),
                knowledge_n=int(self.knowledge_n),
                local_diff_weight=float(student_kcd_align_local_diff_weight),
                use_count_weight=bool(student_kcd_align_count_aware),
                count_weight_min=float(student_kcd_align_count_w_min),
                count_weight_max=float(student_kcd_align_count_w_max),
            )
            self.student_kcd_align = StudentKCDAlign(student_kcd_cfg)
            if bool(student_kcd_align_local):
                self.student_kcd_align.build_local_neighbors(self.student_semantics)

        if self.use_item_kcd_align:
            item_kcd_cfg = ItemKCDAlignConfig(
                sem_dim=int(self.item_semantics.shape[1]),
                beh_dim=int(self.emb_dim),
                align_dim=int(item_kcd_align_dim),
                hidden_dim=int(item_kcd_align_hidden_dim),
                dropout=float(item_kcd_align_dropout),
                temperature=float(item_kcd_align_temperature),
                fixed_semantic_teacher=bool(item_kcd_align_fixed_semantic_teacher),
                use_local=bool(item_kcd_align_local),
                local_k=int(item_kcd_align_local_k),
                local_weight=float(item_kcd_align_local_weight),
                knowledge_n=int(self.knowledge_n),
                local_diff_weight=float(item_kcd_align_local_diff_weight),
                use_count_weight=bool(item_kcd_align_count_aware),
                count_weight_min=float(item_kcd_align_count_w_min),
                count_weight_max=float(item_kcd_align_count_w_max),
            )
            self.item_kcd_align = ItemKCDAlign(item_kcd_cfg)
            if bool(item_kcd_align_local):
                self.item_kcd_align.build_local_neighbors(self.item_semantics)

        # Keep EduCDM backbone initialization untouched; initialize only newly
        # added semantic / auxiliary modules.
        for module in [
            self.student_sem_encoder,
            self.student_sem_gate,
            self.student_sem_to_stat,
            self.student_stat_gate,
            self.item_sem_encoder,
            self.pair_gap_encoder,
            self.student_node_proj,
            self.item_node_proj,
        ]:
            for name, param in module.named_parameters():
                if "weight" in name and param.dim() >= 2:
                    nn.init.xavier_normal_(param)

        # Optional safe initialization for pair-gap branch.
        # Keep it after semantic-module Xavier initialization.
        if self.pair_gap_zero_init:
            nn.init.zeros_(self.pair_gap_encoder.to_disc.weight)
            nn.init.zeros_(self.pair_gap_encoder.to_disc.bias)

            last_gap_layer = self.pair_gap_encoder.to_gap_score[-1]
            nn.init.zeros_(last_gap_layer.weight)

            if self.pair_gap_score_activation == "sigmoid":
                # sigmoid(-6) ~= 0.0025, so the initial logit penalty is nearly zero.
                nn.init.constant_(last_gap_layer.bias, -6.0)
            else:
                nn.init.zeros_(last_gap_layer.bias)

            # Match-risk heads are initialized symmetrically, so
            # match_score - risk_score == 0 at step 0 and the pair module
            # starts as an exact no-op on the prediction logit.
            for head in [self.pair_gap_encoder.to_match_score, self.pair_gap_encoder.to_risk_score]:
                last_layer = head[-1]
                nn.init.zeros_(last_layer.weight)
                nn.init.zeros_(last_layer.bias)

    def _use_student_emb_sem(self):
        return self.student_sem_inject_mode in [
            "emb",
            "emb_gate",
            "emb_residual",
            "emb_plus_stat_prior",
            "emb_gate_plus_stat_prior",
            "emb_count_residual",
            "emb_count_gate",
            "emb_count_residual_plus_stat_prior",
            "emb_count_gate_plus_stat_prior",
        ]

    def _use_student_stat_prior(self):
        # Pure embedding-side count-aware modes should not call stat_prior.
        # This prevents kc_mastery/Q-matrix dimension mismatches on datasets where
        # the external semantic KC vocabulary differs from the Q-matrix concept ids.
        return self.student_sem_inject_mode in [
            "stat_prior",
            "emb_plus_stat_prior",
            "emb_gate_plus_stat_prior",
            "emb_count_residual_plus_stat_prior",
            "emb_count_gate_plus_stat_prior",
        ]

    def _effective_student_fusion(self):
        if self.student_sem_inject_mode in [
            "emb_gate",
            "emb_gate_plus_stat_prior",
            "emb_count_gate",
            "emb_count_gate_plus_stat_prior",
        ]:
            return "gate"
        if self.student_sem_inject_mode in [
            "emb_residual",
            "emb_count_residual",
            "emb_count_residual_plus_stat_prior",
        ]:
            return "residual"
        return self.student_sem_fusion

    def _use_student_emb_count_weight(self):
        return self.student_sem_inject_mode in [
            "emb_count_residual",
            "emb_count_gate",
            "emb_count_residual_plus_stat_prior",
            "emb_count_gate_plus_stat_prior",
        ]

    def get_student_emb_sem_weight(self, stu_id):
        batch_size = stu_id.size(0)
        device = stu_id.device

        if not self._use_student_emb_count_weight():
            return torch.ones((batch_size, 1), device=device, dtype=torch.float32)

        if self.stu_emb_count_fusion == "fixed":
            return torch.full(
                (batch_size, 1),
                self.stu_emb_count_w_max,
                device=device,
                dtype=torch.float32
            )

        if self.stu_emb_count_fusion == "count_sqrt":
            count = self.student_inter_count[stu_id].unsqueeze(-1)
            return self.stu_emb_count_w_max / torch.sqrt(count + 1.0)

        raise ValueError(f"Unsupported stu_emb_count_fusion: {self.stu_emb_count_fusion}")

    def get_beta_gap(self):
        if self.pair_gap_beta_trainable:
            return torch.exp(self.beta_gap_log)
        return self.beta_gap

    def activate_gap_score(self, gap_score_raw):
        if self.pair_gap_score_activation == "raw":
            return gap_score_raw
        if self.pair_gap_score_activation == "softplus":
            return F.softplus(gap_score_raw)
        if self.pair_gap_score_activation == "sigmoid":
            return torch.sigmoid(gap_score_raw)
        if self.pair_gap_score_activation == "softplus_clamp":
            gap_score = F.softplus(gap_score_raw)
            return torch.clamp(gap_score, min=0.0, max=self.pair_gap_score_max)
        raise ValueError(f"Unsupported pair_gap_score_activation: {self.pair_gap_score_activation}")

    def normalize_pair_gap_target(self, gap_target_raw):
        """Normalize heuristic pair-gap target without forcing batch-relative labels."""
        if self.pair_gap_target_norm == "batch_zscore":
            return (gap_target_raw - gap_target_raw.mean()) / (gap_target_raw.std(unbiased=False) + 1e-6)

        if self.pair_gap_target_norm == "raw":
            return gap_target_raw

        if self.pair_gap_target_norm == "raw_clamp":
            denom = max(float(self.pair_gap_target_max), 1e-6)
            return torch.clamp(gap_target_raw, min=0.0, max=denom) / denom

        if self.pair_gap_target_norm == "batch_minmax":
            return (gap_target_raw - gap_target_raw.min()) / (gap_target_raw.max() - gap_target_raw.min() + 1e-8)

        raise ValueError(f"Unsupported pair_gap_target_norm: {self.pair_gap_target_norm}")

    def make_pair_gap_gate(self, gap_score_pred, gap_parts):
        """Convert gap signal to a stable [0, 1] gate for disc_gate/logit_gate."""
        if self.pair_gap_score_source == "heuristic" and gap_parts is not None:
            denom = max(float(self.pair_gap_target_max), 1e-6)
            return torch.clamp(gap_parts["gap_target_raw"] / denom, min=0.0, max=1.0)

        if self.pair_gap_score_activation == "sigmoid":
            return torch.clamp(gap_score_pred, min=0.0, max=1.0)

        return torch.sigmoid(gap_score_pred)

    @staticmethod
    def compute_match_risk_scores(match_score_raw, risk_score_raw):
        """
        Convert raw match/risk logits to non-negative scores.

        We intentionally use softplus for both heads and then subtract them:
            signed_delta_raw = match_score - risk_score

        This keeps the relative-difficulty interpretation:
          - risk_score  : semantic-cognitive mismatch / higher personalized risk
          - match_score : semantic-cognitive compatibility / easier personalized match
        while allowing the final correction to be positive or negative.
        """
        match_score = F.softplus(match_score_raw)
        risk_score = F.softplus(risk_score_raw)
        return match_score, risk_score

    @staticmethod
    def compute_centered_pair_delta(match_score, risk_score):
        """
        Batch-mean centered signed match-risk delta.

        raw_delta = match_score - risk_score can learn a dataset-level positive
        bias on highly imbalanced datasets. Centering removes the batch-level
        offset and keeps only relative pair-level differences, which is more
        suitable for AUC/ranking.

        detach() on the mean prevents the model from directly optimizing the
        batch offset through the centering path while preserving gradients for
        each sample's relative delta.
        """
        raw_delta = match_score - risk_score
        raw_delta_centered = raw_delta - raw_delta.mean().detach()
        pair_delta = torch.tanh(raw_delta_centered)
        return pair_delta, raw_delta_centered


    @staticmethod
    def compute_uncertainty_gate(base_logit):
        """
        Prediction uncertainty gate in [0, 1].

        It is maximal near p=0.5 and near zero when the backbone is confident.
        Detaching prevents the pair route from gaming the gate by changing
        base_logit distribution.
        """
        p_base = torch.sigmoid(base_logit.detach())
        return torch.clamp(4.0 * p_base * (1.0 - p_base), min=0.0, max=1.0)


    @staticmethod
    def scheduled_weight(base_weight, epoch_i, warmup_epoch, ramp_epoch):
        if epoch_i is None:
            return float(base_weight)
        if epoch_i < int(warmup_epoch):
            return 0.0
        if int(ramp_epoch) <= 0:
            return float(base_weight)
        progress = (epoch_i - int(warmup_epoch) + 1) / float(ramp_epoch)
        progress = max(0.0, min(1.0, progress))
        return float(base_weight) * progress

    def transform_pair_target(self, gap_target):
        if self.pair_loss_target_transform == "none":
            return gap_target.detach()

        if self.pair_loss_target_transform == "sigmoid":
            return torch.sigmoid(gap_target.detach())

        if self.pair_loss_target_transform == "batch_minmax":
            tgt = gap_target.detach()
            return (tgt - tgt.min()) / (tgt.max() - tgt.min() + 1e-8)

        raise ValueError(f"Unsupported pair_loss_target_transform: {self.pair_loss_target_transform}")

    def compute_pair_aux_loss(self, gap_score_pred, gap_target):
        if self.pair_loss_type == "rank":
            return self.compute_pair_rank_loss(gap_score_pred, gap_target.detach())

        target = self.transform_pair_target(gap_target)

        if self.pair_loss_type == "mse":
            return F.mse_loss(gap_score_pred, target)

        if self.pair_loss_type == "smooth_l1":
            return F.smooth_l1_loss(gap_score_pred, target)

        raise ValueError(f"Unsupported pair_loss_type: {self.pair_loss_type}")

    @staticmethod
    def compute_pair_rank_loss(gap_score_pred, gap_target, margin_tgt=1e-4):
        pred_diff = gap_score_pred.unsqueeze(1) - gap_score_pred.unsqueeze(0)
        tgt_diff = gap_target.unsqueeze(1) - gap_target.unsqueeze(0)

        sign = torch.sign(tgt_diff)
        mask = tgt_diff.abs() > margin_tgt

        if mask.sum() == 0:
            return torch.tensor(0.0, device=gap_score_pred.device)

        return F.softplus(-sign[mask] * pred_diff[mask]).mean()

    def apply_student_base_mode(self, stu_id, stu_base_raw):
        if self.student_base_mode == "normal":
            return stu_base_raw

        if self.student_base_mode == "warm_only":
            is_warm = self.cold_student_mask[stu_id].unsqueeze(-1)
            return is_warm * stu_base_raw

        raise ValueError(f"Unsupported student_base_mode: {self.student_base_mode}")

    def get_student_feature(self, feature_tensor, warm_mean_tensor, stu_id):
        raw = feature_tensor[stu_id]

        if self.cold_student_sem_mode == "normal":
            return raw

        is_warm = self.cold_student_mask[stu_id].unsqueeze(-1)

        if self.cold_student_sem_mode == "mean":
            mean = warm_mean_tensor.unsqueeze(0).expand_as(raw)
            return is_warm * raw + (1.0 - is_warm) * mean

        if self.cold_student_sem_mode == "zero":
            return is_warm * raw

        raise ValueError(f"Unsupported cold_student_sem_mode: {self.cold_student_sem_mode}")

    def get_student_stat_weight(self, stu_id, stu_sem_latent=None):
        batch_size = stu_id.size(0)
        device = stu_id.device

        if self.stu_stat_fusion == "fixed":
            return torch.full((batch_size, 1), self.stu_stat_weight, device=device, dtype=torch.float32)

        if self.stu_stat_fusion == "count_sqrt":
            count = self.student_inter_count[stu_id].unsqueeze(-1)
            return self.stu_stat_w_max / torch.sqrt(count + 1.0)

        if self.stu_stat_fusion == "learnable":
            if stu_sem_latent is None:
                raise ValueError("stu_sem_latent is required when stu_stat_fusion='learnable'")
            return self.stu_stat_w_max * torch.sigmoid(self.student_stat_gate(stu_sem_latent))

        raise ValueError(f"Unsupported stu_stat_fusion: {self.stu_stat_fusion}")

    def get_student_prior_reg_weight(self, stu_id):
        batch_size = stu_id.size(0)
        device = stu_id.device
        if self.stu_prior_reg_fusion == "fixed":
            return torch.full((batch_size, 1), self.stu_prior_reg_weight, device=device, dtype=torch.float32)
        if self.stu_prior_reg_fusion == "count_sqrt":
            count = self.student_inter_count[stu_id].unsqueeze(-1)
            return self.stu_prior_reg_w_max / torch.sqrt(count + 1.0)
        raise ValueError(f"Unsupported stu_prior_reg_fusion: {self.stu_prior_reg_fusion}")

    def build_student_prior_reg_target(self, stu_id, stu_sem_latent=None, stat_prior_raw=None):
        if self.stu_prior_reg_source == "kc_mastery":
            stat_sem = self.get_student_feature(
                self.student_kc_mastery,
                self.student_kc_mastery_warm_mean,
                stu_id
            )
            if stat_sem.size(1) != self.knowledge_n:
                raise ValueError(
                    f"student_kc_mastery dim mismatch: got {stat_sem.size(1)}, expected knowledge_n={self.knowledge_n}"
                )
            return torch.clamp(stat_sem, 1e-4, 1.0 - 1e-4)
        if self.stu_prior_reg_source == "sem_mlp":
            if stu_sem_latent is None:
                raise ValueError("stu_sem_latent is required when stu_prior_reg_source='sem_mlp'")
            return torch.sigmoid(self.student_sem_to_stat(stu_sem_latent))
        raise ValueError(f"Unsupported stu_prior_reg_source: {self.stu_prior_reg_source}")

    def compute_student_prior_reg_loss(self, posterior_prob, prior_prob, stu_id):
        posterior_prob = torch.clamp(posterior_prob, 1e-4, 1.0 - 1e-4)
        prior_prob = torch.clamp(prior_prob, 1e-4, 1.0 - 1e-4)
        if self.stu_prior_reg_detach_prior:
            prior_prob = prior_prob.detach()
        w = self.get_student_prior_reg_weight(stu_id)
        diff = posterior_prob - prior_prob
        if self.stu_prior_reg_loss == "l2":
            per_sample = diff.pow(2).mean(dim=-1)
        elif self.stu_prior_reg_loss == "kl":
            per_dim = (
                posterior_prob * (torch.log(posterior_prob) - torch.log(prior_prob))
                + (1.0 - posterior_prob)
                * (torch.log(1.0 - posterior_prob) - torch.log(1.0 - prior_prob))
            )
            per_sample = per_dim.mean(dim=-1)
        else:
            raise ValueError(f"Unsupported stu_prior_reg_loss: {self.stu_prior_reg_loss}")
        loss = (w.view(-1) * per_sample).mean()
        diag = {
            "stu_prior_reg_loss": loss.detach(),
            "stu_prior_reg_w_mean": w.mean().detach(),
            "stu_prior_reg_diff": torch.mean(torch.abs(diff.detach())).detach(),
        }
        return loss, diag

    def apply_student_stat_prior(self, stat_id, stu_id, stu_sem_latent=None):
        zero_diag = {
            "stu_stat_w_mean": torch.tensor(0.0, device=stat_id.device),
            "stat_prior_diff": torch.tensor(0.0, device=stat_id.device),
            "stat_shift": torch.tensor(0.0, device=stat_id.device),
        }

        if not self.use_stu_sem or not self._use_student_stat_prior():
            return stat_id, zero_diag

        if self.stu_stat_source == "kc_mastery":
            stat_sem = self.get_student_feature(
                self.student_kc_mastery,
                self.student_kc_mastery_warm_mean,
                stu_id
            )
            if stat_sem.size(1) != self.knowledge_n:
                raise ValueError(
                    f"student_kc_mastery dim mismatch: got {stat_sem.size(1)}, "
                    f"expected knowledge_n={self.knowledge_n}. "
                    f"If your external KC vocab differs from Q-matrix concept_cnt, "
                    f"use stu_stat_source='sem_mlp' or align the semantic KC vocab to concept ids."
                )
            stat_sem = torch.clamp(stat_sem, 0.0, 1.0)

        elif self.stu_stat_source == "sem_mlp":
            if stu_sem_latent is None:
                raise ValueError("stu_sem_latent is required when stu_stat_source='sem_mlp'")
            stat_sem = torch.sigmoid(self.student_sem_to_stat(stu_sem_latent))

        else:
            raise ValueError(f"Unsupported stu_stat_source: {self.stu_stat_source}")

        w = self.get_student_stat_weight(stu_id, stu_sem_latent)
        stat_final = (1.0 - w) * stat_id + w * stat_sem

        stat_diag = {
            "stu_stat_w_mean": w.mean().detach(),
            "stat_prior_diff": torch.mean(torch.abs(stat_id.detach() - stat_sem.detach())).detach(),
            "stat_shift": torch.mean(torch.abs(stat_final.detach() - stat_id.detach())).detach(),
        }

        return stat_final, stat_diag

    def apply_item_base_mode(self, input_exercise, exer_base, disc_base):
        if self.item_base_mode == "normal":
            return exer_base, disc_base

        item_warm = self.warm_item_mask[input_exercise].unsqueeze(-1)

        if self.item_base_mode == "warm_only":
            return item_warm * exer_base, item_warm * disc_base

        raise ValueError(f"Unsupported item_base_mode: {self.item_base_mode}")

    def build_pair_gap(self, stu_id, item_id):
        stu_kc = self.get_student_feature(
            self.student_kc_mastery,
            self.student_kc_mastery_warm_mean,
            stu_id
        )
        item_req = self.item_kc_requirements[item_id]

        req_mask = (item_req > 0).float()
        kc_gap = F.relu(item_req - stu_kc)
        kc_gap_score = (kc_gap * req_mask).sum(dim=-1) / (req_mask.sum(dim=-1) + 1e-8)

        stu_reason = self.get_student_feature(
            self.student_reasoning,
            self.student_reasoning_warm_mean,
            stu_id
        )
        item_reason = self.item_reasoning[item_id]
        reason_gap = F.relu(item_reason - stu_reason)
        reason_gap_score = reason_gap.mean(dim=-1)

        stu_error = self.get_student_feature(
            self.student_error,
            self.student_error_warm_mean,
            stu_id
        )
        item_error = self.item_error[item_id]
        error_gap_abs = torch.abs(item_error - stu_error)
        error_gap_directional = F.relu(item_error - stu_error)
        error_gap_score = error_gap_abs.mean(dim=-1)

        stu_traits = self.get_student_feature(
            self.student_traits,
            self.student_traits_warm_mean,
            stu_id
        )
        trait_score = stu_traits.mean(dim=-1)

        stu_steps = self.get_student_feature(
            self.student_steps,
            self.student_steps_warm_mean,
            stu_id
        )
        item_steps = self.item_steps[item_id]
        step_gap = F.relu(item_steps - stu_steps)
        step_gap_score = step_gap.mean(dim=-1)

        if self.pair_gap_feature_mode == "legacy":
            gap_feat = torch.cat([kc_gap, reason_gap, error_gap_abs, stu_traits, step_gap], dim=-1)
            gap_target_raw = (
                kc_gap_score
                + 0.5 * reason_gap_score
                + 0.3 * error_gap_score
                + 0.4 * step_gap_score
                + 0.2 * trait_score
            )

        elif self.pair_gap_feature_mode == "safe":
            gap_feat = torch.cat([kc_gap, reason_gap, step_gap], dim=-1)
            gap_target_raw = (
                kc_gap_score
                + 0.5 * reason_gap_score
                + 0.4 * step_gap_score
            )

        elif self.pair_gap_feature_mode == "safe_error":
            gap_feat = torch.cat([kc_gap, reason_gap, step_gap, error_gap_directional], dim=-1)
            gap_target_raw = (
                kc_gap_score
                + 0.5 * reason_gap_score
                + 0.4 * step_gap_score
                + 0.3 * error_gap_directional.mean(dim=-1)
            )

        elif self.pair_gap_feature_mode == "lmcd":
            # LMCD-style pair feedback: model pair-specific relative difficulty.
            # Error is a risk match, not an absolute/directional gap:
            #   if an item is prone to an error type and the student tends to make it, risk is high.
            error_risk = item_error * stu_error
            error_mask = (item_error > 0).float()
            error_risk_score = (error_risk * error_mask).sum(dim=-1) / (error_mask.sum(dim=-1) + 1e-8)

            # Step risk is also a match between required steps and low student tolerance.
            step_risk = item_steps * torch.clamp(1.0 - stu_steps, min=0.0, max=1.0)
            step_mask = (item_steps > 0).float()
            step_risk_score = (step_risk * step_mask).sum(dim=-1) / (step_mask.sum(dim=-1) + 1e-8)

            # Trait direction is dataset-dependent, so keep the raw trait vector as feedback
            # and use its mean only as a weak scalar prior.
            trait_risk = stu_traits
            trait_risk_score = trait_risk.mean(dim=-1) if trait_risk.numel() > 0 else kc_gap_score.new_zeros(kc_gap_score.shape)

            scalar_feedback = torch.stack(
                [kc_gap_score, reason_gap_score, step_risk_score, error_risk_score, trait_risk_score],
                dim=-1,
            )
            gap_feat = torch.cat([kc_gap, reason_gap, step_risk, error_risk, trait_risk, scalar_feedback], dim=-1)

            # Weak heuristic target for optional SmoothL1/rank supervision.
            # The primary training signal should still be BCE through the final CDM prediction.
            gap_target_raw = (
                kc_gap_score
                + 0.5 * reason_gap_score
                + 0.5 * step_risk_score
                + 0.5 * error_risk_score
                + 0.2 * trait_risk_score
            )

        else:
            raise ValueError(f"Unsupported pair_gap_feature_mode: {self.pair_gap_feature_mode}")

        # Backward-compatible target normalization.
        # For sigmoid gap_score + auxiliary loss, use pair_loss_target_transform='sigmoid'
        # or 'batch_minmax' from the command line.
        gap_target = self.normalize_pair_gap_target(gap_target_raw)

        return gap_feat, gap_target, {
            "gap_target_raw": gap_target_raw.detach(),
            "gap_target_norm": gap_target.detach(),
            "kc_gap_mean": kc_gap_score.detach(),
            "reason_gap_mean": reason_gap_score.detach(),
            "error_gap_mean": (error_risk_score if self.pair_gap_feature_mode == "lmcd" else error_gap_score).detach(),
            "step_gap_mean": (step_risk_score if self.pair_gap_feature_mode == "lmcd" else step_gap_score).detach(),
            "error_risk_mean": (error_risk_score if self.pair_gap_feature_mode == "lmcd" else error_gap_score).detach(),
            "trait_risk_mean": (trait_risk_score if self.pair_gap_feature_mode == "lmcd" else trait_score).detach(),
        }

    def compute_stat_emb(self, stu_emb, knowledge_emb):
        batch_size = stu_emb.size(0)
        stu_expand = stu_emb.view(batch_size, 1, self.emb_dim).repeat(1, self.knowledge_n, 1)
        knowledge_expand = knowledge_emb.unsqueeze(0).repeat(batch_size, 1, 1)

        if self.mf_type == "mf":
            stat_emb = torch.sigmoid((stu_expand * knowledge_expand).sum(dim=-1))
        elif self.mf_type == "gmf":
            stat_emb = torch.sigmoid(self.stat_full(stu_expand * knowledge_expand)).view(batch_size, -1)
        elif self.mf_type == "ncf1":
            stat_emb = torch.sigmoid(self.stat_full(torch.cat((stu_expand, knowledge_expand), dim=-1))).view(batch_size, -1)
        elif self.mf_type == "ncf2":
            stat_emb = torch.sigmoid(self.stat_full1(torch.cat((stu_expand, knowledge_expand), dim=-1)))
            stat_emb = torch.sigmoid(self.stat_full2(stat_emb)).view(batch_size, -1)
        else:
            raise ValueError(f"Unsupported mf_type: {self.mf_type}")

        return stat_emb

    def compute_k_difficulty(self, exer_emb, knowledge_emb):
        batch_size = exer_emb.size(0)
        exer_expand = exer_emb.view(batch_size, 1, self.emb_dim).repeat(1, self.knowledge_n, 1)
        knowledge_expand = knowledge_emb.unsqueeze(0).repeat(batch_size, 1, 1)

        if self.mf_type == "mf":
            k_difficulty = torch.sigmoid((exer_expand * knowledge_expand).sum(dim=-1))
        elif self.mf_type == "gmf":
            k_difficulty = torch.sigmoid(self.k_diff_full(exer_expand * knowledge_expand)).view(batch_size, -1)
        elif self.mf_type == "ncf1":
            k_difficulty = torch.sigmoid(self.k_diff_full(torch.cat((exer_expand, knowledge_expand), dim=-1))).view(batch_size, -1)
        elif self.mf_type == "ncf2":
            k_difficulty = torch.sigmoid(self.k_diff_full1(torch.cat((exer_expand, knowledge_expand), dim=-1)))
            k_difficulty = torch.sigmoid(self.k_diff_full2(k_difficulty)).view(batch_size, -1)
        else:
            raise ValueError(f"Unsupported mf_type: {self.mf_type}")

        return k_difficulty

    def get_student_behavior_embedding_for_kcd(self, student_ids):
        # KaNCD: use raw student embedding h_s_beh = stu_emb.
        return self.student_emb(student_ids)

    def compute_student_kcd_align_loss(self, batch_student_ids):
        if not self.use_student_kcd_align or self.student_kcd_align is None:
            zero = batch_student_ids.new_tensor(0.0, dtype=torch.float32)
            return zero, {}

        return self.student_kcd_align.compute_loss_from_batch(
            batch_student_ids=batch_student_ids,
            student_semantics_all=self.student_semantics,
            get_student_behavior_fn=self.get_student_behavior_embedding_for_kcd,
            student_counts=self.student_inter_count,
        )

    def get_item_behavior_embedding_for_kcd(self, item_ids):
        # KaNCD: use raw exercise ID embedding as item behavior representation.
        return self.exercise_emb(item_ids)

    def compute_item_kcd_align_loss(self, batch_item_ids):
        if not self.use_item_kcd_align or self.item_kcd_align is None:
            zero = batch_item_ids.new_tensor(0.0, dtype=torch.float32)
            return zero, {}

        return self.item_kcd_align.compute_loss_from_batch(
            batch_item_ids=batch_item_ids,
            item_semantics_all=self.item_semantics,
            get_item_behavior_fn=self.get_item_behavior_embedding_for_kcd,
            item_counts=self.item_inter_count,
        )

    def forward(self, stu_id, input_exercise, input_knowledge_point, epoch_i=None):
        stu_base_raw = self.student_emb(stu_id)
        stu_base = self.apply_student_base_mode(stu_id, stu_base_raw)

        exer_base_raw = self.exercise_emb(input_exercise)
        disc_base_raw = self.e_discrimination(input_exercise)

        exer_base, disc_base = self.apply_item_base_mode(
            input_exercise=input_exercise,
            exer_base=exer_base_raw,
            disc_base=disc_base_raw
        )

        stu_emb = stu_base
        exer_emb = exer_base
        disc_term = disc_base

        node_loss = torch.tensor(0.0, device=stu_id.device)
        pair_loss = torch.tensor(0.0, device=stu_id.device)

        diag = {
            "node_loss": torch.tensor(0.0, device=stu_id.device),
            "pair_loss": torch.tensor(0.0, device=stu_id.device),
            "gap_pred_mean": torch.tensor(0.0, device=stu_id.device),
            "gap_tgt_mean": torch.tensor(0.0, device=stu_id.device),
            "kc_gap_mean": torch.tensor(0.0, device=stu_id.device),
            "reason_gap_mean": torch.tensor(0.0, device=stu_id.device),
            "error_gap_mean": torch.tensor(0.0, device=stu_id.device),
            "step_gap_mean": torch.tensor(0.0, device=stu_id.device),
            "error_risk_mean": torch.tensor(0.0, device=stu_id.device),
            "trait_risk_mean": torch.tensor(0.0, device=stu_id.device),
            "stu_stat_w_mean": torch.tensor(0.0, device=stu_id.device),
            "stat_prior_diff": torch.tensor(0.0, device=stu_id.device),
            "stat_shift": torch.tensor(0.0, device=stu_id.device),
            "stu_gate_effect": torch.tensor(0.0, device=stu_id.device),
            "stu_sem_effect": torch.tensor(0.0, device=stu_id.device),
            "stu_emb_sem_w_mean": torch.tensor(0.0, device=stu_id.device),

            # New diagnostics.
            "gap_raw_mean": torch.tensor(0.0, device=stu_id.device),
            "gap_raw_std": torch.tensor(0.0, device=stu_id.device),
            "gap_score_mean": torch.tensor(0.0, device=stu_id.device),
            "gap_score_std": torch.tensor(0.0, device=stu_id.device),
            "gap_score_min": torch.tensor(0.0, device=stu_id.device),
            "gap_score_max": torch.tensor(0.0, device=stu_id.device),
            "beta_gap": torch.tensor(0.0, device=stu_id.device),
            "beta_gap_base": torch.tensor(0.0, device=stu_id.device),
            "pair_gap_penalty_scale": torch.tensor(0.0, device=stu_id.device),
            "gap_penalty_mean": torch.tensor(0.0, device=stu_id.device),
            "match_score_mean": torch.tensor(0.0, device=stu_id.device),
            "risk_score_mean": torch.tensor(0.0, device=stu_id.device),
            "pair_delta_mean": torch.tensor(0.0, device=stu_id.device),
            "pair_delta_abs_mean": torch.tensor(0.0, device=stu_id.device),
            "pair_delta_pos_ratio": torch.tensor(0.0, device=stu_id.device),
            "pair_delta_centered_mean": torch.tensor(0.0, device=stu_id.device),
            "pair_delta_centered_abs_mean": torch.tensor(0.0, device=stu_id.device),
            "pair_uncertainty_mean": torch.tensor(0.0, device=stu_id.device),
            "pair_correction_mean": torch.tensor(0.0, device=stu_id.device),
            "pair_correction_abs_mean": torch.tensor(0.0, device=stu_id.device),
            "base_logit_mean": torch.tensor(0.0, device=stu_id.device),
            "final_logit_mean": torch.tensor(0.0, device=stu_id.device),
            "lambda_pair_eff": torch.tensor(0.0, device=stu_id.device),
            "lambda_node_eff": torch.tensor(0.0, device=stu_id.device),
            "stu_prior_reg_loss": torch.tensor(0.0, device=stu_id.device),
            "stu_prior_reg_w_mean": torch.tensor(0.0, device=stu_id.device),
            "stu_prior_reg_diff": torch.tensor(0.0, device=stu_id.device),
            "lambda_stu_prior_eff": torch.tensor(0.0, device=stu_id.device),
            "student_kcd_align_loss": torch.tensor(0.0, device=stu_id.device),
            "student_kcd_global": torch.tensor(0.0, device=stu_id.device),
            "student_kcd_local": torch.tensor(0.0, device=stu_id.device),
            "student_kcd_unique_n": torch.tensor(0.0, device=stu_id.device),
            "lambda_student_kcd_eff": torch.tensor(0.0, device=stu_id.device),
            "item_kcd_align_loss": torch.tensor(0.0, device=stu_id.device),
            "item_kcd_global": torch.tensor(0.0, device=stu_id.device),
            "item_kcd_local": torch.tensor(0.0, device=stu_id.device),
            "item_kcd_unique_n": torch.tensor(0.0, device=stu_id.device),
            "lambda_item_kcd_eff": torch.tensor(0.0, device=stu_id.device),
        }

        stu_sem_latent = None
        item_sem_latent = None
        delta_exer_emb = None
        delta_disc_item = None

        need_stu_sem_latent = self.use_stu_sem and (self.student_sem_inject_mode != "none" or self.use_stu_prior_reg)

        if need_stu_sem_latent:
            stu_sem_vec = self.get_student_feature(
                self.student_semantics,
                self.student_semantics_warm_mean,
                stu_id
            )

            stu_sem_latent, delta_stu_emb = self.student_sem_encoder(stu_sem_vec)

            if self._use_student_emb_sem():
                effective_fusion = self._effective_student_fusion()
                emb_sem_w = self.get_student_emb_sem_weight(stu_id)
                diag["stu_emb_sem_w_mean"] = emb_sem_w.mean().detach()

                if effective_fusion == "residual":
                    stu_emb = stu_base + emb_sem_w * self.alpha_s * delta_stu_emb

                    sem_delta = stu_emb - stu_base
                    diag["stu_sem_effect"] = (
                        sem_delta.norm(dim=-1) / (stu_base.norm(dim=-1) + 1e-8)
                    ).mean().detach()

                elif effective_fusion == "gate":
                    gate = torch.sigmoid(self.student_sem_gate(stu_sem_latent))
                    gate_centered = 2.0 * gate - 1.0
                    stu_emb = stu_base * (1.0 + emb_sem_w * self.stu_gate_scale * gate_centered)

                    gate_delta = stu_emb - stu_base
                    diag["stu_gate_effect"] = (
                        gate_delta.norm(dim=-1) / (stu_base.norm(dim=-1) + 1e-8)
                    ).mean().detach()
                    diag["stu_sem_effect"] = diag["stu_gate_effect"]

                else:
                    raise ValueError(f"Unsupported student_sem_fusion: {effective_fusion}")

        if self.use_item_sem:
            item_sem_vec = self.item_semantics[input_exercise]
            item_sem_latent, delta_exer_emb, delta_disc_item = self.item_sem_encoder(item_sem_vec)

            if self.use_item_emb_sem:
                exer_emb = exer_base + self.alpha_e * delta_exer_emb

            if self.use_item_disc_sem:
                disc_term = disc_term + self.alpha_item_disc * delta_disc_item

        gap_score_pred = None
        gap_score_raw = None
        gap_target = None
        gap_gate = None
        match_score = None
        risk_score = None
        pair_delta = None
        raw_delta_centered = None

        if self.use_pair_gap and self.pair_gap_mode != "none":
            gap_feat, gap_target, gap_parts = self.build_pair_gap(stu_id, input_exercise)
            _, delta_disc_gap, gap_score_raw_mlp, match_score_raw, risk_score_raw = self.pair_gap_encoder(gap_feat)

            if self.pair_gap_score_source == "mlp":
                gap_score_raw = gap_score_raw_mlp
            elif self.pair_gap_score_source == "heuristic":
                gap_score_raw = gap_parts["gap_target_raw"]
            else:
                raise ValueError(f"Unsupported pair_gap_score_source: {self.pair_gap_score_source}")

            gap_score_pred = self.activate_gap_score(gap_score_raw)
            gap_gate = self.make_pair_gap_gate(gap_score_pred, gap_parts)

            match_score, risk_score = self.compute_match_risk_scores(match_score_raw, risk_score_raw)
            if self.pair_gap_mode in ["logit_match_risk_center", "logit_match_risk_center_gate"]:
                pair_delta, raw_delta_centered = self.compute_centered_pair_delta(match_score, risk_score)
            else:
                pair_delta = torch.tanh(match_score - risk_score)
                raw_delta_centered = match_score - risk_score

            # Backward-compatible old path.
            if self.pair_gap_mode in ["disc", "both"]:
                disc_term = disc_term + self.alpha_gap_disc * delta_disc_gap
            elif self.pair_gap_mode == "disc_gate":
                disc_term = disc_term - self.alpha_gap_disc * gap_gate.unsqueeze(-1)

            if self.use_pair_loss:
                pair_loss = self.compute_pair_aux_loss(gap_score_pred, gap_target)

            diag["gap_raw_mean"] = gap_score_raw.mean().detach()
            diag["gap_raw_std"] = gap_score_raw.std(unbiased=False).detach()
            diag["gap_score_mean"] = gap_score_pred.mean().detach()
            diag["gap_score_std"] = gap_score_pred.std(unbiased=False).detach()
            diag["gap_score_min"] = gap_score_pred.min().detach()
            diag["gap_score_max"] = gap_score_pred.max().detach()

            diag["match_score_mean"] = match_score.mean().detach()
            diag["risk_score_mean"] = risk_score.mean().detach()
            diag["pair_delta_mean"] = pair_delta.mean().detach()
            diag["pair_delta_abs_mean"] = pair_delta.abs().mean().detach()
            diag["pair_delta_pos_ratio"] = (pair_delta > 0).float().mean().detach()
            if raw_delta_centered is not None:
                diag["pair_delta_centered_mean"] = raw_delta_centered.mean().detach()
                diag["pair_delta_centered_abs_mean"] = raw_delta_centered.abs().mean().detach()

            # Vector-level diagnostics for label-wise statistics in train().
            # These keys are intentionally not included in diag_acc because they
            # are not scalar .item() values.
            diag["pair_delta_vec"] = pair_delta.detach()

            diag["gap_pred_mean"] = gap_score_pred.mean().detach()
            diag["gap_tgt_mean"] = gap_target.mean().detach()
            diag["kc_gap_mean"] = gap_parts["kc_gap_mean"].mean().detach()
            diag["reason_gap_mean"] = gap_parts["reason_gap_mean"].mean().detach()
            diag["error_gap_mean"] = gap_parts["error_gap_mean"].mean().detach()
            diag["step_gap_mean"] = gap_parts["step_gap_mean"].mean().detach()
            diag["error_risk_mean"] = gap_parts.get("error_risk_mean", gap_parts["error_gap_mean"]).mean().detach()
            diag["trait_risk_mean"] = gap_parts.get("trait_risk_mean", gap_parts["kc_gap_mean"].new_tensor(0.0)).mean().detach()

        knowledge_emb = self.knowledge_emb

        stat_id = self.compute_stat_emb(stu_emb, knowledge_emb)
        stat_emb, stat_diag = self.apply_student_stat_prior(
            stat_id=stat_id,
            stu_id=stu_id,
            stu_sem_latent=stu_sem_latent
        )

        diag["stu_stat_w_mean"] = stat_diag["stu_stat_w_mean"]
        diag["stat_prior_diff"] = stat_diag["stat_prior_diff"]
        diag["stat_shift"] = stat_diag["stat_shift"]

        stu_prior_reg_loss = torch.tensor(0.0, device=stu_id.device)
        if self.use_stu_sem and self.use_stu_prior_reg:
            prior_reg_target = self.build_student_prior_reg_target(
                stu_id=stu_id,
                stu_sem_latent=stu_sem_latent,
                stat_prior_raw=None,
            )
            stu_prior_reg_loss, prior_reg_diag = self.compute_student_prior_reg_loss(stat_emb, prior_reg_target, stu_id)
            diag["stu_prior_reg_loss"] = prior_reg_diag["stu_prior_reg_loss"]
            diag["stu_prior_reg_w_mean"] = prior_reg_diag["stu_prior_reg_w_mean"]
            diag["stu_prior_reg_diff"] = prior_reg_diag["stu_prior_reg_diff"]

        k_difficulty = self.compute_k_difficulty(exer_emb, knowledge_emb)
        e_discrimination = torch.sigmoid(disc_term)

        input_x = e_discrimination * (stat_emb - k_difficulty) * input_knowledge_point
        input_x = self.drop_1(torch.tanh(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.tanh(self.prednet_full2(input_x)))

        base_logit = self.prednet_full3(input_x).view(-1)
        final_logit = base_logit

        if (
            self.use_pair_gap
            and self.pair_gap_mode in ["logit_penalty", "both"]
            and gap_score_pred is not None
        ):
            beta_gap_base = self.get_beta_gap()
            penalty_scale = self.scheduled_weight(
                1.0,
                epoch_i,
                self.pair_gap_penalty_warmup_epoch,
                self.pair_gap_penalty_ramp_epoch,
            )
            beta_gap = beta_gap_base * float(penalty_scale)
            gap_penalty = beta_gap * gap_score_pred
            final_logit = base_logit - gap_penalty

            diag["beta_gap_base"] = beta_gap_base.detach()
            diag["pair_gap_penalty_scale"] = torch.tensor(float(penalty_scale), device=stu_id.device, dtype=torch.float32)
            diag["beta_gap"] = beta_gap.detach()
            diag["gap_penalty_mean"] = gap_penalty.mean().detach()

        elif (
            self.use_pair_gap
            and self.pair_gap_mode == "logit_gate"
            and gap_score_pred is not None
        ):
            beta_gap_base = self.get_beta_gap()
            penalty_scale = self.scheduled_weight(
                1.0,
                epoch_i,
                self.pair_gap_penalty_warmup_epoch,
                self.pair_gap_penalty_ramp_epoch,
            )
            beta_gap = beta_gap_base * float(penalty_scale)
            gap_factor = torch.clamp(1.0 - beta_gap * gap_gate, min=0.0, max=1.0)
            final_logit = base_logit * gap_factor

            diag["beta_gap_base"] = beta_gap_base.detach()
            diag["pair_gap_penalty_scale"] = torch.tensor(float(penalty_scale), device=stu_id.device, dtype=torch.float32)
            diag["beta_gap"] = beta_gap.detach()
            diag["gap_gate_mean"] = gap_gate.mean().detach()
            diag["gap_factor_mean"] = gap_factor.mean().detach()

        elif (
            self.use_pair_gap
            and self.pair_gap_mode in ["logit_match_risk", "logit_match_risk_gate", "logit_match_risk_center", "logit_match_risk_center_gate"]
            and pair_delta is not None
        ):
            gamma_base = self.get_beta_gap()
            correction_scale = self.scheduled_weight(
                1.0,
                epoch_i,
                self.pair_gap_penalty_warmup_epoch,
                self.pair_gap_penalty_ramp_epoch,
            )
            gamma_eff = gamma_base * float(correction_scale)

            if self.pair_gap_mode in ["logit_match_risk_gate", "logit_match_risk_center_gate"]:
                uncertainty_gate = self.compute_uncertainty_gate(base_logit)
            else:
                uncertainty_gate = torch.ones_like(base_logit)

            pair_correction = gamma_eff * uncertainty_gate * pair_delta
            final_logit = base_logit + pair_correction

            diag["beta_gap_base"] = gamma_base.detach()
            diag["pair_gap_penalty_scale"] = torch.tensor(float(correction_scale), device=stu_id.device, dtype=torch.float32)
            diag["beta_gap"] = gamma_eff.detach()
            diag["gap_penalty_mean"] = (-pair_correction).mean().detach()
            diag["pair_uncertainty_mean"] = uncertainty_gate.mean().detach()
            diag["pair_correction_mean"] = pair_correction.mean().detach()
            diag["pair_correction_abs_mean"] = pair_correction.abs().mean().detach()

            # Vector-level diagnostics for label-wise statistics in train().
            diag["pair_correction_vec"] = pair_correction.detach()

        diag["base_logit_mean"] = base_logit.mean().detach()
        diag["final_logit_mean"] = final_logit.mean().detach()

        output = torch.sigmoid(final_logit).view(-1)

        if self.use_node_loss and self.node_loss_mode != "off":
            node_terms = []

            if self.node_loss_mode == "legacy":
                if (
                    self.use_stu_node_loss
                    and self.use_stu_sem
                    and stu_sem_latent is not None
                    and self.student_sem_inject_mode != "none"
                ):
                    stu_node_repr = self.student_node_proj(stu_base)

                    if self.stu_node_low_count_threshold >= 0:
                        count = self.student_inter_count[stu_id]
                        low_mask = (count <= self.stu_node_low_count_threshold).float()

                        per_sample = cosine_mse_loss_per_sample(
                            stu_node_repr,
                            stu_sem_latent.detach()
                        )
                        stu_node_loss = (per_sample * low_mask).sum() / (low_mask.sum() + 1e-8)
                        node_terms.append(stu_node_loss)
                    else:
                        node_terms.append(cosine_mse_loss(stu_node_repr, stu_sem_latent.detach()))

                if self.use_item_node_loss and self.use_item_sem and item_sem_latent is not None:
                    item_node_repr = self.item_node_proj(torch.cat([exer_base, disc_base], dim=-1))
                    node_terms.append(cosine_mse_loss(item_node_repr, item_sem_latent.detach()))

            elif self.node_loss_mode == "item_adapter":
                if self.use_item_node_loss and self.use_item_sem and item_sem_latent is not None:
                    if delta_exer_emb is None:
                        delta_exer_for_node = torch.zeros_like(exer_base)
                    else:
                        delta_exer_for_node = delta_exer_emb

                    if delta_disc_item is None:
                        delta_disc_for_node = torch.zeros_like(disc_base)
                    else:
                        delta_disc_for_node = delta_disc_item

                    item_node_repr = self.item_node_proj(
                        torch.cat([delta_exer_for_node, delta_disc_for_node], dim=-1)
                    )
                    node_terms.append(cosine_mse_loss(item_node_repr, item_sem_latent.detach()))

            else:
                raise ValueError(f"Unsupported node_loss_mode: {self.node_loss_mode}")

            if len(node_terms) > 0:
                node_loss = sum(node_terms)

        lambda_node_eff = self.scheduled_weight(
            self.lambda_node,
            epoch_i,
            self.node_loss_warmup_epoch,
            self.node_loss_ramp_epoch
        )

        lambda_pair_eff = self.scheduled_weight(
            self.lambda_pair,
            epoch_i,
            self.pair_loss_warmup_epoch,
            self.pair_loss_ramp_epoch
        )
        lambda_stu_prior_eff = self.scheduled_weight(
            self.lambda_stu_prior,
            epoch_i,
            self.stu_prior_reg_warmup_epoch,
            self.stu_prior_reg_ramp_epoch,
        )

        aux_total = torch.tensor(0.0, device=stu_id.device)

        if self.use_node_loss and self.node_loss_mode != "off":
            aux_total = aux_total + lambda_node_eff * node_loss

        if self.use_pair_gap and self.use_pair_loss:
            aux_total = aux_total + lambda_pair_eff * pair_loss
        if self.use_stu_sem and self.use_stu_prior_reg:
            aux_total = aux_total + lambda_stu_prior_eff * stu_prior_reg_loss

        lambda_student_kcd_eff = self.scheduled_weight(
            self.student_kcd_align_lambda,
            epoch_i,
            self.student_kcd_align_warmup_epoch,
            self.student_kcd_align_ramp_epoch,
        )

        if self.use_student_kcd_align:
            student_kcd_align_loss, student_kcd_diag = self.compute_student_kcd_align_loss(stu_id)
            aux_total = aux_total + lambda_student_kcd_eff * student_kcd_align_loss
            diag["student_kcd_align_loss"] = student_kcd_diag.get(
                "student_kcd_total", student_kcd_align_loss.detach()
            )
            diag["student_kcd_global"] = student_kcd_diag.get(
                "student_kcd_global", torch.tensor(0.0, device=stu_id.device)
            )
            diag["student_kcd_local"] = student_kcd_diag.get(
                "student_kcd_local", torch.tensor(0.0, device=stu_id.device)
            )
            diag["student_kcd_unique_n"] = student_kcd_diag.get(
                "student_kcd_unique_n", torch.tensor(0.0, device=stu_id.device)
            )
        else:
            student_kcd_align_loss = torch.tensor(0.0, device=stu_id.device)

        lambda_item_kcd_eff = self.scheduled_weight(
            self.item_kcd_align_lambda,
            epoch_i,
            self.item_kcd_align_warmup_epoch,
            self.item_kcd_align_ramp_epoch,
        )

        if self.use_item_kcd_align:
            item_kcd_align_loss, item_kcd_diag = self.compute_item_kcd_align_loss(input_exercise)
            aux_total = aux_total + lambda_item_kcd_eff * item_kcd_align_loss
            diag["item_kcd_align_loss"] = item_kcd_diag.get(
                "item_kcd_total", item_kcd_align_loss.detach()
            )
            diag["item_kcd_global"] = item_kcd_diag.get(
                "item_kcd_global", torch.tensor(0.0, device=stu_id.device)
            )
            diag["item_kcd_local"] = item_kcd_diag.get(
                "item_kcd_local", torch.tensor(0.0, device=stu_id.device)
            )
            diag["item_kcd_unique_n"] = item_kcd_diag.get(
                "item_kcd_unique_n", torch.tensor(0.0, device=stu_id.device)
            )
        else:
            item_kcd_align_loss = torch.tensor(0.0, device=stu_id.device)

        diag["lambda_node_eff"] = torch.tensor(lambda_node_eff, device=stu_id.device, dtype=torch.float32)
        diag["lambda_pair_eff"] = torch.tensor(lambda_pair_eff, device=stu_id.device, dtype=torch.float32)
        diag["lambda_stu_prior_eff"] = torch.tensor(lambda_stu_prior_eff, device=stu_id.device, dtype=torch.float32)
        diag["lambda_student_kcd_eff"] = torch.tensor(lambda_student_kcd_eff, device=stu_id.device, dtype=torch.float32)
        diag["lambda_item_kcd_eff"] = torch.tensor(lambda_item_kcd_eff, device=stu_id.device, dtype=torch.float32)
        diag["node_loss"] = node_loss.detach()
        diag["pair_loss"] = pair_loss.detach()

        return output, aux_total, node_loss, pair_loss, diag

    def get_embeddings(self):
        return self.student_emb


class KaNCD_prism_cd(CDM):
    def __init__(
        self,
        knowledge_n,
        exer_n,
        student_n,
        log_name,
        best_model,
        student_semantics,
        item_semantics,
        student_kc_mastery,
        item_kc_requirements,
        student_reasoning,
        item_reasoning,
        student_error,
        item_error,
        student_traits,
        student_steps,
        item_steps,
        warm_item_mask=None,
        item_base_mode="normal",
        cold_student_mask=None,
        student_base_mode="warm_only",
        cold_student_sem_mode="normal",
        mf_type="gmf",
        dim=None,
        use_stu_sem=True,
        use_item_sem=True,
        use_item_emb_sem=None,
        use_item_disc_sem=None,
        use_pair_gap=True,
        use_node_loss=True,
        use_pair_loss=True,
        student_sem_fusion="residual",
        stu_alpha_init=0.5,
        stu_alpha_trainable=True,
        stu_gate_scale=0.1,
        item_alpha_init=0.5,
        item_alpha_trainable=True,
        item_disc_alpha_init=0.3,
        item_disc_alpha_trainable=True,
        pair_gap_alpha_init=0.7,
        pair_gap_alpha_trainable=True,
        student_sem_inject_mode="emb",
        stu_stat_source="kc_mastery",
        stu_stat_fusion="fixed",
        stu_stat_weight=0.05,
        stu_stat_w_max=0.10,
        stu_emb_count_fusion="count_sqrt",
        stu_emb_count_w_max=1.0,
        student_inter_count=None,
        item_inter_count=None,
        use_stu_node_loss=None,
        use_item_node_loss=None,
        lambda_node=0.05,
        lambda_pair=0.10,

        # New switches.
        pair_gap_mode="disc",
        pair_gap_feature_mode="legacy",
        pair_gap_score_source="mlp",
        pair_gap_score_activation="raw",
        pair_gap_score_max=5.0,
        pair_gap_target_norm="batch_zscore",
        pair_gap_target_max=3.0,
        pair_gap_beta_init=0.005,
        pair_gap_beta_trainable=False,
        pair_gap_zero_init=False,
        pair_gap_penalty_warmup_epoch=0,
        pair_gap_penalty_ramp_epoch=0,
        pair_loss_type="mse",
        pair_loss_target_transform="none",
        pair_loss_warmup_epoch=0,
        pair_loss_ramp_epoch=0,
        node_loss_mode="legacy",
        node_loss_warmup_epoch=0,
        node_loss_ramp_epoch=0,
        stu_node_low_count_threshold=-1,
        # Bayesian-style student prior regularization.
        # Does not modify prediction state; adds count-aware prior/posterior aux loss.
        use_stu_prior_reg=False,
        stu_prior_reg_source="kc_mastery",
        stu_prior_reg_loss="kl",
        stu_prior_reg_weight=1.0,
        stu_prior_reg_w_max=0.10,
        stu_prior_reg_fusion="count_sqrt",
        stu_prior_reg_warmup_epoch=0,
        stu_prior_reg_ramp_epoch=0,
        stu_prior_reg_detach_prior=True,
        stu_prior_reg_sigma=1.0,
        stu_prior_reg_posterior_sigma=1.0,
        # Student-only KCD-Beh alignment.
        use_student_kcd_align=False,
        student_kcd_align_lambda=0.02,
        student_kcd_align_temperature=0.1,
        student_kcd_align_dim=64,
        student_kcd_align_hidden_dim=128,
        student_kcd_align_dropout=0.2,
        student_kcd_align_fixed_semantic_teacher=True,
        student_kcd_align_local=False,
        student_kcd_align_local_k=20,
        student_kcd_align_local_weight=0.5,
        student_kcd_align_local_diff_weight=0.5,
        student_kcd_align_count_aware=False,
        student_kcd_align_count_w_min=0.5,
        student_kcd_align_count_w_max=2.0,
        student_kcd_align_warmup_epoch=3,
        student_kcd_align_ramp_epoch=5,
        # Item-only KCD-Beh alignment.
        use_item_kcd_align=False,
        item_kcd_align_lambda=0.01,
        item_kcd_align_temperature=0.1,
        item_kcd_align_dim=64,
        item_kcd_align_hidden_dim=128,
        item_kcd_align_dropout=0.2,
        item_kcd_align_fixed_semantic_teacher=True,
        item_kcd_align_local=False,
        item_kcd_align_local_k=20,
        item_kcd_align_local_weight=0.5,
        item_kcd_align_local_diff_weight=0.5,
        item_kcd_align_count_aware=False,
        item_kcd_align_count_w_min=0.5,
        item_kcd_align_count_w_max=2.0,
        item_kcd_align_warmup_epoch=3,
        item_kcd_align_ramp_epoch=5,
    ):
        super().__init__()

        self.net = KaNCDPrismCDNet(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
            student_semantics=student_semantics,
            item_semantics=item_semantics,
            student_kc_mastery=student_kc_mastery,
            item_kc_requirements=item_kc_requirements,
            student_reasoning=student_reasoning,
            item_reasoning=item_reasoning,
            student_error=student_error,
            item_error=item_error,
            student_traits=student_traits,
            student_steps=student_steps,
            item_steps=item_steps,
            warm_item_mask=warm_item_mask,
            item_base_mode=item_base_mode,
            cold_student_mask=cold_student_mask,
            student_base_mode=student_base_mode,
            cold_student_sem_mode=cold_student_sem_mode,
            mf_type=mf_type,
            dim=dim if dim is not None else knowledge_n,
            use_stu_sem=use_stu_sem,
            use_item_sem=use_item_sem,
            use_item_emb_sem=use_item_emb_sem,
            use_item_disc_sem=use_item_disc_sem,
            use_pair_gap=use_pair_gap,
            use_node_loss=use_node_loss,
            use_pair_loss=use_pair_loss,
            student_sem_fusion=student_sem_fusion,
            stu_alpha_init=stu_alpha_init,
            stu_alpha_trainable=stu_alpha_trainable,
            stu_gate_scale=stu_gate_scale,
            item_alpha_init=item_alpha_init,
            item_alpha_trainable=item_alpha_trainable,
            item_disc_alpha_init=item_disc_alpha_init,
            item_disc_alpha_trainable=item_disc_alpha_trainable,
            pair_gap_alpha_init=pair_gap_alpha_init,
            pair_gap_alpha_trainable=pair_gap_alpha_trainable,
            student_sem_inject_mode=student_sem_inject_mode,
            stu_stat_source=stu_stat_source,
            stu_stat_fusion=stu_stat_fusion,
            stu_stat_weight=stu_stat_weight,
            stu_stat_w_max=stu_stat_w_max,
            stu_emb_count_fusion=stu_emb_count_fusion,
            stu_emb_count_w_max=stu_emb_count_w_max,
            student_inter_count=student_inter_count,
            item_inter_count=item_inter_count,
            use_stu_node_loss=use_stu_node_loss,
            use_item_node_loss=use_item_node_loss,
            lambda_node=lambda_node,
            lambda_pair=lambda_pair,
            pair_gap_mode=pair_gap_mode,
            pair_gap_feature_mode=pair_gap_feature_mode,
            pair_gap_score_source=pair_gap_score_source,
            pair_gap_score_activation=pair_gap_score_activation,
            pair_gap_score_max=pair_gap_score_max,
            pair_gap_target_norm=pair_gap_target_norm,
            pair_gap_target_max=pair_gap_target_max,
            pair_gap_beta_init=pair_gap_beta_init,
            pair_gap_beta_trainable=pair_gap_beta_trainable,
            pair_gap_zero_init=pair_gap_zero_init,
            pair_gap_penalty_warmup_epoch=pair_gap_penalty_warmup_epoch,
            pair_gap_penalty_ramp_epoch=pair_gap_penalty_ramp_epoch,
            pair_loss_type=pair_loss_type,
            pair_loss_target_transform=pair_loss_target_transform,
            pair_loss_warmup_epoch=pair_loss_warmup_epoch,
            pair_loss_ramp_epoch=pair_loss_ramp_epoch,
            node_loss_mode=node_loss_mode,
            node_loss_warmup_epoch=node_loss_warmup_epoch,
            node_loss_ramp_epoch=node_loss_ramp_epoch,
            stu_node_low_count_threshold=stu_node_low_count_threshold,
            use_stu_prior_reg=use_stu_prior_reg,
            stu_prior_reg_source=stu_prior_reg_source,
            stu_prior_reg_loss=stu_prior_reg_loss,
            stu_prior_reg_weight=stu_prior_reg_weight,
            stu_prior_reg_w_max=stu_prior_reg_w_max,
            stu_prior_reg_fusion=stu_prior_reg_fusion,
            stu_prior_reg_warmup_epoch=stu_prior_reg_warmup_epoch,
            stu_prior_reg_ramp_epoch=stu_prior_reg_ramp_epoch,
            stu_prior_reg_detach_prior=stu_prior_reg_detach_prior,
            stu_prior_reg_sigma=stu_prior_reg_sigma,
            stu_prior_reg_posterior_sigma=stu_prior_reg_posterior_sigma,
            use_student_kcd_align=use_student_kcd_align,
            student_kcd_align_lambda=student_kcd_align_lambda,
            student_kcd_align_temperature=student_kcd_align_temperature,
            student_kcd_align_dim=student_kcd_align_dim,
            student_kcd_align_hidden_dim=student_kcd_align_hidden_dim,
            student_kcd_align_dropout=student_kcd_align_dropout,
            student_kcd_align_fixed_semantic_teacher=student_kcd_align_fixed_semantic_teacher,
            student_kcd_align_local=student_kcd_align_local,
            student_kcd_align_local_k=student_kcd_align_local_k,
            student_kcd_align_local_weight=student_kcd_align_local_weight,
            student_kcd_align_local_diff_weight=student_kcd_align_local_diff_weight,
            student_kcd_align_count_aware=student_kcd_align_count_aware,
            student_kcd_align_count_w_min=student_kcd_align_count_w_min,
            student_kcd_align_count_w_max=student_kcd_align_count_w_max,
            student_kcd_align_warmup_epoch=student_kcd_align_warmup_epoch,
            student_kcd_align_ramp_epoch=student_kcd_align_ramp_epoch,
            use_item_kcd_align=use_item_kcd_align,
            item_kcd_align_lambda=item_kcd_align_lambda,
            item_kcd_align_temperature=item_kcd_align_temperature,
            item_kcd_align_dim=item_kcd_align_dim,
            item_kcd_align_hidden_dim=item_kcd_align_hidden_dim,
            item_kcd_align_dropout=item_kcd_align_dropout,
            item_kcd_align_fixed_semantic_teacher=item_kcd_align_fixed_semantic_teacher,
            item_kcd_align_local=item_kcd_align_local,
            item_kcd_align_local_k=item_kcd_align_local_k,
            item_kcd_align_local_weight=item_kcd_align_local_weight,
            item_kcd_align_local_diff_weight=item_kcd_align_local_diff_weight,
            item_kcd_align_count_aware=item_kcd_align_count_aware,
            item_kcd_align_count_w_min=item_kcd_align_count_w_min,
            item_kcd_align_count_w_max=item_kcd_align_count_w_max,
            item_kcd_align_warmup_epoch=item_kcd_align_warmup_epoch,
            item_kcd_align_ramp_epoch=item_kcd_align_ramp_epoch,
        )

        self.log_name = log_name
        self.best_model = best_model
        self.student_base_mode = student_base_mode

    def _write_log(self, msg):
        print(msg)
        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    @staticmethod
    def _is_better(current, best, monitor, min_delta):
        if best is None:
            return True
        if monitor in ["auc", "accuracy"]:
            return current > best + min_delta
        if monitor == "rmse":
            return current < best - min_delta
        raise ValueError(f"Unsupported monitor metric: {monitor}")

    @staticmethod
    def _get_monitor_value(auc, accuracy, rmse, monitor):
        if monitor == "auc":
            return auc
        if monitor == "accuracy":
            return accuracy
        if monitor == "rmse":
            return rmse
        raise ValueError(f"Unsupported monitor metric: {monitor}")

    def train(
        self,
        train_data,
        test_data=None,
        epoch=10,
        device="cpu",
        lr=0.002,
        silence=False,
        early_stop=False,
        patience=5,
        min_delta=1e-4,
        monitor="auc"
    ):
        monitor = monitor.lower()

        if monitor not in ["auc", "accuracy", "rmse"]:
            raise ValueError(f"Unsupported monitor metric: {monitor}")
        if patience < 1:
            raise ValueError(f"patience should be >= 1, got {patience}")

        if early_stop and test_data is None:
            self._write_log("[WARN] early_stop=True but validation data is None, early stopping disabled.")
            early_stop = False

        last_time = time.time()
        self.net = self.net.to(device)

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.net.parameters(), lr=lr)

        best_metric = None
        best_epoch = -1
        bad_count = 0

        if early_stop:
            self._write_log(
                f"Early stopping enabled: monitor={monitor}, "
                f"patience={patience}, min_delta={min_delta}"
            )

        for epoch_i in range(epoch):
            self.net.train()

            epoch_bce, epoch_aux, epoch_total = [], [], []

            diag_acc = {
                "node_loss": [],
                "pair_loss": [],
                "gap_pred_mean": [],
                "gap_tgt_mean": [],
                "kc_gap_mean": [],
                "reason_gap_mean": [],
                "error_gap_mean": [],
                "step_gap_mean": [],
                "error_risk_mean": [],
                "trait_risk_mean": [],
                "stu_stat_w_mean": [],
                "stat_prior_diff": [],
                "stat_shift": [],
                "stu_gate_effect": [],
                "stu_sem_effect": [],
                "stu_emb_sem_w_mean": [],
                "gap_raw_mean": [],
                "gap_raw_std": [],
                "gap_score_mean": [],
                "gap_score_std": [],
                "gap_score_min": [],
                "gap_score_max": [],
                "beta_gap": [],
                "beta_gap_base": [],
                "pair_gap_penalty_scale": [],
                "gap_penalty_mean": [],
                "match_score_mean": [],
                "risk_score_mean": [],
                "pair_delta_mean": [],
                "pair_delta_abs_mean": [],
                "pair_delta_pos_ratio": [],
                "pair_delta_centered_mean": [],
                "pair_delta_centered_abs_mean": [],
                "pair_uncertainty_mean": [],
                "pair_correction_mean": [],
                "pair_correction_abs_mean": [],
                "base_logit_mean": [],
                "final_logit_mean": [],
                "lambda_pair_eff": [],
                "lambda_node_eff": [],
                "stu_prior_reg_loss": [],
                "stu_prior_reg_w_mean": [],
                "stu_prior_reg_diff": [],
                "lambda_stu_prior_eff": [],
                "student_kcd_align_loss": [],
                "student_kcd_global": [],
                "student_kcd_local": [],
                "student_kcd_unique_n": [],
                "lambda_student_kcd_eff": [],
                "item_kcd_align_loss": [],
                "item_kcd_global": [],
                "item_kcd_local": [],
                "item_kcd_unique_n": [],
                "lambda_item_kcd_eff": [],
            }

            # Label-wise pair diagnostics.
            #
            # We keep weighted sums rather than averaging per-batch means,
            # because SHNU is highly label-imbalanced and the number of y=0
            # samples can vary a lot from batch to batch.
            label_pair_diag = {
                "y1": {
                    "n": 0.0,
                    "delta_sum": 0.0,
                    "delta_abs_sum": 0.0,
                    "delta_pos_sum": 0.0,
                    "corr_sum": 0.0,
                    "corr_abs_sum": 0.0,
                },
                "y0": {
                    "n": 0.0,
                    "delta_sum": 0.0,
                    "delta_abs_sum": 0.0,
                    "delta_pos_sum": 0.0,
                    "corr_sum": 0.0,
                    "corr_abs_sum": 0.0,
                },
            }

            for batch_data in tqdm(train_data, f"Epoch {epoch_i + 1}/{epoch}", disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data

                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred, aux_total, node_loss, pair_loss, diag = self.net(
                    user_id,
                    item_id,
                    knowledge_emb,
                    epoch_i=epoch_i
                )

                bce_loss = loss_function(pred, y)
                loss = bce_loss + aux_total

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_bce.append(float(bce_loss.detach().cpu().item()))
                epoch_aux.append(float(aux_total.detach().cpu().item()))
                epoch_total.append(float(loss.detach().cpu().item()))

                for k in diag_acc.keys():
                    if k in diag:
                        diag_acc[k].append(float(diag[k].detach().cpu().item()))

                # Accumulate label-wise match-risk diagnostics.
                # Only available for logit_match_risk / logit_match_risk_gate
                # where pair_delta_vec and pair_correction_vec are produced.
                if "pair_delta_vec" in diag and "pair_correction_vec" in diag:
                    with torch.no_grad():
                        delta_vec = diag["pair_delta_vec"].view(-1).detach()
                        corr_vec = diag["pair_correction_vec"].view(-1).detach()
                        y_vec = y.view(-1).detach()

                        masks = {
                            "y1": y_vec > 0.5,
                            "y0": y_vec <= 0.5,
                        }

                        for label_name, mask in masks.items():
                            n = float(mask.sum().detach().cpu().item())
                            if n <= 0:
                                continue

                            d = delta_vec[mask]
                            c = corr_vec[mask]

                            label_pair_diag[label_name]["n"] += n
                            label_pair_diag[label_name]["delta_sum"] += float(d.sum().detach().cpu().item())
                            label_pair_diag[label_name]["delta_abs_sum"] += float(d.abs().sum().detach().cpu().item())
                            label_pair_diag[label_name]["delta_pos_sum"] += float((d > 0).float().sum().detach().cpu().item())
                            label_pair_diag[label_name]["corr_sum"] += float(c.sum().detach().cpu().item())
                            label_pair_diag[label_name]["corr_abs_sum"] += float(c.abs().sum().detach().cpu().item())

            now = time.time()

            bce_m = float(np.mean(epoch_bce)) if epoch_bce else 0.0
            aux_m = float(np.mean(epoch_aux)) if epoch_aux else 0.0
            total_m = float(np.mean(epoch_total)) if epoch_total else 0.0
            diag_mean = {k: float(np.mean(v)) if v else 0.0 for k, v in diag_acc.items()}

            def _safe_label_stat(label_name, key_sum):
                n = label_pair_diag[label_name]["n"]
                if n <= 0:
                    return 0.0
                return float(label_pair_diag[label_name][key_sum] / n)

            diag_mean.update({
                "pair_label_n_y1": float(label_pair_diag["y1"]["n"]),
                "pair_label_n_y0": float(label_pair_diag["y0"]["n"]),

                "pair_delta_mean_y1": _safe_label_stat("y1", "delta_sum"),
                "pair_delta_mean_y0": _safe_label_stat("y0", "delta_sum"),
                "pair_delta_abs_mean_y1": _safe_label_stat("y1", "delta_abs_sum"),
                "pair_delta_abs_mean_y0": _safe_label_stat("y0", "delta_abs_sum"),
                "pair_delta_pos_ratio_y1": _safe_label_stat("y1", "delta_pos_sum"),
                "pair_delta_pos_ratio_y0": _safe_label_stat("y0", "delta_pos_sum"),

                "pair_correction_mean_y1": _safe_label_stat("y1", "corr_sum"),
                "pair_correction_mean_y0": _safe_label_stat("y0", "corr_sum"),
                "pair_correction_abs_mean_y1": _safe_label_stat("y1", "corr_abs_sum"),
                "pair_correction_abs_mean_y0": _safe_label_stat("y0", "corr_abs_sum"),
            })

            msg = (
                f"[Epoch {epoch_i + 1}/{epoch}] "
                f"loss(total={total_m:.6f}, bce={bce_m:.6f}, aux={aux_m:.6f}, "
                f"aux/bce={aux_m / (bce_m + 1e-12):.4f}) | "
                f"node={diag_mean['node_loss']:.6f} pair={diag_mean['pair_loss']:.6f} | "
                f"lambda(node={diag_mean['lambda_node_eff']:.6f}, pair={diag_mean['lambda_pair_eff']:.6f}) | "
                f"stat_prior(w={diag_mean['stu_stat_w_mean']:.4f}, diff={diag_mean['stat_prior_diff']:.4f}, "
                f"shift={diag_mean['stat_shift']:.4f}) "
                f"prior_reg(loss={diag_mean['stu_prior_reg_loss']:.6f}, w={diag_mean['stu_prior_reg_w_mean']:.4f}, diff={diag_mean['stu_prior_reg_diff']:.4f}, lambda={diag_mean['lambda_stu_prior_eff']:.6f}) "
                f"stu_kcd(loss={diag_mean['student_kcd_align_loss']:.6f}, global={diag_mean['student_kcd_global']:.6f}, local={diag_mean['student_kcd_local']:.6f}, lambda={diag_mean['lambda_student_kcd_eff']:.6f}, uniq={diag_mean['student_kcd_unique_n']:.1f}) "
                f"item_kcd(loss={diag_mean['item_kcd_align_loss']:.6f}, global={diag_mean['item_kcd_global']:.6f}, local={diag_mean['item_kcd_local']:.6f}, lambda={diag_mean['lambda_item_kcd_eff']:.6f}, uniq={diag_mean['item_kcd_unique_n']:.1f}) "
                f"emb_w={diag_mean['stu_emb_sem_w_mean']:.4f} sem_effect={diag_mean['stu_sem_effect']:.4f} gate_effect={diag_mean['stu_gate_effect']:.4f} | "
                f"gap(raw_mean={diag_mean['gap_raw_mean']:.4f}, raw_std={diag_mean['gap_raw_std']:.4f}, "
                f"score_mean={diag_mean['gap_score_mean']:.4f}, score_std={diag_mean['gap_score_std']:.4f}, "
                f"score_min={diag_mean['gap_score_min']:.4f}, score_max={diag_mean['gap_score_max']:.4f}, "
                f"beta/gamma={diag_mean['beta_gap']:.6f}, base={diag_mean['beta_gap_base']:.6f}, scale={diag_mean['pair_gap_penalty_scale']:.3f}, penalty={diag_mean['gap_penalty_mean']:.6f}, "
                f"tgt={diag_mean['gap_tgt_mean']:.4f}) | "
                f"match_risk(match={diag_mean['match_score_mean']:.4f}, risk={diag_mean['risk_score_mean']:.4f}, "
                f"delta={diag_mean['pair_delta_mean']:.4f}, abs_delta={diag_mean['pair_delta_abs_mean']:.4f}, "
                f"center={diag_mean['pair_delta_centered_mean']:.4f}, abs_center={diag_mean['pair_delta_centered_abs_mean']:.4f}, "
                f"pos={diag_mean['pair_delta_pos_ratio']:.3f}, unc={diag_mean['pair_uncertainty_mean']:.4f}, "
                f"corr={diag_mean['pair_correction_mean']:.6f}, abs_corr={diag_mean['pair_correction_abs_mean']:.6f}) | "
                f"label_pair("
                f"n1={diag_mean['pair_label_n_y1']:.0f}, n0={diag_mean['pair_label_n_y0']:.0f}, "
                f"d_y1={diag_mean['pair_delta_mean_y1']:.4f}, d_y0={diag_mean['pair_delta_mean_y0']:.4f}, "
                f"pos_y1={diag_mean['pair_delta_pos_ratio_y1']:.3f}, pos_y0={diag_mean['pair_delta_pos_ratio_y0']:.3f}, "
                f"corr_y1={diag_mean['pair_correction_mean_y1']:.6f}, corr_y0={diag_mean['pair_correction_mean_y0']:.6f}, "
                f"abs_corr_y1={diag_mean['pair_correction_abs_mean_y1']:.6f}, abs_corr_y0={diag_mean['pair_correction_abs_mean_y0']:.6f}) | "
                f"logit(base={diag_mean['base_logit_mean']:.4f}, final={diag_mean['final_logit_mean']:.4f}) | "
                f"kc_gap={diag_mean['kc_gap_mean']:.4f} reason_gap={diag_mean['reason_gap_mean']:.4f} "
                f"error_gap={diag_mean['error_gap_mean']:.4f} step_gap={diag_mean['step_gap_mean']:.4f} "
                f"error_risk={diag_mean['error_risk_mean']:.4f} trait_risk={diag_mean['trait_risk_mean']:.4f} | "
                f"time={now - last_time:.2f}s"
            )

            self._write_log(msg)
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(
                    test_data,
                    device=device,
                    save=False,
                    name="Valid",
                    silence=silence
                )

                current_metric = self._get_monitor_value(auc, accuracy, rmse, monitor)

                msg2 = (
                    "[Epoch %d/%d] valid auc: %.6f, accuracy: %.6f, rmse: %.6f, %s: %.6f"
                    % (epoch_i + 1, epoch, auc, accuracy, rmse, monitor, current_metric)
                )

                self._write_log(msg2)

                if self._is_better(current_metric, best_metric, monitor, min_delta):
                    best_metric = current_metric
                    best_epoch = epoch_i + 1
                    bad_count = 0

                    self._write_log(
                        f"Update best model! best_epoch={best_epoch}, best_{monitor}={best_metric:.6f}"
                    )
                    self.save(self.best_model)

                else:
                    bad_count += 1

                    self._write_log(
                        f"No improvement. bad_count={bad_count}/{patience}, "
                        f"best_epoch={best_epoch}, best_{monitor}={best_metric:.6f}"
                    )

                    if early_stop and bad_count >= patience:
                        self._write_log(
                            f"Early stopped at epoch {epoch_i + 1}. "
                            f"best_epoch={best_epoch}, best_{monitor}={best_metric:.6f}"
                        )
                        break

                self.net.train()

    def eval(self, test_data, device="cpu", save=False, name="Eval", silence=False):
        if save and name == "Eval":
            name = "Test"

        self.net = self.net.to(device)
        self.net.eval()

        y_true, y_pred = [], []

        with torch.no_grad():
            for batch_data in tqdm(test_data, name, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data

                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                out = self.net(user_id, item_id, knowledge_emb, epoch_i=None)
                pred = out[0] if isinstance(out, (tuple, list)) else out

                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred, dtype=np.float32)
        y_true_bin = (y_true_arr >= 0.5).astype(np.int32)

        if len(np.unique(y_true_bin)) < 2:
            auc = 0.5
        else:
            auc = roc_auc_score(y_true_bin, y_pred_arr)

        mse = mean_squared_error(y_true_bin, y_pred_arr)
        rmse = float(np.sqrt(mse))

        y_pred_bin = (y_pred_arr >= 0.5).astype(np.int32)
        acc = float((y_true_bin == y_pred_bin).mean())

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("%s auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (name, auc, acc, rmse))

        return auc, acc, rmse

    def save(self, filepath):
        dirpath = os.path.dirname(filepath)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        torch.save(self.net.state_dict(), filepath)
        print(f"[INFO] KaNCD-PriSM-CD model saved to {filepath}")

    def load(self, filepath, load_feature_buffers=False):
        state = torch.load(filepath, map_location="cpu")

        if load_feature_buffers:
            self.net.load_state_dict(state)
            print(f"[INFO] KaNCD-PriSM-CD model loaded from {filepath}")
            print("[INFO] feature buffers loaded from checkpoint")
            return

        buffer_prefixes = [
            "student_semantics",
            "item_semantics",
            "student_kc_mastery",
            "item_kc_requirements",
            "student_reasoning",
            "item_reasoning",
            "student_error",
            "item_error",
            "student_traits",
            "student_steps",
            "item_steps",
            "warm_item_mask",
            "cold_student_mask",
            "student_inter_count",
            "item_inter_count",
        ]

        remove_keys = [
            key for key in list(state.keys())
            if any(key.startswith(p) for p in buffer_prefixes)
        ]
        for key in remove_keys:
            state.pop(key)

        incompatible = self.net.load_state_dict(state, strict=False)
        print(f"[INFO] KaNCD-PriSM-CD model loaded from {filepath}")
        print(f"[INFO] skipped feature buffers: {len(remove_keys)}")
        print(f"[INFO] missing keys: {incompatible.missing_keys}")
        print(f"[INFO] unexpected keys: {incompatible.unexpected_keys}")

    def adapt_student_embeddings(
        self,
        support_data,
        device="cpu",
        lr=1e-2,
        steps=20,
        silence=False,
        init_cold_emb="zero",
        use_aux_loss=False
    ):
        if support_data is None:
            self._write_log("[WARN] support_data is None, skip cold adaptation.")
            return

        self.net = self.net.to(device)
        self.net.eval()

        old_student_base_mode = self.net.student_base_mode
        self.net.student_base_mode = "normal"
        self.student_base_mode = "normal"

        support_user_ids = []
        for batch_data in support_data:
            user_id, _, _, _ = batch_data
            support_user_ids.append(user_id.detach().cpu())

        if len(support_user_ids) == 0:
            self._write_log("[WARN] empty support_data, skip cold adaptation.")
            return

        support_user_ids = torch.cat(support_user_ids).unique().long().to(device)

        for p in self.net.parameters():
            p.requires_grad = False
        self.net.student_emb.weight.requires_grad = True

        with torch.no_grad():
            if init_cold_emb == "zero":
                self.net.student_emb.weight[support_user_ids] = 0.0
            elif init_cold_emb == "warm_mean":
                warm_mask = self.net.cold_student_mask.to(device) > 0.5
                warm_emb = self.net.student_emb.weight[warm_mask]
                warm_mean = warm_emb.mean(dim=0, keepdim=True) if warm_emb.size(0) > 0 else torch.zeros_like(self.net.student_emb.weight[:1])
                self.net.student_emb.weight[support_user_ids] = warm_mean
            elif init_cold_emb == "current":
                pass
            else:
                raise ValueError(f"Unsupported init_cold_emb: {init_cold_emb}")

        grad_mask = torch.zeros_like(self.net.student_emb.weight, device=device)
        grad_mask[support_user_ids] = 1.0

        hook = self.net.student_emb.weight.register_hook(lambda grad: grad * grad_mask)

        optimizer = optim.Adam([self.net.student_emb.weight], lr=lr)
        loss_function = nn.BCELoss()

        self._write_log("=" * 80)
        self._write_log("KaNCD-PriSM-CD few-shot cold adaptation started.")
        self._write_log(f"old_student_base_mode: {old_student_base_mode}")
        self._write_log("new_student_base_mode: normal")
        self._write_log(f"adapt_lr: {lr}, adapt_steps: {steps}")
        self._write_log(f"init_cold_emb: {init_cold_emb}, use_aux_loss: {use_aux_loss}")
        self._write_log(f"adapt_student_count: {support_user_ids.numel()}")
        self._write_log("=" * 80)

        for step in range(steps):
            losses = []
            for batch_data in tqdm(support_data, f"Cold Adapt Step {step}", disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                out = self.net(user_id, item_id, knowledge_emb, epoch_i=None)
                pred = out[0] if isinstance(out, (tuple, list)) else out
                aux_total = out[1] if isinstance(out, (tuple, list)) else torch.tensor(0.0, device=device)

                bce_loss = loss_function(pred, y)
                loss = bce_loss + aux_total if use_aux_loss else bce_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu().item()))

            self._write_log(f"[Cold Adapt Step {step}] loss={np.mean(losses):.6f}")

        hook.remove()
        for p in self.net.parameters():
            p.requires_grad = True

        self.net.student_base_mode = "normal"
        self.student_base_mode = "normal"
        self._write_log("KaNCD-PriSM-CD few-shot cold adaptation finished.")

    def get_embeddings(self):
        return self.net.get_embeddings()


# Backward-friendly aliases.
KaNCD_sem = KaNCD_prism_cd
KaNCD_prism_cd = KaNCD_prism_cd
