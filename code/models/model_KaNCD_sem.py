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


def cosine_mse_loss(x, y):
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    cos = 1.0 - (x * y).sum(dim=-1)
    mse = F.mse_loss(x, y, reduction="none").mean(dim=-1)
    return (cos + mse).mean()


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

    def forward(self, x):
        h = self.backbone(x)
        delta_disc = self.to_disc(h)
        gap_score = self.to_gap_score(h).view(-1)
        return h, delta_disc, gap_score


class KaNCDNet_sem(nn.Module):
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

        # New student-side routing switches.
        # none: do not use student-side semantic injection
        # emb: use student_sem_fusion to inject into student embedding
        # emb_gate: force/use gate-style embedding injection
        # emb_residual: force/use residual-style embedding injection
        # stat_prior: inject student prior into stat_emb only
        # emb_plus_stat_prior: embedding injection + stat_emb prior
        # emb_gate_plus_stat_prior: gate embedding injection + stat_emb prior
        student_sem_inject_mode="emb",
        stu_stat_source="kc_mastery",
        stu_stat_fusion="fixed",
        stu_stat_weight=0.05,
        stu_stat_w_max=0.10,
        student_inter_count=None,

        # Split node loss and make auxiliary weights tunable.
        use_stu_node_loss=None,
        use_item_node_loss=None,
        lambda_node=0.05,
        lambda_pair=0.10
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

        # Split node losses. If None, keep backward-compatible behavior.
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

        self.register_buffer(
            "student_inter_count",
            torch.tensor(student_inter_count, dtype=torch.float32)
        )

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

        self.register_buffer(
            "student_semantics_warm_mean",
            (self.student_semantics * warm_mask).sum(dim=0) / warm_denom
        )
        self.register_buffer(
            "student_kc_mastery_warm_mean",
            (self.student_kc_mastery * warm_mask).sum(dim=0) / warm_denom
        )
        self.register_buffer(
            "student_reasoning_warm_mean",
            (self.student_reasoning * warm_mask).sum(dim=0) / warm_denom
        )
        self.register_buffer(
            "student_error_warm_mean",
            (self.student_error * warm_mask).sum(dim=0) / warm_denom
        )
        self.register_buffer(
            "student_traits_warm_mean",
            (self.student_traits * warm_mask).sum(dim=0) / warm_denom
        )
        self.register_buffer(
            "student_steps_warm_mean",
            (self.student_steps * warm_mask).sum(dim=0) / warm_denom
        )

        self.student_emb = nn.Embedding(self.student_n, self.emb_dim)
        self.exercise_emb = nn.Embedding(self.exer_n, self.emb_dim)
        self.knowledge_emb = nn.Parameter(torch.zeros(self.knowledge_n, self.emb_dim))
        self.e_discrimination = nn.Embedding(self.exer_n, 1)

        if self.mf_type == "gmf":
            self.k_diff_full = nn.Linear(self.emb_dim, 1)
            self.stat_full = nn.Linear(self.emb_dim, 1)
        elif self.mf_type == "ncf1":
            self.k_diff_full = nn.Linear(2 * self.emb_dim, 1)
            self.stat_full = nn.Linear(2 * self.emb_dim, 1)
        elif self.mf_type == "ncf2":
            self.k_diff_full1 = nn.Linear(2 * self.emb_dim, self.emb_dim)
            self.k_diff_full2 = nn.Linear(self.emb_dim, 1)
            self.stat_full1 = nn.Linear(2 * self.emb_dim, self.emb_dim)
            self.stat_full2 = nn.Linear(self.emb_dim, 1)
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

        # New stat_emb-level semantic prior heads.
        self.student_sem_to_stat = nn.Linear(sem_hidden, self.knowledge_n)
        self.student_stat_gate = nn.Linear(sem_hidden, 1)

        self.item_sem_encoder = ItemSemanticEncoder(
            item_sem_dim=self.item_semantics.shape[1],
            emb_dim=self.emb_dim,
            sem_hidden=sem_hidden
        )

        gap_dim = (
            self.student_kc_mastery.shape[1]
            + self.student_reasoning.shape[1]
            + self.student_error.shape[1]
            + self.student_traits.shape[1]
            + self.student_steps.shape[1]
        )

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

        self.prednet_full1 = PosLinear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        self.student_node_proj = nn.Linear(self.emb_dim, sem_hidden)
        self.item_node_proj = nn.Linear(self.emb_dim + 1, sem_hidden)

        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

        nn.init.xavier_normal_(self.knowledge_emb)

    def _use_student_emb_sem(self):
        return self.student_sem_inject_mode in [
            "emb",
            "emb_gate",
            "emb_residual",
            "emb_plus_stat_prior",
            "emb_gate_plus_stat_prior",
        ]

    def _use_student_stat_prior(self):
        return self.student_sem_inject_mode in [
            "stat_prior",
            "emb_plus_stat_prior",
            "emb_gate_plus_stat_prior",
        ]

    def _effective_student_fusion(self):
        if self.student_sem_inject_mode in ["emb_gate", "emb_gate_plus_stat_prior"]:
            return "gate"
        if self.student_sem_inject_mode == "emb_residual":
            return "residual"
        return self.student_sem_fusion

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
            return torch.full(
                (batch_size, 1),
                self.stu_stat_weight,
                device=device,
                dtype=torch.float32
            )

        if self.stu_stat_fusion == "count_sqrt":
            count = self.student_inter_count[stu_id].unsqueeze(-1)
            return self.stu_stat_w_max / torch.sqrt(count + 1.0)

        if self.stu_stat_fusion == "learnable":
            if stu_sem_latent is None:
                raise ValueError("stu_sem_latent is required when stu_stat_fusion='learnable'")
            return self.stu_stat_w_max * torch.sigmoid(self.student_stat_gate(stu_sem_latent))

        raise ValueError(f"Unsupported stu_stat_fusion: {self.stu_stat_fusion}")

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
                    f"expected knowledge_n={self.knowledge_n}"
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
            exer_base = item_warm * exer_base
            disc_base = item_warm * disc_base
            return exer_base, disc_base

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
        error_gap = torch.abs(item_error - stu_error)
        error_gap_score = error_gap.mean(dim=-1)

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

        gap_feat = torch.cat([kc_gap, reason_gap, error_gap, stu_traits, step_gap], dim=-1)

        gap_target_raw = (
            kc_gap_score
            + 0.5 * reason_gap_score
            + 0.3 * error_gap_score
            + 0.4 * step_gap_score
            + 0.2 * trait_score
        )

        # Kept for backward compatibility. If you later switch pair gap to logit penalty,
        # consider replacing this batch normalization with a fixed/global scale.
        gap_target = (gap_target_raw - gap_target_raw.mean()) / (gap_target_raw.std() + 1e-6)

        return gap_feat, gap_target, {
            "kc_gap_mean": kc_gap_score.detach(),
            "reason_gap_mean": reason_gap_score.detach(),
            "error_gap_mean": error_gap_score.detach(),
            "step_gap_mean": step_gap_score.detach(),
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
            stat_emb = torch.sigmoid(
                self.stat_full(torch.cat((stu_expand, knowledge_expand), dim=-1))
            ).view(batch_size, -1)
        elif self.mf_type == "ncf2":
            stat_emb = torch.sigmoid(
                self.stat_full1(torch.cat((stu_expand, knowledge_expand), dim=-1))
            )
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
            k_difficulty = torch.sigmoid(
                self.k_diff_full(torch.cat((exer_expand, knowledge_expand), dim=-1))
            ).view(batch_size, -1)
        elif self.mf_type == "ncf2":
            k_difficulty = torch.sigmoid(
                self.k_diff_full1(torch.cat((exer_expand, knowledge_expand), dim=-1))
            )
            k_difficulty = torch.sigmoid(self.k_diff_full2(k_difficulty)).view(batch_size, -1)
        else:
            raise ValueError(f"Unsupported mf_type: {self.mf_type}")

        return k_difficulty

    def forward(self, stu_id, input_exercise, input_knowledge_point):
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

            # New diagnostics for stat_emb-level prior.
            "stu_stat_w_mean": torch.tensor(0.0, device=stu_id.device),
            "stat_prior_diff": torch.tensor(0.0, device=stu_id.device),
            "stat_shift": torch.tensor(0.0, device=stu_id.device),
            "stu_gate_effect": torch.tensor(0.0, device=stu_id.device),
        }

        stu_sem_latent = None
        item_sem_latent = None

        need_stu_sem_latent = self.use_stu_sem and self.student_sem_inject_mode != "none"

        if need_stu_sem_latent:
            stu_sem_vec = self.get_student_feature(
                self.student_semantics,
                self.student_semantics_warm_mean,
                stu_id
            )

            stu_sem_latent, delta_stu_emb = self.student_sem_encoder(stu_sem_vec)

            # Embedding-level student semantic injection.
            if self._use_student_emb_sem():
                effective_fusion = self._effective_student_fusion()

                if effective_fusion == "residual":
                    stu_emb = stu_base + self.alpha_s * delta_stu_emb

                elif effective_fusion == "gate":
                    gate = torch.sigmoid(self.student_sem_gate(stu_sem_latent))
                    gate_centered = 2.0 * gate - 1.0
                    stu_emb = stu_base * (1.0 + self.stu_gate_scale * gate_centered)

                    gate_delta = stu_emb - stu_base
                    diag["stu_gate_effect"] = (
                        gate_delta.norm(dim=-1) / (stu_base.norm(dim=-1) + 1e-8)
                    ).mean().detach()

                else:
                    raise ValueError(f"Unsupported student_sem_fusion: {effective_fusion}")

        if self.use_item_sem:
            item_sem_vec = self.item_semantics[input_exercise]
            item_sem_latent, delta_exer_emb, delta_disc_item = self.item_sem_encoder(item_sem_vec)

            if self.use_item_emb_sem:
                exer_emb = exer_base + self.alpha_e * delta_exer_emb

            if self.use_item_disc_sem:
                disc_term = disc_term + self.alpha_item_disc * delta_disc_item

        if self.use_pair_gap:
            gap_feat, gap_target, gap_parts = self.build_pair_gap(stu_id, input_exercise)
            _, delta_disc_gap, gap_score_pred = self.pair_gap_encoder(gap_feat)

            disc_term = disc_term + self.alpha_gap_disc * delta_disc_gap

            if self.use_pair_loss:
                pair_loss = F.mse_loss(gap_score_pred, gap_target.detach())

            diag["gap_pred_mean"] = gap_score_pred.mean().detach()
            diag["gap_tgt_mean"] = gap_target.mean().detach()
            diag["kc_gap_mean"] = gap_parts["kc_gap_mean"].mean().detach()
            diag["reason_gap_mean"] = gap_parts["reason_gap_mean"].mean().detach()
            diag["error_gap_mean"] = gap_parts["error_gap_mean"].mean().detach()
            diag["step_gap_mean"] = gap_parts["step_gap_mean"].mean().detach()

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

        k_difficulty = self.compute_k_difficulty(exer_emb, knowledge_emb)
        e_discrimination = torch.sigmoid(disc_term)

        input_x = e_discrimination * (stat_emb - k_difficulty) * input_knowledge_point
        input_x = self.drop_1(torch.tanh(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.tanh(self.prednet_full2(input_x)))
        output = torch.sigmoid(self.prednet_full3(input_x)).view(-1)

        if self.use_node_loss:
            node_terms = []

            if (
                self.use_stu_node_loss
                and self.use_stu_sem
                and stu_sem_latent is not None
                and self.student_sem_inject_mode != "none"
            ):
                stu_node_repr = self.student_node_proj(stu_base)
                node_terms.append(cosine_mse_loss(stu_node_repr, stu_sem_latent.detach()))

            if self.use_item_node_loss and self.use_item_sem and item_sem_latent is not None:
                item_node_repr = self.item_node_proj(torch.cat([exer_base, disc_base], dim=-1))
                node_terms.append(cosine_mse_loss(item_node_repr, item_sem_latent.detach()))

            if len(node_terms) > 0:
                node_loss = sum(node_terms)

        aux_total = torch.tensor(0.0, device=stu_id.device)

        if self.use_node_loss:
            aux_total = aux_total + self.lambda_node * node_loss

        if self.use_pair_gap and self.use_pair_loss:
            aux_total = aux_total + self.lambda_pair * pair_loss

        diag["node_loss"] = node_loss.detach()
        diag["pair_loss"] = pair_loss.detach()

        return output, aux_total, node_loss, pair_loss, diag

    def get_embeddings(self):
        return self.student_emb


class KaNCD_sem(CDM):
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

        # New switches.
        student_sem_inject_mode="emb",
        stu_stat_source="kc_mastery",
        stu_stat_fusion="fixed",
        stu_stat_weight=0.05,
        stu_stat_w_max=0.10,
        student_inter_count=None,
        use_stu_node_loss=None,
        use_item_node_loss=None,
        lambda_node=0.05,
        lambda_pair=0.10
    ):
        super().__init__()

        self.net = KaNCDNet_sem(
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
            student_inter_count=student_inter_count,
            use_stu_node_loss=use_stu_node_loss,
            use_item_node_loss=use_item_node_loss,
            lambda_node=lambda_node,
            lambda_pair=lambda_pair
        )

        self.log_name = log_name
        self.best_model = best_model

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
                "stu_stat_w_mean": [],
                "stat_prior_diff": [],
                "stat_shift": [],
                "stu_gate_effect": [],
            }

            for batch_data in tqdm(
                train_data,
                f"Epoch {epoch_i + 1}/{epoch}",
                disable=silence
            ):
                user_id, item_id, knowledge_emb, y = batch_data

                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred, aux_total, node_loss, pair_loss, diag = self.net(
                    user_id,
                    item_id,
                    knowledge_emb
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

            now = time.time()

            bce_m = float(np.mean(epoch_bce)) if epoch_bce else 0.0
            aux_m = float(np.mean(epoch_aux)) if epoch_aux else 0.0
            total_m = float(np.mean(epoch_total)) if epoch_total else 0.0
            diag_mean = {
                k: float(np.mean(v)) if v else 0.0
                for k, v in diag_acc.items()
            }

            msg = (
                f"[Epoch {epoch_i + 1}/{epoch}] "
                f"loss(total={total_m:.6f}, bce={bce_m:.6f}, aux={aux_m:.6f}, aux/bce={aux_m / (bce_m + 1e-12):.4f}) | "
                f"node={diag_mean['node_loss']:.6f} pair={diag_mean['pair_loss']:.6f} | "
                f"stat_prior(w={diag_mean['stu_stat_w_mean']:.4f}, diff={diag_mean['stat_prior_diff']:.4f}, "
                f"shift={diag_mean['stat_shift']:.4f}) gate_effect={diag_mean['stu_gate_effect']:.4f} | "
                f"gap(pred={diag_mean['gap_pred_mean']:.4f}, tgt={diag_mean['gap_tgt_mean']:.4f}) | "
                f"kc_gap={diag_mean['kc_gap_mean']:.4f} reason_gap={diag_mean['reason_gap_mean']:.4f} "
                f"error_gap={diag_mean['error_gap_mean']:.4f} step_gap={diag_mean['step_gap_mean']:.4f} | "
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
                    % (
                        epoch_i + 1,
                        epoch,
                        auc,
                        accuracy,
                        rmse,
                        monitor,
                        current_metric
                    )
                )

                self._write_log(msg2)

                if self._is_better(current_metric, best_metric, monitor, min_delta):
                    best_metric = current_metric
                    best_epoch = epoch_i + 1
                    bad_count = 0

                    self._write_log(
                        f"Update best model! "
                        f"best_epoch={best_epoch}, best_{monitor}={best_metric:.6f}"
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

                out = self.net(user_id, item_id, knowledge_emb)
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
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.net.state_dict(), filepath)
        print(f"[INFO] KaNCD-SEM model saved to {filepath}")

    def load(self, filepath):
        self.net.load_state_dict(torch.load(filepath, map_location="cpu"))
        print(f"[INFO] KaNCD-SEM model loaded from {filepath}")

    def get_embeddings(self):
        return self.net.get_embeddings()
