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
        use_pair_gap=True,
        use_node_loss=True,
        use_pair_loss=True,
        node_loss_mode="sem_to_emb"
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
        self.use_item_sem = bool(use_item_sem)
        self.use_pair_gap = bool(use_pair_gap)
        self.use_node_loss = bool(use_node_loss)
        self.use_pair_loss = bool(use_pair_loss)

        self.node_loss_mode = node_loss_mode
        if self.node_loss_mode not in ["old", "sem_to_emb"]:
            raise ValueError(f"Unsupported node_loss_mode: {self.node_loss_mode}")

        self.prednet_input_len = self.knowledge_n
        self.prednet_len1 = 256
        self.prednet_len2 = 128

        self.register_buffer(
            "student_semantics",
            torch.tensor(student_semantics, dtype=torch.float32)
        )
        self.register_buffer(
            "item_semantics",
            torch.tensor(item_semantics, dtype=torch.float32)
        )
        self.register_buffer(
            "student_kc_mastery",
            torch.tensor(student_kc_mastery, dtype=torch.float32)
        )
        self.register_buffer(
            "item_kc_requirements",
            torch.tensor(item_kc_requirements, dtype=torch.float32)
        )
        self.register_buffer(
            "student_reasoning",
            torch.tensor(student_reasoning, dtype=torch.float32)
        )
        self.register_buffer(
            "item_reasoning",
            torch.tensor(item_reasoning, dtype=torch.float32)
        )
        self.register_buffer(
            "student_error",
            torch.tensor(student_error, dtype=torch.float32)
        )
        self.register_buffer(
            "item_error",
            torch.tensor(item_error, dtype=torch.float32)
        )
        self.register_buffer(
            "student_traits",
            torch.tensor(student_traits, dtype=torch.float32)
        )
        self.register_buffer(
            "student_steps",
            torch.tensor(student_steps, dtype=torch.float32)
        )
        self.register_buffer(
            "item_steps",
            torch.tensor(item_steps, dtype=torch.float32)
        )

        if warm_item_mask is None:
            warm_item_mask = np.ones((self.exer_n,), dtype=np.float32)
        else:
            warm_item_mask = np.asarray(warm_item_mask, dtype=np.float32)
            if warm_item_mask.shape[0] != self.exer_n:
                raise ValueError(
                    f"warm_item_mask length mismatch: "
                    f"got {warm_item_mask.shape[0]}, expected {self.exer_n}"
                )

        self.register_buffer(
            "warm_item_mask",
            torch.tensor(warm_item_mask, dtype=torch.float32)
        )

        if cold_student_mask is None:
            cold_student_mask = np.ones((self.student_n,), dtype=np.float32)
        else:
            cold_student_mask = np.asarray(cold_student_mask, dtype=np.float32)
            if cold_student_mask.shape[0] != self.student_n:
                raise ValueError(
                    f"cold_student_mask length mismatch: "
                    f"got {cold_student_mask.shape[0]}, expected {self.student_n}"
                )

        self.register_buffer(
            "cold_student_mask",
            torch.tensor(cold_student_mask, dtype=torch.float32)
        )

        if self.item_base_mode not in ["normal", "warm_only"]:
            raise ValueError(f"Unsupported item_base_mode: {self.item_base_mode}")

        if self.student_base_mode not in ["normal", "warm_only"]:
            raise ValueError(f"Unsupported student_base_mode: {self.student_base_mode}")

        if self.cold_student_sem_mode not in ["normal", "mean", "zero"]:
            raise ValueError(
                f"Unsupported cold_student_sem_mode: {self.cold_student_sem_mode}"
            )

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
        self.knowledge_emb = nn.Parameter(
            torch.zeros(self.knowledge_n, self.emb_dim)
        )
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

        self.pair_gap_encoder = PairGapEncoder(
            gap_dim=gap_dim,
            sem_hidden=sem_hidden
        )

        self.alpha_s = nn.Parameter(torch.tensor(0.5))
        self.alpha_e = nn.Parameter(torch.tensor(0.5))
        self.alpha_item_disc = nn.Parameter(torch.tensor(0.3))
        self.alpha_gap_disc = nn.Parameter(torch.tensor(0.7))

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

    def apply_student_base_mode(self, stu_id, stu_base_raw):
        if self.student_base_mode == "normal":
            return stu_base_raw

        if self.student_base_mode == "warm_only":
            is_warm = self.cold_student_mask[stu_id].unsqueeze(-1)
            return is_warm * stu_base_raw

        raise ValueError(f"Unsupported student_base_mode: {self.student_base_mode}")

    def apply_item_base_mode(self, input_exercise, exer_base, disc_base):
        if self.item_base_mode == "normal":
            return exer_base, disc_base

        item_warm = self.warm_item_mask[input_exercise].unsqueeze(-1)

        if self.item_base_mode == "warm_only":
            exer_base = item_warm * exer_base
            disc_base = item_warm * disc_base
            return exer_base, disc_base

        raise ValueError(f"Unsupported item_base_mode: {self.item_base_mode}")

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

        raise ValueError(
            f"Unsupported cold_student_sem_mode: {self.cold_student_sem_mode}"
        )

    def build_pair_gap(self, stu_id, item_id):
        stu_kc = self.get_student_feature(
            self.student_kc_mastery,
            self.student_kc_mastery_warm_mean,
            stu_id
        )
        item_req = self.item_kc_requirements[item_id]

        req_mask = (item_req > 0).float()
        kc_gap = F.relu(item_req - stu_kc)
        kc_gap_score = (kc_gap * req_mask).sum(dim=-1) / (
            req_mask.sum(dim=-1) + 1e-8
        )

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

        gap_feat = torch.cat(
            [
                kc_gap,
                reason_gap,
                error_gap,
                stu_traits,
                step_gap
            ],
            dim=-1
        )

        gap_target_raw = (
            kc_gap_score
            + 0.5 * reason_gap_score
            + 0.3 * error_gap_score
            + 0.4 * step_gap_score
            + 0.2 * trait_score
        )

        gap_std = gap_target_raw.std(unbiased=False).clamp_min(1e-6)
        gap_target = (gap_target_raw - gap_target_raw.mean()) / gap_std

        return gap_feat, gap_target, {
            "kc_gap_mean": kc_gap_score.detach(),
            "reason_gap_mean": reason_gap_score.detach(),
            "error_gap_mean": error_gap_score.detach(),
            "step_gap_mean": step_gap_score.detach(),
        }

    def compute_stat_emb(self, stu_emb, knowledge_emb):
        batch_size = stu_emb.size(0)

        stu_expand = stu_emb.view(batch_size, 1, self.emb_dim).repeat(
            1,
            self.knowledge_n,
            1
        )
        knowledge_expand = knowledge_emb.unsqueeze(0).repeat(
            batch_size,
            1,
            1
        )

        if self.mf_type == "mf":
            stat_emb = torch.sigmoid((stu_expand * knowledge_expand).sum(dim=-1))

        elif self.mf_type == "gmf":
            stat_emb = torch.sigmoid(
                self.stat_full(stu_expand * knowledge_expand)
            ).view(batch_size, -1)

        elif self.mf_type == "ncf1":
            stat_emb = torch.sigmoid(
                self.stat_full(torch.cat((stu_expand, knowledge_expand), dim=-1))
            ).view(batch_size, -1)

        elif self.mf_type == "ncf2":
            stat_emb = torch.sigmoid(
                self.stat_full1(torch.cat((stu_expand, knowledge_expand), dim=-1))
            )
            stat_emb = torch.sigmoid(self.stat_full2(stat_emb)).view(
                batch_size,
                -1
            )

        else:
            raise ValueError(f"Unsupported mf_type: {self.mf_type}")

        return stat_emb

    def compute_k_difficulty(self, exer_emb, knowledge_emb):
        batch_size = exer_emb.size(0)

        exer_expand = exer_emb.view(batch_size, 1, self.emb_dim).repeat(
            1,
            self.knowledge_n,
            1
        )
        knowledge_expand = knowledge_emb.unsqueeze(0).repeat(
            batch_size,
            1,
            1
        )

        if self.mf_type == "mf":
            k_difficulty = torch.sigmoid(
                (exer_expand * knowledge_expand).sum(dim=-1)
            )

        elif self.mf_type == "gmf":
            k_difficulty = torch.sigmoid(
                self.k_diff_full(exer_expand * knowledge_expand)
            ).view(batch_size, -1)

        elif self.mf_type == "ncf1":
            k_difficulty = torch.sigmoid(
                self.k_diff_full(
                    torch.cat((exer_expand, knowledge_expand), dim=-1)
                )
            ).view(batch_size, -1)

        elif self.mf_type == "ncf2":
            k_difficulty = torch.sigmoid(
                self.k_diff_full1(
                    torch.cat((exer_expand, knowledge_expand), dim=-1)
                )
            )
            k_difficulty = torch.sigmoid(self.k_diff_full2(k_difficulty)).view(
                batch_size,
                -1
            )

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
        }

        stu_sem_latent = None
        item_sem_latent = None
        delta_stu_emb = None
        delta_exer_emb = None

        if self.use_stu_sem:
            stu_sem_vec = self.get_student_feature(
                self.student_semantics,
                self.student_semantics_warm_mean,
                stu_id
            )

            stu_sem_latent, delta_stu_emb = self.student_sem_encoder(stu_sem_vec)
            stu_emb = stu_base + self.alpha_s * delta_stu_emb

        if self.use_item_sem:
            item_sem_vec = self.item_semantics[input_exercise]

            item_sem_latent, delta_exer_emb, delta_disc_item = self.item_sem_encoder(
                item_sem_vec
            )

            exer_emb = exer_base + self.alpha_e * delta_exer_emb
            disc_term = disc_term + self.alpha_item_disc * delta_disc_item

        if self.use_pair_gap:
            gap_feat, gap_target, gap_parts = self.build_pair_gap(
                stu_id,
                input_exercise
            )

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

        stat_emb = self.compute_stat_emb(stu_emb, knowledge_emb)
        k_difficulty = self.compute_k_difficulty(exer_emb, knowledge_emb)

        e_discrimination = torch.sigmoid(disc_term)

        input_x = (
            e_discrimination
            * (stat_emb - k_difficulty)
            * input_knowledge_point
        )

        input_x = self.drop_1(torch.tanh(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.tanh(self.prednet_full2(input_x)))

        output = torch.sigmoid(self.prednet_full3(input_x)).view(-1)

        if self.use_node_loss:
            node_terms = []

            if self.node_loss_mode == "old":
                if self.use_stu_sem and stu_sem_latent is not None:
                    stu_node_repr = self.student_node_proj(stu_base)
                    node_terms.append(
                        cosine_mse_loss(
                            stu_node_repr,
                            stu_sem_latent.detach()
                        )
                    )

                if self.use_item_sem and item_sem_latent is not None:
                    item_node_repr = self.item_node_proj(
                        torch.cat([exer_base, disc_base], dim=-1)
                    )
                    node_terms.append(
                        cosine_mse_loss(
                            item_node_repr,
                            item_sem_latent.detach()
                        )
                    )

            elif self.node_loss_mode == "sem_to_emb":
                if self.use_stu_sem and delta_stu_emb is not None:
                    node_terms.append(
                        cosine_mse_loss(
                            delta_stu_emb,
                            stu_base_raw.detach()
                        )
                    )

                if self.use_item_sem and delta_exer_emb is not None:
                    node_terms.append(
                        cosine_mse_loss(
                            delta_exer_emb,
                            exer_base_raw.detach()
                        )
                    )

            else:
                raise ValueError(f"Unsupported node_loss_mode: {self.node_loss_mode}")

            if len(node_terms) > 0:
                node_loss = sum(node_terms)

        aux_total = torch.tensor(0.0, device=stu_id.device)

        if self.use_node_loss:
            aux_total = aux_total + 0.05 * node_loss

        if self.use_pair_gap and self.use_pair_loss:
            aux_total = aux_total + 0.10 * pair_loss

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
        sem_hidden=128,
        use_stu_sem=True,
        use_item_sem=True,
        use_pair_gap=True,
        use_node_loss=True,
        use_pair_loss=True,
        node_loss_mode="sem_to_emb"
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
            sem_hidden=sem_hidden,
            use_stu_sem=use_stu_sem,
            use_item_sem=use_item_sem,
            use_pair_gap=use_pair_gap,
            use_node_loss=use_node_loss,
            use_pair_loss=use_pair_loss,
            node_loss_mode=node_loss_mode
        )

        self.log_name = log_name
        self.best_model = best_model
        self.student_base_mode = student_base_mode

    def train(
        self,
        train_data,
        test_data=None,
        epoch=10,
        device="cpu",
        lr=0.002,
        silence=False,
        early_stop=True,
        early_stop_metric="auc",
        early_stop_patience=5,
        early_stop_min_delta=1e-4
    ):
        """
        Cold-start version of KaNCD-SEM training.

        early_stop=True by default.
        Validation metric is selected by early_stop_metric:
            - auc: maximize AUC
            - accuracy: maximize accuracy
            - rmse: minimize RMSE
        """

        last_time = time.time()

        if early_stop_metric not in ["auc", "accuracy", "rmse"]:
            raise ValueError(f"Unsupported early_stop_metric: {early_stop_metric}")

        self.net = self.net.to(device)

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.net.parameters(), lr=lr)

        best_score = -float("inf")
        best_epoch = -1
        wait = 0

        for epoch_i in range(epoch):
            self.net.train()

            epoch_bce = []
            epoch_aux = []
            epoch_total = []

            diag_acc = {
                "node_loss": [],
                "pair_loss": [],
                "gap_pred_mean": [],
                "gap_tgt_mean": [],
                "kc_gap_mean": [],
                "reason_gap_mean": [],
                "error_gap_mean": [],
                "step_gap_mean": [],
            }

            for batch_data in tqdm(
                train_data,
                "Epoch %s" % epoch_i,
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

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                epoch_bce.append(float(bce_loss.detach().cpu().item()))
                epoch_aux.append(float(aux_total.detach().cpu().item()))
                epoch_total.append(float(loss.detach().cpu().item()))

                for k in diag_acc.keys():
                    diag_acc[k].append(float(diag[k].cpu().item()))

            now = time.time()

            bce_m = float(np.mean(epoch_bce)) if epoch_bce else 0.0
            aux_m = float(np.mean(epoch_aux)) if epoch_aux else 0.0
            total_m = float(np.mean(epoch_total)) if epoch_total else 0.0

            diag_mean = {
                k: float(np.mean(v)) if v else 0.0
                for k, v in diag_acc.items()
            }

            msg = (
                f"[Epoch {epoch_i}] "
                f"loss(total={total_m:.6f}, bce={bce_m:.6f}, aux={aux_m:.6f}, "
                f"aux/bce={aux_m / (bce_m + 1e-12):.4f}) | "
                f"node={diag_mean['node_loss']:.6f} "
                f"pair={diag_mean['pair_loss']:.6f} | "
                f"gap(pred={diag_mean['gap_pred_mean']:.4f}, "
                f"tgt={diag_mean['gap_tgt_mean']:.4f}) | "
                f"kc_gap={diag_mean['kc_gap_mean']:.4f} "
                f"reason_gap={diag_mean['reason_gap_mean']:.4f} "
                f"error_gap={diag_mean['error_gap_mean']:.4f} "
                f"step_gap={diag_mean['step_gap_mean']:.4f} | "
                f"alpha_s={self.net.alpha_s.item():.4f} "
                f"alpha_e={self.net.alpha_e.item():.4f} "
                f"alpha_item_disc={self.net.alpha_item_disc.item():.4f} "
                f"alpha_gap_disc={self.net.alpha_gap_disc.item():.4f} | "
                f"time={now - last_time:.2f}s"
            )

            print(msg)

            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(test_data, device=device)

                msg2 = "[Epoch %d] auc: %.6f, accuracy: %.6f, rmse: %.6f" % (
                    epoch_i,
                    auc,
                    accuracy,
                    rmse
                )

                print(msg2)

                with open(self.log_name, "a", encoding="utf-8") as f:
                    f.write(msg2 + "\n")

                if early_stop_metric == "auc":
                    current_score = auc
                elif early_stop_metric == "accuracy":
                    current_score = accuracy
                else:
                    current_score = -rmse

                improved = current_score > best_score + early_stop_min_delta

                if improved:
                    best_score = current_score
                    best_epoch = epoch_i
                    wait = 0

                    print("Update best model!")

                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write("Update best model!\n")
                        f.write(
                            f"best_epoch={best_epoch}, "
                            f"best_{early_stop_metric}={best_score:.6f}\n"
                        )

                    self.save(self.best_model)

                else:
                    wait += 1

                    stop_msg = (
                        f"No improvement. wait={wait}/{early_stop_patience}, "
                        f"best_epoch={best_epoch}, "
                        f"best_{early_stop_metric}={best_score:.6f}"
                    )

                    print(stop_msg)

                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write(stop_msg + "\n")

                    if (
                        early_stop
                        and early_stop_patience is not None
                        and early_stop_patience > 0
                        and wait >= early_stop_patience
                    ):
                        final_msg = (
                            f"Early stopping triggered at epoch {epoch_i}. "
                            f"best_epoch={best_epoch}, "
                            f"best_{early_stop_metric}={best_score:.6f}"
                        )

                        print(final_msg)

                        with open(self.log_name, "a", encoding="utf-8") as f:
                            f.write(final_msg + "\n")

                        break

                self.net.train()

        if test_data is None:
            self.save(self.best_model)

    def eval(self, test_data, device="cpu", save=False):
        self.net = self.net.to(device)
        self.net.eval()

        y_true = []
        y_pred = []

        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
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
            f.write(
                "Test auc: %.6f, accuracy: %.6f, rmse: %.6f\n"
                % (auc, acc, rmse)
            )

        return auc, acc, rmse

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
        """
        Few-shot cold-start adaptation for KaNCD-SEM.

        Only student_emb.weight is updated.
        All other parameters are frozen.

        init_cold_emb:
            - zero: support students' embeddings are initialized to zero
            - warm_mean: support students' embeddings are initialized to warm mean
            - current: keep current embedding values

        use_aux_loss:
            - False: only BCE is used during adaptation
            - True: BCE + aux_total is used
        """

        if support_data is None:
            print("[WARN] support_data is None, skip cold adaptation.")

            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write("[WARN] support_data is None, skip cold adaptation.\n")

            return

        self.net = self.net.to(device)

        # eval() disables dropout but keeps gradients available.
        self.net.eval()

        old_student_base_mode = self.net.student_base_mode
        self.net.student_base_mode = "normal"
        self.student_base_mode = "normal"

        support_user_ids = []

        for batch_data in support_data:
            user_id, item_id, knowledge_emb, y = batch_data
            support_user_ids.append(user_id.detach().cpu())

        if len(support_user_ids) == 0:
            print("[WARN] empty support_data, skip cold adaptation.")

            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write("[WARN] empty support_data, skip cold adaptation.\n")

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

                if warm_emb.size(0) == 0:
                    self.net.student_emb.weight[support_user_ids] = 0.0
                else:
                    warm_mean = warm_emb.mean(dim=0, keepdim=True)
                    self.net.student_emb.weight[support_user_ids] = warm_mean

            elif init_cold_emb == "current":
                pass

            else:
                raise ValueError(f"Unsupported init_cold_emb: {init_cold_emb}")

        grad_mask = torch.zeros_like(self.net.student_emb.weight, device=device)
        grad_mask[support_user_ids] = 1.0

        def mask_grad(grad):
            return grad * grad_mask

        hook = self.net.student_emb.weight.register_hook(mask_grad)

        optimizer = optim.Adam([self.net.student_emb.weight], lr=lr)
        loss_function = nn.BCELoss()

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("KaNCD-SEM few-shot cold adaptation started.\n")
            f.write(f"old_student_base_mode: {old_student_base_mode}\n")
            f.write("new_student_base_mode: normal\n")
            f.write(f"adapt_lr: {lr}\n")
            f.write(f"adapt_steps: {steps}\n")
            f.write(f"init_cold_emb: {init_cold_emb}\n")
            f.write(f"use_aux_loss: {use_aux_loss}\n")
            f.write(f"adapt_student_count: {support_user_ids.numel()}\n")
            f.write("=" * 80 + "\n")

        for step in range(steps):
            losses = []
            bce_losses = []
            aux_losses = []

            for batch_data in tqdm(
                support_data,
                f"Cold Adapt Step {step}",
                disable=silence
            ):
                user_id, item_id, knowledge_emb, y = batch_data

                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                out = self.net(user_id, item_id, knowledge_emb)

                if isinstance(out, (tuple, list)):
                    pred = out[0]
                    aux_total = out[1]
                else:
                    pred = out
                    aux_total = torch.tensor(0.0, device=device)

                bce_loss = loss_function(pred, y)

                if use_aux_loss:
                    loss = bce_loss + aux_total
                else:
                    loss = bce_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                losses.append(float(loss.detach().cpu().item()))
                bce_losses.append(float(bce_loss.detach().cpu().item()))
                aux_losses.append(float(aux_total.detach().cpu().item()))

            mean_loss = float(np.mean(losses)) if losses else 0.0
            mean_bce = float(np.mean(bce_losses)) if bce_losses else 0.0
            mean_aux = float(np.mean(aux_losses)) if aux_losses else 0.0

            msg = (
                f"[Cold Adapt Step {step}] "
                f"loss={mean_loss:.6f}, "
                f"bce={mean_bce:.6f}, "
                f"aux={mean_aux:.6f}"
            )

            print(msg)

            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

        hook.remove()

        for p in self.net.parameters():
            p.requires_grad = True

        # Keep normal mode so cold query uses adapted cold embeddings.
        self.net.student_base_mode = "normal"
        self.student_base_mode = "normal"

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("KaNCD-SEM few-shot cold adaptation finished.\n")
            f.write("student_base_mode kept as normal for cold query evaluation.\n")

    def save(self, filepath):
        dirname = os.path.dirname(filepath)

        if dirname:
            os.makedirs(dirname, exist_ok=True)

        torch.save(self.net.state_dict(), filepath)
        print(f"[INFO] KaNCD-SEM cold model saved to {filepath}")

    def load(self, filepath, load_feature_buffers=False):
        """
        Cold-start default:
            load_feature_buffers=False

        This prevents checkpoint buffers from overwriting current shot-specific
        support-derived semantic features.
        """

        state = torch.load(filepath, map_location="cpu")

        if load_feature_buffers:
            self.net.load_state_dict(state)
            print(f"[INFO] KaNCD-SEM cold model loaded from {filepath}")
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
        ]

        remove_keys = []

        for key in list(state.keys()):
            for prefix in buffer_prefixes:
                if key.startswith(prefix):
                    remove_keys.append(key)
                    break

        for key in remove_keys:
            state.pop(key)

        incompatible = self.net.load_state_dict(state, strict=False)

        print(f"[INFO] KaNCD-SEM cold model loaded from {filepath}")
        print(f"[INFO] skipped feature buffers: {len(remove_keys)}")
        print(f"[INFO] missing keys: {incompatible.missing_keys}")
        print(f"[INFO] unexpected keys: {incompatible.unexpected_keys}")

    def get_embeddings(self):
        return self.net.get_embeddings()
