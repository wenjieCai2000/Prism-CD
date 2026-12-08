# -*- coding: utf-8 -*-
"""
Student-only KCD-Beh Alignment module.

This module adds a KCD-style contrastive alignment path for STUDENT nodes only:

    fixed external student semantics  <-->  CDM student behavior representation

It does not change item semantic injection or pair-gap logic. It returns an
auxiliary loss that can be added to the model's existing aux_total.

Supported features:
  1. unique-student contrast, avoiding repeated students in a mini-batch;
  2. semantic-teacher / behavior-student mode;
  3. global bidirectional InfoNCE;
  4. local hard negatives:
       - KC-similar but cognitive-different students
       - cognitive-similar but KC-different students;
  5. optional count-aware weighting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps)


class MLPProjection(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        use_bn: bool = False,
    ) -> None:
        super().__init__()
        layers = [
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        ]
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FixedSemanticTeacher(nn.Module):
    """
    Fixed semantic teacher.

    In teacher mode, the semantic side should provide a stable anchor and should
    not drift to fit noisy student behavior embeddings. If sem_dim != align_dim,
    a frozen Gaussian random projection maps the structured semantic vector to
    the alignment dimension.
    """

    def __init__(
        self,
        sem_dim: int,
        align_dim: int,
        seed: int = 2026,
        use_identity_when_possible: bool = True,
    ) -> None:
        super().__init__()
        self.sem_dim = int(sem_dim)
        self.align_dim = int(align_dim)
        self.use_identity = bool(use_identity_when_possible and sem_dim == align_dim)

        if self.use_identity:
            self.proj = None
        else:
            proj = nn.Linear(sem_dim, align_dim, bias=False)
            gen = torch.Generator()
            gen.manual_seed(int(seed))
            with torch.no_grad():
                weight = torch.randn(align_dim, sem_dim, generator=gen) / (float(sem_dim) ** 0.5)
                proj.weight.copy_(weight)
            for p in proj.parameters():
                p.requires_grad_(False)
            self.proj = proj

    def forward(self, student_sem_vec: torch.Tensor) -> torch.Tensor:
        if self.proj is None:
            z = student_sem_vec
        else:
            z = self.proj(student_sem_vec)
        return _safe_l2_normalize(z, dim=-1)


@dataclass
class StudentKCDAlignConfig:
    sem_dim: int
    beh_dim: int
    align_dim: int = 64
    hidden_dim: int = 128
    dropout: float = 0.2
    temperature: float = 0.1

    fixed_semantic_teacher: bool = True
    semantic_teacher_seed: int = 2026

    use_local: bool = False
    local_k: int = 20
    local_weight: float = 0.5
    knowledge_n: int = 0
    local_diff_weight: float = 0.5

    use_count_weight: bool = False
    count_weight_min: float = 0.5
    count_weight_max: float = 2.0


class StudentKCDAlign(nn.Module):
    """
    Student-only KCD-style semantic-behavior contrastive alignment.

    Expected student behavior representation:
      - NCD: stat_logit or the vector before stat_emb = sigmoid(stat_logit)
      - KaNCD: stu_emb
    """

    def __init__(self, cfg: StudentKCDAlignConfig) -> None:
        super().__init__()
        self.cfg = cfg

        if cfg.fixed_semantic_teacher:
            self.sem_teacher = FixedSemanticTeacher(
                sem_dim=cfg.sem_dim,
                align_dim=cfg.align_dim,
                seed=cfg.semantic_teacher_seed,
            )
            self.sem_proj = None
        else:
            self.sem_teacher = None
            self.sem_proj = MLPProjection(
                in_dim=cfg.sem_dim,
                out_dim=cfg.align_dim,
                hidden_dim=cfg.hidden_dim,
                dropout=cfg.dropout,
            )

        self.beh_proj = MLPProjection(
            in_dim=cfg.beh_dim,
            out_dim=cfg.align_dim,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        )

        self.register_buffer("local_neighbors", torch.empty(0, dtype=torch.long), persistent=False)

    @property
    def temperature(self) -> float:
        return float(self.cfg.temperature)

    def encode_semantic(self, student_sem_vec: torch.Tensor) -> torch.Tensor:
        if self.sem_teacher is not None:
            return self.sem_teacher(student_sem_vec)
        z = self.sem_proj(student_sem_vec)
        return _safe_l2_normalize(z, dim=-1)

    def encode_behavior(self, student_beh_vec: torch.Tensor) -> torch.Tensor:
        z = self.beh_proj(student_beh_vec)
        return _safe_l2_normalize(z, dim=-1)

    @torch.no_grad()
    def build_local_neighbors(self, student_semantics_all: torch.Tensor) -> torch.Tensor:
        """
        Build hard-negative neighbors for every student.

        If knowledge_n > 0 and the semantic layout is:
            [kc_mastery(K), primary_hot(K), weak_hot(K), cognitive_features...]
        then neighbors are half KC-similar/cognitive-different and half
        cognitive-similar/KC-different. Otherwise, full semantic nearest
        neighbors are used.
        """
        device = student_semantics_all.device
        x = student_semantics_all.detach().float()
        n = x.size(0)
        if n <= 1:
            self.local_neighbors = torch.empty(n, 0, dtype=torch.long, device=device)
            return self.local_neighbors

        k = min(max(1, int(self.cfg.local_k)), n - 1)
        knowledge_n = int(self.cfg.knowledge_n)
        use_structured = knowledge_n > 0 and x.size(1) > 3 * knowledge_n

        if not use_structured:
            z = _safe_l2_normalize(x, dim=-1)
            sim = torch.matmul(z, z.t())
            sim.fill_diagonal_(-1e9)
            neighbors = torch.topk(sim, k=k, dim=1).indices
            self.local_neighbors = neighbors.to(device)
            return self.local_neighbors

        kc_part = x[:, : 3 * knowledge_n]
        cog_part = x[:, 3 * knowledge_n :]

        kc_z = _safe_l2_normalize(kc_part, dim=-1)
        cog_z = _safe_l2_normalize(cog_part, dim=-1)

        kc_sim = torch.matmul(kc_z, kc_z.t())
        cog_sim = torch.matmul(cog_z, cog_z.t())

        score_kc_sim_cog_diff = kc_sim - float(self.cfg.local_diff_weight) * cog_sim
        score_cog_sim_kc_diff = cog_sim - float(self.cfg.local_diff_weight) * kc_sim

        score_kc_sim_cog_diff.fill_diagonal_(-1e9)
        score_cog_sim_kc_diff.fill_diagonal_(-1e9)

        k1 = max(1, k // 2)
        k2 = k - k1
        if k2 <= 0:
            neighbors = torch.topk(score_kc_sim_cog_diff, k=k1, dim=1).indices
        else:
            n1 = torch.topk(score_kc_sim_cog_diff, k=k1, dim=1).indices
            n2 = torch.topk(score_cog_sim_kc_diff, k=k2, dim=1).indices
            neighbors = torch.cat([n1, n2], dim=1)

        self.local_neighbors = neighbors.to(device)
        return self.local_neighbors

    def _global_info_nce(
        self,
        sem_z: torch.Tensor,
        beh_z: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m = sem_z.size(0)
        if m <= 1:
            return sem_z.new_tensor(0.0)

        logits = torch.matmul(sem_z, beh_z.t()) / self.temperature
        labels = torch.arange(m, device=sem_z.device)

        if sample_weight is None:
            loss_s2b = F.cross_entropy(logits, labels)
            loss_b2s = F.cross_entropy(logits.t(), labels)
        else:
            sample_weight = sample_weight.to(sem_z.device).float()
            sample_weight = sample_weight / sample_weight.mean().clamp_min(1e-12)
            loss_s2b_vec = F.cross_entropy(logits, labels, reduction="none")
            loss_b2s_vec = F.cross_entropy(logits.t(), labels, reduction="none")
            loss_s2b = (loss_s2b_vec * sample_weight).mean()
            loss_b2s = (loss_b2s_vec * sample_weight).mean()

        return 0.5 * (loss_s2b + loss_b2s)

    def _local_info_nce(
        self,
        unique_student_ids: torch.Tensor,
        student_semantics_all: torch.Tensor,
        get_student_behavior_fn: Callable[[torch.Tensor], torch.Tensor],
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.local_neighbors.numel() == 0:
            self.build_local_neighbors(student_semantics_all)

        if self.local_neighbors.size(1) == 0:
            return student_semantics_all.new_tensor(0.0)

        device = unique_student_ids.device
        anchors = unique_student_ids.long()
        neigh = self.local_neighbors[anchors].to(device)
        cand_ids = torch.cat([anchors.view(-1, 1), neigh], dim=1)
        u, c = cand_ids.shape

        anchor_sem = self.encode_semantic(student_semantics_all[anchors])
        anchor_beh = self.encode_behavior(get_student_behavior_fn(anchors))

        flat_cand = cand_ids.reshape(-1)
        cand_sem = self.encode_semantic(student_semantics_all[flat_cand]).view(u, c, -1)
        cand_beh = self.encode_behavior(get_student_behavior_fn(flat_cand)).view(u, c, -1)

        logits_s2b = torch.bmm(cand_beh, anchor_sem.unsqueeze(-1)).squeeze(-1) / self.temperature
        logits_b2s = torch.bmm(cand_sem, anchor_beh.unsqueeze(-1)).squeeze(-1) / self.temperature
        labels = torch.zeros(u, dtype=torch.long, device=device)

        if sample_weight is None:
            loss_s2b = F.cross_entropy(logits_s2b, labels)
            loss_b2s = F.cross_entropy(logits_b2s, labels)
        else:
            sample_weight = sample_weight.to(device).float()
            sample_weight = sample_weight / sample_weight.mean().clamp_min(1e-12)
            loss_s2b_vec = F.cross_entropy(logits_s2b, labels, reduction="none")
            loss_b2s_vec = F.cross_entropy(logits_b2s, labels, reduction="none")
            loss_s2b = (loss_s2b_vec * sample_weight).mean()
            loss_b2s = (loss_b2s_vec * sample_weight).mean()

        return 0.5 * (loss_s2b + loss_b2s)

    def _count_weights(
        self,
        unique_student_ids: torch.Tensor,
        student_counts: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if not self.cfg.use_count_weight or student_counts is None:
            return None

        counts = student_counts[unique_student_ids].float().to(unique_student_ids.device)
        mean_count = counts.mean().clamp_min(1.0)
        w = torch.sqrt(mean_count / (counts + 1.0))
        w = torch.clamp(w, self.cfg.count_weight_min, self.cfg.count_weight_max)
        return w.detach()

    def compute_loss_from_batch(
        self,
        batch_student_ids: torch.Tensor,
        student_semantics_all: torch.Tensor,
        get_student_behavior_fn: Callable[[torch.Tensor], torch.Tensor],
        student_counts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if batch_student_ids.numel() == 0:
            zero = student_semantics_all.new_tensor(0.0)
            return zero, {
                "student_kcd_global": zero.detach(),
                "student_kcd_local": zero.detach(),
                "student_kcd_total": zero.detach(),
                "student_kcd_unique_n": zero.detach(),
            }

        unique_student_ids = torch.unique(batch_student_ids.detach().long())
        if unique_student_ids.numel() <= 1:
            zero = student_semantics_all.new_tensor(0.0)
            return zero, {
                "student_kcd_global": zero.detach(),
                "student_kcd_local": zero.detach(),
                "student_kcd_total": zero.detach(),
                "student_kcd_unique_n": torch.tensor(float(unique_student_ids.numel()), device=zero.device),
            }

        sem_vec = student_semantics_all[unique_student_ids]
        beh_vec = get_student_behavior_fn(unique_student_ids)

        sem_z = self.encode_semantic(sem_vec)
        beh_z = self.encode_behavior(beh_vec)

        weights = self._count_weights(unique_student_ids, student_counts)
        global_loss = self._global_info_nce(sem_z, beh_z, sample_weight=weights)

        if self.cfg.use_local:
            local_loss = self._local_info_nce(
                unique_student_ids=unique_student_ids,
                student_semantics_all=student_semantics_all,
                get_student_behavior_fn=get_student_behavior_fn,
                sample_weight=weights,
            )
        else:
            local_loss = global_loss.new_tensor(0.0)

        loss = global_loss + float(self.cfg.local_weight) * local_loss

        info = {
            "student_kcd_global": global_loss.detach(),
            "student_kcd_local": local_loss.detach(),
            "student_kcd_total": loss.detach(),
            "student_kcd_unique_n": torch.tensor(float(unique_student_ids.numel()), device=loss.device),
        }
        return loss, info
