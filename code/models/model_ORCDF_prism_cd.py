import os
import time
from collections import OrderedDict
from typing import Dict, Tuple

import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error

import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from EduCDM_local import CDM
from student_kcd_align import StudentKCDAlign, StudentKCDAlignConfig
from item_kcd_align import ItemKCDAlign, ItemKCDAlignConfig


# =========================================================
# Basic helpers
# =========================================================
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


class NoneNegClipper(object):
    def __call__(self, module):
        if hasattr(module, "weight"):
            w = module.weight.data
            a = torch.relu(torch.neg(w))
            w.add_(a)


# =========================================================
# Semantic encoders
# =========================================================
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


# =========================================================
# ORCDF utilities
# =========================================================
def sparse_dropout(adj: torch.Tensor, keep_prob: float) -> torch.Tensor:
    if keep_prob >= 1.0:
        return adj.coalesce()
    adj = adj.coalesce()
    idx = adj.indices()
    val = adj.values()
    if val.numel() == 0:
        return adj
    mask = (torch.rand(val.size(0), device=val.device) < keep_prob)
    if mask.sum() == 0:
        return adj
    idx = idx[:, mask]
    val = val[mask] / keep_prob
    return torch.sparse_coo_tensor(idx, val, adj.shape, device=adj.device, dtype=adj.dtype).coalesce()


def cosine_infonce(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.8) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = torch.matmul(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    loss_12 = F.cross_entropy(logits, labels)
    loss_21 = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_12 + loss_21)


def build_orcdf_graph_from_numpy(response, q_matrix, student_n, exer_n, knowledge_n, device, dtype):
    def get_csr(r, c, shape):
        if len(r) == 0:
            return sp.csr_matrix(shape, dtype=np.float32)
        values = np.ones_like(r, dtype=np.float32)
        return sp.csr_matrix((values, (r, c)), shape=shape, dtype=np.float32)

    def sp_to_tensor(sp_mat):
        coo = sp_mat.tocoo().astype(np.float32)
        idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        val = torch.from_numpy(coo.data).to(dtype=dtype)
        return torch.sparse_coo_tensor(idx, val, coo.shape, dtype=dtype, device=device).coalesce()

    def final_graph(se, ek):
        se_num = student_n + exer_n
        sek_num = se_num + knowledge_n

        r_se, c_se = se.nonzero()
        data_se = se.data.astype(np.float32)

        r_ek, c_ek = np.nonzero(ek)
        data_ek = ek[r_ek, c_ek].astype(np.float32)

        rows = []
        cols = []
        data = []

        if len(r_se) > 0:
            rows.append(r_se)
            cols.append(c_se + student_n)
            data.append(data_se)

            rows.append(c_se + student_n)
            cols.append(r_se)
            data.append(data_se)

        if len(r_ek) > 0:
            rows.append(r_ek + student_n)
            cols.append(c_ek + se_num)
            data.append(data_ek)

            rows.append(c_ek + se_num)
            cols.append(r_ek + student_n)
            data.append(data_ek)

        rows.append(np.arange(sek_num, dtype=np.int64))
        cols.append(np.arange(sek_num, dtype=np.int64))
        data.append(np.ones(sek_num, dtype=np.float32))

        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        data = np.concatenate(data)

        graph = sp.csr_matrix((data, (rows, cols)), shape=(sek_num, sek_num), dtype=np.float32)
        rowsum = np.array(graph.sum(1)).flatten()
        d_inv = np.power(rowsum, -0.5, where=rowsum > 0)
        d_inv[~np.isfinite(d_inv)] = 0.0
        d_mat_inv = sp.diags(d_inv)
        graph = d_mat_inv @ graph @ d_mat_inv
        return sp_to_tensor(graph)

    right = response[response[:, 2] == 1]
    wrong = response[response[:, 2] == 0]
    se_right = get_csr(right[:, 0], right[:, 1], (student_n, exer_n)) if len(right) else sp.csr_matrix((student_n, exer_n), dtype=np.float32)
    se_wrong = get_csr(wrong[:, 0], wrong[:, 1], (student_n, exer_n)) if len(wrong) else sp.csr_matrix((student_n, exer_n), dtype=np.float32)
    se_all = get_csr(response[:, 0], response[:, 1], (student_n, exer_n)) if len(response) else sp.csr_matrix((student_n, exer_n), dtype=np.float32)

    return {
        "response": np.asarray(response, dtype=np.int64),
        "Q_Matrix": np.asarray(q_matrix, dtype=np.float32),
        "right": final_graph(se_right, q_matrix),
        "wrong": final_graph(se_wrong, q_matrix),
        "all": final_graph(se_all, q_matrix),
    }


def build_orcdf_graph_from_dataloader(train_loader, student_n: int, exer_n: int, knowledge_n: int):
    rows = []
    q_matrix = np.zeros((exer_n, knowledge_n), dtype=np.float32)

    for batch in train_loader:
        user_id, item_id, knowledge_emb, y = batch
        u = user_id.detach().cpu().numpy().astype(np.int64)
        i = item_id.detach().cpu().numpy().astype(np.int64)
        s = (y.detach().cpu().numpy() > 0.5).astype(np.int64)
        k = knowledge_emb.detach().cpu().numpy().astype(np.float32)

        rows.append(np.stack([u, i, s], axis=1))
        q_matrix[i] = np.maximum(q_matrix[i], k)

    response = np.concatenate(rows, axis=0) if rows else np.zeros((0, 3), dtype=np.int64)
    return build_orcdf_graph_from_numpy(
        response=response,
        q_matrix=q_matrix,
        student_n=student_n,
        exer_n=exer_n,
        knowledge_n=knowledge_n,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


# =========================================================
# ORCDF extractor
# =========================================================
class ORCDF_Extractor_Lite(nn.Module):
    def __init__(
        self,
        student_num: int,
        exercise_num: int,
        knowledge_num: int,
        latent_dim: int,
        warm_item_mask=None,
        item_base_mode: str = "normal",   # normal | warm_only
        device: str = "cpu",
        gcn_layers: int = 3,
        keep_prob: float = 0.9,
        mode: str = "all",
        ssl_temp: float = 0.8,
        ssl_weight: float = 1e-2,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.student_num = student_num
        self.exercise_num = exercise_num
        self.knowledge_num = knowledge_num
        self.latent_dim = latent_dim
        self.device = torch.device(device)
        self.gcn_layers = gcn_layers
        self.keep_prob = keep_prob
        self.mode = mode
        self.ssl_temp = ssl_temp
        self.ssl_weight = ssl_weight
        self.dtype = dtype
        self.item_base_mode = item_base_mode

        if warm_item_mask is None:
            warm_item_mask = np.ones((exercise_num,), dtype=np.float32)
        else:
            warm_item_mask = np.asarray(warm_item_mask, dtype=np.float32)
            if warm_item_mask.shape[0] != exercise_num:
                raise ValueError(
                    f"warm_item_mask length mismatch: got {warm_item_mask.shape[0]}, expected {exercise_num}"
                )
        self.register_buffer("warm_item_mask", torch.tensor(warm_item_mask, dtype=torch.float32))

        if self.item_base_mode not in ["normal", "warm_only"]:
            raise ValueError(f"Unsupported item_base_mode: {self.item_base_mode}")

        self.student_emb = nn.Embedding(student_num, latent_dim, dtype=dtype)
        self.exercise_emb = nn.Embedding(exercise_num, latent_dim, dtype=dtype)
        self.knowledge_emb = nn.Parameter(torch.empty(knowledge_num, latent_dim, dtype=dtype))
        self.disc_emb = nn.Embedding(exercise_num, 1, dtype=dtype)

        if mode != "dis":
            self.concat_layer = nn.Linear(2 * latent_dim, latent_dim, dtype=dtype)
        else:
            self.concat_layer = None

        self.transfer_student_layer = nn.Linear(latent_dim, latent_dim, dtype=dtype)
        self.transfer_exercise_layer = nn.Linear(latent_dim, latent_dim, dtype=dtype)
        self.transfer_knowledge_layer = nn.Linear(latent_dim, latent_dim, dtype=dtype)

        self.graph_dict: Dict[str, torch.Tensor] = {}
        self.flip_graph_dict: Dict[str, torch.Tensor] = {}

        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)
        nn.init.xavier_normal_(self.knowledge_emb)

    def _current_device(self):
        return self.student_emb.weight.device

    def _move_graph_dict_to_current_device(self, graph_dict: Dict[str, torch.Tensor]):
        current_device = self._current_device()
        moved = {}
        for k, v in graph_dict.items():
            if torch.is_tensor(v):
                moved[k] = v.coalesce().to(current_device)
            else:
                moved[k] = v
        return moved

    def get_graph_dict(self, graph_dict: Dict[str, torch.Tensor]):
        self.graph_dict = self._move_graph_dict_to_current_device(graph_dict)

    def get_flip_graph(self, flip_ratio: float = 0.1):
        if not self.graph_dict:
            self.flip_graph_dict = {}
            return

        response = np.array(self.graph_dict["response"], copy=True)
        q_matrix = np.array(self.graph_dict["Q_Matrix"], copy=True)
        if len(response) == 0 or flip_ratio <= 0:
            self.flip_graph_dict = {k: v for k, v in self.graph_dict.items()}
            return

        mask = np.random.rand(response.shape[0]) < flip_ratio
        response[mask, 2] = 1 - response[mask, 2]

        current_device = self._current_device()
        tmp = build_orcdf_graph_from_numpy(
            response=response,
            q_matrix=q_matrix,
            student_n=self.student_num,
            exer_n=self.exercise_num,
            knowledge_n=self.knowledge_num,
            device=current_device,
            dtype=self.dtype,
        )
        self.flip_graph_dict = self._move_graph_dict_to_current_device(tmp)

    def _stack_embeddings(self) -> torch.Tensor:
        return torch.cat(
            [self.student_emb.weight, self.exercise_emb.weight, self.knowledge_emb],
            dim=0,
        )

    def _propagate_once(self, graph: torch.Tensor, all_emb: torch.Tensor) -> torch.Tensor:
        if graph.device != all_emb.device:
            graph = graph.to(all_emb.device)
        return torch.sparse.mm(graph, all_emb)

    def _graph_forward(self, graph: torch.Tensor, use_dropout: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if use_dropout:
            graph = sparse_dropout(graph, self.keep_prob)

        all_emb = self._stack_embeddings()
        embs = [all_emb]
        x = all_emb
        for _ in range(self.gcn_layers):
            x = self._propagate_once(graph, x)
            embs.append(x)
        x = torch.stack(embs, dim=0).mean(dim=0)

        s = x[:self.student_num]
        e = x[self.student_num:self.student_num + self.exercise_num]
        k = x[self.student_num + self.exercise_num:]
        return s, e, k

    def _fused_graph_forward(self, graph_dict: Dict[str, torch.Tensor], use_dropout: bool = False):
        if self.mode == "dis":
            return self._graph_forward(graph_dict["all"], use_dropout=use_dropout)

        s_r, e_r, k_r = self._graph_forward(graph_dict["right"], use_dropout=use_dropout)
        s_w, e_w, k_w = self._graph_forward(graph_dict["wrong"], use_dropout=use_dropout)

        s = self.concat_layer(torch.cat([s_r, s_w], dim=-1))
        e = self.concat_layer(torch.cat([e_r, e_w], dim=-1))
        k = self.concat_layer(torch.cat([k_r, k_w], dim=-1))
        return s, e, k

    def apply_item_base_mode(self, exercise_ids, diff_ts, disc_ts):
        if self.item_base_mode == "normal":
            return diff_ts, disc_ts

        item_warm = self.warm_item_mask[exercise_ids].unsqueeze(-1)

        if self.item_base_mode == "warm_only":
            diff_ts = item_warm * diff_ts
            disc_ts = item_warm * disc_ts
            return diff_ts, disc_ts

        raise ValueError(f"Unsupported item_base_mode: {self.item_base_mode}")

    def extract(self, student_ids: torch.Tensor, exercise_ids: torch.Tensor):
        self.graph_dict = self._move_graph_dict_to_current_device(self.graph_dict)
        if self.flip_graph_dict:
            self.flip_graph_dict = self._move_graph_dict_to_current_device(self.flip_graph_dict)

        s_all, e_all, k_all = self._fused_graph_forward(self.graph_dict, use_dropout=False)

        if self.flip_graph_dict:
            s_flip, e_flip, k_flip = self._fused_graph_forward(self.flip_graph_dict, use_dropout=False)
        else:
            s_flip, e_flip, k_flip = self._fused_graph_forward(self.graph_dict, use_dropout=True)

        ssl_loss = cosine_infonce(s_all, s_flip, self.ssl_temp)
        ssl_loss = ssl_loss + cosine_infonce(e_all, e_flip, self.ssl_temp)
        ssl_loss = ssl_loss + cosine_infonce(k_all, k_flip, self.ssl_temp)
        ssl_loss = self.ssl_weight * ssl_loss / 3.0

        student_ts_all = self.transfer_student_layer(s_all)
        diff_ts_all = self.transfer_exercise_layer(e_all)
        knowledge_ts = self.transfer_knowledge_layer(k_all)
        disc_ts_all = self.disc_emb.weight

        student_ts = student_ts_all[student_ids]
        diff_ts = diff_ts_all[exercise_ids]
        disc_ts = disc_ts_all[exercise_ids]

        diff_ts, disc_ts = self.apply_item_base_mode(exercise_ids, diff_ts, disc_ts)

        diag = {
            "ssl_loss": ssl_loss.detach(),
            "student_norm": student_ts.norm(dim=-1).mean().detach(),
            "exercise_norm": diff_ts.norm(dim=-1).mean().detach(),
            "knowledge_norm": knowledge_ts.norm(dim=-1).mean().detach(),
        }
        return student_ts, diff_ts, disc_ts, knowledge_ts, ssl_loss, diag

    def mastery_matrix(self):
        self.graph_dict = self._move_graph_dict_to_current_device(self.graph_dict)
        s_all, _, k_all = self._fused_graph_forward(self.graph_dict, use_dropout=False)
        student_ts_all = self.transfer_student_layer(s_all)
        knowledge_ts = self.transfer_knowledge_layer(k_all)
        return student_ts_all, knowledge_ts


# =========================================================
# KaNCD interaction
# =========================================================
class KANCD_IF_Lite(nn.Module):
    def __init__(self, knowledge_num: int, latent_dim: int, hidden_dims: list, dropout: float = 0.5, dtype=torch.float32):
        super().__init__()
        self.knowledge_num = knowledge_num
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.dtype = dtype

        self.k_diff_full = nn.Linear(latent_dim, 1, dtype=dtype)
        self.stat_full = nn.Linear(latent_dim, 1, dtype=dtype)

        layers = OrderedDict()
        prev = knowledge_num
        for idx, hidden_dim in enumerate(hidden_dims):
            if idx > 0:
                layers[f"dropout{idx}"] = nn.Dropout(p=dropout)
            layers[f"linear{idx}"] = PosLinear(prev, hidden_dim)
            layers[f"activation{idx}"] = nn.Tanh()
            prev = hidden_dim
        layers[f"dropout{len(hidden_dims)}"] = nn.Dropout(p=dropout)
        layers[f"linear{len(hidden_dims)}"] = PosLinear(prev, 1)
        layers[f"activation{len(hidden_dims)}"] = nn.Sigmoid()
        self.mlp = nn.Sequential(layers)

        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

    def compute(self, student_ts, diff_ts, disc_ts, knowledge_ts, q_mask):
        batch, dim = student_ts.size()
        stu_emb = student_ts.view(batch, 1, dim).repeat(1, self.knowledge_num, 1)
        exer_emb = diff_ts.view(batch, 1, dim).repeat(1, self.knowledge_num, 1)
        knowledge_emb = knowledge_ts.unsqueeze(0).repeat(batch, 1, 1)

        input_x = torch.sigmoid(disc_ts) * (
            torch.sigmoid(self.stat_full(stu_emb * knowledge_emb)).view(batch, -1)
            - torch.sigmoid(self.k_diff_full(exer_emb * knowledge_emb)).view(batch, -1)
        ) * q_mask
        return self.mlp(input_x).view(-1)

    def transform(self, mastery, knowledge):
        batch, dim = mastery.size()
        stu_emb = mastery.view(batch, 1, dim).repeat(1, self.knowledge_num, 1)
        knowledge_emb = knowledge.unsqueeze(0).repeat(batch, 1, 1)
        return torch.sigmoid(self.stat_full(stu_emb * knowledge_emb)).view(batch, -1)

    def monotonicity(self):
        clipper = NoneNegClipper()
        self.k_diff_full.apply(clipper)
        self.stat_full.apply(clipper)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                layer.apply(clipper)


# =========================================================
# ORCDF + SEM full framework
# =========================================================
def _prob_to_logit(x):
    return torch.logit(torch.clamp(x, 1e-4, 1.0 - 1e-4))


class ORCDFPrismCDNet(nn.Module):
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
        latent_dim=None,
        warm_item_mask=None,
        item_base_mode="normal",
        gcn_layers=3,
        keep_prob=0.9,
        mode="all",
        ssl_temp=0.8,
        ssl_weight=1e-2,
        hidden_dims=None,
        sem_hidden=128,
        dtype=torch.float32,
        device="cpu",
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
        if hidden_dims is None:
            hidden_dims = [256, 128]
        if latent_dim is None:
            latent_dim = knowledge_n

        self.knowledge_n = int(knowledge_n)
        self.exer_n = int(exer_n)
        self.student_n = int(student_n)
        self.latent_dim = int(latent_dim)

        self.extractor = ORCDF_Extractor_Lite(
            student_num=self.student_n,
            exercise_num=self.exer_n,
            knowledge_num=self.knowledge_n,
            latent_dim=self.latent_dim,
            warm_item_mask=warm_item_mask,
            item_base_mode=item_base_mode,
            device=device,
            gcn_layers=gcn_layers,
            keep_prob=keep_prob,
            mode=mode,
            ssl_temp=ssl_temp,
            ssl_weight=ssl_weight,
            dtype=dtype,
        )
        self.inter_func = KANCD_IF_Lite(
            knowledge_num=self.knowledge_n,
            latent_dim=self.latent_dim,
            hidden_dims=hidden_dims,
            dropout=0.5,
            dtype=dtype,
        )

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
                raise ValueError(f"student_inter_count length mismatch: got {student_inter_count.shape[0]}, expected {self.student_n}")
        self.register_buffer("student_inter_count", torch.tensor(student_inter_count, dtype=torch.float32))

        if item_inter_count is None:
            item_inter_count = np.ones((self.exer_n,), dtype=np.float32)
        else:
            item_inter_count = np.asarray(item_inter_count, dtype=np.float32)
            if item_inter_count.shape[0] != self.exer_n:
                raise ValueError(f"item_inter_count length mismatch: got {item_inter_count.shape[0]}, expected {self.exer_n}")
        self.register_buffer("item_inter_count", torch.tensor(item_inter_count, dtype=torch.float32))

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

        self.student_sem_fusion = str(student_sem_fusion).lower()
        if self.student_sem_fusion not in ["residual", "gate"]:
            raise ValueError(f"Unsupported student_sem_fusion: {self.student_sem_fusion}")
        self.stu_gate_scale = float(stu_gate_scale)
        self.student_sem_inject_mode = str(student_sem_inject_mode).lower()
        valid_student_modes = [
            "none", "emb", "emb_gate", "emb_residual", "stat_prior", "emb_plus_stat_prior",
            "emb_gate_plus_stat_prior", "emb_count_residual", "emb_count_gate",
            "emb_count_residual_plus_stat_prior", "emb_count_gate_plus_stat_prior",
        ]
        if self.student_sem_inject_mode not in valid_student_modes:
            raise ValueError(f"Unsupported student_sem_inject_mode: {self.student_sem_inject_mode}")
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

        self.pair_gap_mode = str(pair_gap_mode).lower()
        valid_pair_modes = [
            "disc", "disc_gate", "logit_penalty", "logit_gate", "both",
            "logit_match_risk", "logit_match_risk_gate", "logit_match_risk_center", "logit_match_risk_center_gate", "none",
        ]
        if self.pair_gap_mode not in valid_pair_modes:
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

        self.student_sem_encoder = StudentSemanticEncoder(self.student_semantics.shape[1], self.latent_dim, sem_hidden=sem_hidden)
        self.student_sem_gate = nn.Linear(sem_hidden, self.latent_dim)
        self.student_stat_gate = nn.Linear(sem_hidden, 1)
        self.student_prior_adapter = nn.Linear(self.knowledge_n, self.latent_dim)
        self.item_sem_encoder = ItemSemanticEncoder(self.item_semantics.shape[1], self.latent_dim, sem_hidden=sem_hidden)

        gap_dim = self._infer_pair_gap_dim()
        self.pair_gap_encoder = PairGapEncoder(gap_dim=gap_dim, sem_hidden=sem_hidden)
        if not hasattr(self.pair_gap_encoder, "to_match_score"):
            self.pair_gap_encoder.to_match_score = nn.Sequential(nn.Linear(sem_hidden, 64), nn.ReLU(), nn.Linear(64, 1))
        if not hasattr(self.pair_gap_encoder, "to_risk_score"):
            self.pair_gap_encoder.to_risk_score = nn.Sequential(nn.Linear(sem_hidden, 64), nn.ReLU(), nn.Linear(64, 1))

        self.student_node_proj = nn.Linear(self.latent_dim, sem_hidden)
        self.item_node_proj = nn.Linear(self.latent_dim + 1, sem_hidden)
        self.item_adapter_node_proj = nn.Linear(self.latent_dim + 1, sem_hidden)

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
        beta_tensor = torch.tensor(float(pair_gap_beta_init), dtype=torch.float32)
        if self.pair_gap_beta_trainable:
            self.beta_gap = nn.Parameter(beta_tensor)
        else:
            self.register_buffer("beta_gap", beta_tensor)

        if self.pair_gap_zero_init:
            self._zero_init_pair_gap_heads()

        self.use_student_kcd_align = bool(use_student_kcd_align)
        self.student_kcd_align_lambda = float(student_kcd_align_lambda)
        self.student_kcd_align_warmup_epoch = int(student_kcd_align_warmup_epoch)
        self.student_kcd_align_ramp_epoch = int(student_kcd_align_ramp_epoch)
        self.student_kcd_align = None
        if self.use_student_kcd_align:
            self.student_kcd_align = StudentKCDAlign(StudentKCDAlignConfig(
                sem_dim=int(self.student_semantics.shape[1]),
                beh_dim=self.latent_dim,
                align_dim=int(student_kcd_align_dim),
                hidden_dim=int(student_kcd_align_hidden_dim),
                dropout=float(student_kcd_align_dropout),
                temperature=float(student_kcd_align_temperature),
                fixed_semantic_teacher=bool(student_kcd_align_fixed_semantic_teacher),
                use_local=bool(student_kcd_align_local),
                local_k=int(student_kcd_align_local_k),
                local_weight=float(student_kcd_align_local_weight),
                knowledge_n=self.knowledge_n,
                local_diff_weight=float(student_kcd_align_local_diff_weight),
                use_count_weight=bool(student_kcd_align_count_aware),
                count_weight_min=float(student_kcd_align_count_w_min),
                count_weight_max=float(student_kcd_align_count_w_max),
            ))

        self.use_item_kcd_align = bool(use_item_kcd_align)
        self.item_kcd_align_lambda = float(item_kcd_align_lambda)
        self.item_kcd_align_warmup_epoch = int(item_kcd_align_warmup_epoch)
        self.item_kcd_align_ramp_epoch = int(item_kcd_align_ramp_epoch)
        self.item_kcd_align = None
        if self.use_item_kcd_align:
            self.item_kcd_align = ItemKCDAlign(ItemKCDAlignConfig(
                sem_dim=int(self.item_semantics.shape[1]),
                beh_dim=self.latent_dim + 1,
                align_dim=int(item_kcd_align_dim),
                hidden_dim=int(item_kcd_align_hidden_dim),
                dropout=float(item_kcd_align_dropout),
                temperature=float(item_kcd_align_temperature),
                fixed_semantic_teacher=bool(item_kcd_align_fixed_semantic_teacher),
                use_local=bool(item_kcd_align_local),
                local_k=int(item_kcd_align_local_k),
                local_weight=float(item_kcd_align_local_weight),
                knowledge_n=self.knowledge_n,
                local_diff_weight=float(item_kcd_align_local_diff_weight),
                use_count_weight=bool(item_kcd_align_count_aware),
                count_weight_min=float(item_kcd_align_count_w_min),
                count_weight_max=float(item_kcd_align_count_w_max),
            ))

    def _infer_pair_gap_dim(self):
        if self.pair_gap_feature_mode == "legacy":
            return self.student_kc_mastery.shape[1] + self.student_reasoning.shape[1] + self.student_error.shape[1] + self.student_traits.shape[1] + self.student_steps.shape[1]
        if self.pair_gap_feature_mode == "safe":
            return self.student_kc_mastery.shape[1] + self.student_reasoning.shape[1] + self.student_steps.shape[1]
        if self.pair_gap_feature_mode == "safe_error":
            return self.student_kc_mastery.shape[1] + self.student_reasoning.shape[1] + self.student_steps.shape[1] + self.student_error.shape[1]
        if self.pair_gap_feature_mode == "lmcd":
            return (
                self.student_kc_mastery.shape[1]
                + self.student_reasoning.shape[1]
                + self.student_steps.shape[1]
                + self.student_error.shape[1]
                + self.student_traits.shape[1]
                + 5
            )
        raise ValueError(f"Unsupported pair_gap_feature_mode: {self.pair_gap_feature_mode}")

    def _zero_init_pair_gap_heads(self):
        for name in ["to_disc", "to_gap_score", "to_match_score", "to_risk_score"]:
            module = getattr(self.pair_gap_encoder, name, None)
            if module is None:
                continue
            last = None
            if isinstance(module, nn.Sequential):
                for m in reversed(module):
                    if isinstance(m, nn.Linear):
                        last = m
                        break
            elif isinstance(module, nn.Linear):
                last = module
            if last is not None:
                nn.init.zeros_(last.weight)
                if last.bias is not None:
                    nn.init.zeros_(last.bias)

    def set_graph(self, graph_dict):
        self.extractor.get_graph_dict(graph_dict)

    def refresh_flip_graph(self, flip_ratio=0.1):
        self.extractor.get_flip_graph(flip_ratio=flip_ratio)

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

    def get_beta_gap(self):
        return torch.clamp(self.beta_gap, min=0.0)

    def apply_gap_score_activation(self, gap_score_raw):
        if self.pair_gap_score_source == "heuristic":
            return gap_score_raw
        if self.pair_gap_score_activation == "raw":
            return gap_score_raw
        if self.pair_gap_score_activation == "softplus":
            return F.softplus(gap_score_raw)
        if self.pair_gap_score_activation == "sigmoid":
            return torch.sigmoid(gap_score_raw)
        if self.pair_gap_score_activation == "softplus_clamp":
            return torch.clamp(F.softplus(gap_score_raw), min=0.0, max=self.pair_gap_score_max)
        raise ValueError(f"Unsupported pair_gap_score_activation: {self.pair_gap_score_activation}")

    def normalize_pair_gap_target(self, gap_target_raw):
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

    def transform_pair_target(self, gap_target):
        if self.pair_loss_target_transform == "none":
            return gap_target.detach()
        if self.pair_loss_target_transform == "sigmoid":
            return torch.sigmoid(gap_target.detach())
        if self.pair_loss_target_transform == "batch_minmax":
            tgt = gap_target.detach()
            return (tgt - tgt.min()) / (tgt.max() - tgt.min() + 1e-8)
        raise ValueError(f"Unsupported pair_loss_target_transform: {self.pair_loss_target_transform}")

    @staticmethod
    def compute_pair_rank_loss(gap_score_pred, gap_target, margin_tgt=1e-4):
        pred_diff = gap_score_pred.unsqueeze(1) - gap_score_pred.unsqueeze(0)
        tgt_diff = gap_target.unsqueeze(1) - gap_target.unsqueeze(0)
        sign = torch.sign(tgt_diff)
        mask = tgt_diff.abs() > margin_tgt
        if mask.sum() == 0:
            return torch.tensor(0.0, device=gap_score_pred.device)
        return F.softplus(-sign[mask] * pred_diff[mask]).mean()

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
    def compute_match_risk_scores(match_score_raw, risk_score_raw):
        return F.softplus(match_score_raw), F.softplus(risk_score_raw)

    @staticmethod
    def compute_centered_pair_delta(match_score, risk_score):
        raw_delta = match_score - risk_score
        centered = raw_delta - raw_delta.mean().detach()
        return torch.tanh(centered), centered

    @staticmethod
    def compute_uncertainty_gate(base_logit):
        p_base = torch.sigmoid(base_logit.detach())
        return torch.clamp(4.0 * p_base * (1.0 - p_base), min=0.0, max=1.0)

    def _use_student_emb_delta(self):
        return self.student_sem_inject_mode in ["emb", "emb_residual", "emb_gate", "emb_plus_stat_prior", "emb_gate_plus_stat_prior", "emb_count_residual", "emb_count_gate", "emb_count_residual_plus_stat_prior", "emb_count_gate_plus_stat_prior"]

    def _use_student_stat_prior(self):
        return "stat_prior" in self.student_sem_inject_mode

    def get_student_emb_weight(self, stu_id):
        if self.stu_emb_count_fusion == "fixed":
            return torch.ones((stu_id.size(0), 1), device=stu_id.device)
        if self.stu_emb_count_fusion == "count_sqrt":
            count = self.student_inter_count[stu_id].unsqueeze(-1)
            return self.stu_emb_count_w_max / torch.sqrt(count + 1.0)
        raise ValueError(f"Unsupported stu_emb_count_fusion: {self.stu_emb_count_fusion}")

    def get_student_stat_weight(self, stu_id, stu_sem_latent=None):
        if self.stu_stat_fusion == "fixed":
            return torch.full((stu_id.size(0), 1), self.stu_stat_weight, device=stu_id.device)
        if self.stu_stat_fusion == "count_sqrt":
            count = self.student_inter_count[stu_id].unsqueeze(-1)
            return self.stu_stat_w_max / torch.sqrt(count + 1.0)
        if self.stu_stat_fusion == "learnable":
            if stu_sem_latent is None:
                raise ValueError("stu_sem_latent is required when stu_stat_fusion='learnable'")
            return self.stu_stat_w_max * torch.sigmoid(self.student_stat_gate(stu_sem_latent))
        raise ValueError(f"Unsupported stu_stat_fusion: {self.stu_stat_fusion}")

    def build_kc_prior_vector(self, stu_id):
        mastery = self.student_kc_mastery[stu_id]
        if mastery.size(1) == self.latent_dim:
            return torch.clamp(mastery, 1e-4, 1.0 - 1e-4)
        if mastery.size(1) == self.knowledge_n:
            return torch.sigmoid(self.student_prior_adapter(mastery))
        return mastery.mean(dim=-1, keepdim=True).repeat(1, self.latent_dim).clamp(1e-4, 1.0 - 1e-4)

    def apply_student_semantics(self, student_ts_base, stu_id, stu_sem_latent, delta_stu_emb):
        student_ts = student_ts_base
        diag = {
            "stu_emb_w_mean": torch.tensor(0.0, device=student_ts.device),
            "stu_sem_delta_norm": torch.tensor(0.0, device=student_ts.device),
            "stu_stat_w_mean": torch.tensor(0.0, device=student_ts.device),
            "stat_prior_diff": torch.tensor(0.0, device=student_ts.device),
            "stat_shift": torch.tensor(0.0, device=student_ts.device),
        }
        if not self.use_stu_sem:
            return student_ts, diag
        if self._use_student_emb_delta():
            if self.student_sem_inject_mode in ["emb_gate", "emb_gate_plus_stat_prior", "emb_count_gate", "emb_count_gate_plus_stat_prior"]:
                gate = self.stu_gate_scale * torch.sigmoid(self.student_sem_gate(stu_sem_latent))
                if "emb_count" in self.student_sem_inject_mode:
                    gate = gate * self.get_student_emb_weight(stu_id)
                student_ts = student_ts + gate * delta_stu_emb
                diag["stu_emb_w_mean"] = gate.mean().detach()
            else:
                w = self.alpha_s
                if "emb_count" in self.student_sem_inject_mode:
                    w = w * self.get_student_emb_weight(stu_id)
                student_ts = student_ts + w * delta_stu_emb
                diag["stu_emb_w_mean"] = torch.as_tensor(w, device=student_ts.device).float().mean().detach()
            diag["stu_sem_delta_norm"] = delta_stu_emb.norm(dim=-1).mean().detach()
        if self._use_student_stat_prior():
            if self.stu_stat_source == "kc_mastery":
                prior_vec = _prob_to_logit(self.build_kc_prior_vector(stu_id))
            elif self.stu_stat_source == "sem_mlp":
                prior_vec = delta_stu_emb
            else:
                raise ValueError(f"Unsupported stu_stat_source: {self.stu_stat_source}")
            w = self.get_student_stat_weight(stu_id, stu_sem_latent)
            before = student_ts
            student_ts = (1.0 - w) * student_ts + w * prior_vec
            diag["stu_stat_w_mean"] = w.mean().detach()
            diag["stat_prior_diff"] = torch.mean(torch.abs(before.detach() - prior_vec.detach())).detach()
            diag["stat_shift"] = torch.mean(torch.abs(student_ts.detach() - before.detach())).detach()
        return student_ts, diag

    def get_student_prior_reg_weight(self, stu_id):
        if self.stu_prior_reg_fusion == "fixed":
            return torch.full((stu_id.size(0), 1), self.stu_prior_reg_weight, device=stu_id.device)
        if self.stu_prior_reg_fusion == "count_sqrt":
            count = self.student_inter_count[stu_id].unsqueeze(-1)
            return self.stu_prior_reg_w_max / torch.sqrt(count + 1.0)
        raise ValueError(f"Unsupported stu_prior_reg_fusion: {self.stu_prior_reg_fusion}")

    def build_student_prior_reg_target(self, stu_id, delta_stu_emb=None):
        if self.stu_prior_reg_source == "kc_mastery":
            return self.build_kc_prior_vector(stu_id)
        if self.stu_prior_reg_source == "sem_mlp":
            if delta_stu_emb is None:
                raise ValueError("delta_stu_emb is required when stu_prior_reg_source='sem_mlp'")
            return torch.sigmoid(delta_stu_emb)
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
            per_dim = posterior_prob * (torch.log(posterior_prob) - torch.log(prior_prob)) + (1.0 - posterior_prob) * (torch.log(1.0 - posterior_prob) - torch.log(1.0 - prior_prob))
            per_sample = per_dim.mean(dim=-1)
        else:
            raise ValueError(f"Unsupported stu_prior_reg_loss: {self.stu_prior_reg_loss}")
        loss = (w.view(-1) * per_sample).mean()
        return loss, {"stu_prior_reg_loss": loss.detach(), "stu_prior_reg_w_mean": w.mean().detach(), "stu_prior_reg_diff": torch.mean(torch.abs(diff.detach())).detach()}

    def build_pair_gap(self, stu_id, item_id):
        stu_kc = self.student_kc_mastery[stu_id]
        item_req = self.item_kc_requirements[item_id]
        req_mask = (item_req > 0).float()
        kc_gap = F.relu(item_req - stu_kc)
        kc_gap_score = (kc_gap * req_mask).sum(dim=-1) / req_mask.sum(dim=-1).clamp_min(1.0)
        stu_reason = self.student_reasoning[stu_id]
        item_reason = self.item_reasoning[item_id]
        reason_gap = F.relu(item_reason - stu_reason)
        reason_gap_score = reason_gap.mean(dim=-1) if reason_gap.numel() > 0 else torch.zeros_like(kc_gap_score)
        stu_error = self.student_error[stu_id]
        item_error = self.item_error[item_id]
        error_abs = torch.abs(item_error - stu_error)
        error_risk = item_error * stu_error
        error_gap_score = error_abs.mean(dim=-1) if error_abs.numel() > 0 else torch.zeros_like(kc_gap_score)
        error_risk_score = error_risk.mean(dim=-1) if error_risk.numel() > 0 else torch.zeros_like(kc_gap_score)
        stu_traits = self.student_traits[stu_id]
        trait_score = stu_traits.mean(dim=-1) if stu_traits.numel() > 0 else torch.zeros_like(kc_gap_score)
        stu_steps = self.student_steps[stu_id]
        item_steps = self.item_steps[item_id]
        step_gap = F.relu(item_steps - stu_steps)
        step_risk = item_steps * (1.0 - stu_steps)
        step_gap_score = step_gap.mean(dim=-1) if step_gap.numel() > 0 else torch.zeros_like(kc_gap_score)
        step_risk_score = step_risk.mean(dim=-1) if step_risk.numel() > 0 else torch.zeros_like(kc_gap_score)
        if self.pair_gap_feature_mode == "legacy":
            gap_feat = torch.cat([kc_gap, reason_gap, error_abs, stu_traits, step_gap], dim=-1)
            error_component = error_gap_score
            step_component = step_gap_score
        elif self.pair_gap_feature_mode == "safe":
            gap_feat = torch.cat([kc_gap, reason_gap, step_gap], dim=-1)
            error_component = torch.zeros_like(kc_gap_score)
            step_component = step_gap_score
        elif self.pair_gap_feature_mode == "safe_error":
            gap_feat = torch.cat([kc_gap, reason_gap, step_gap, error_risk], dim=-1)
            error_component = error_risk_score
            step_component = step_gap_score
        elif self.pair_gap_feature_mode == "lmcd":
            scalar_feedback = torch.stack([kc_gap_score, reason_gap_score, step_risk_score, error_risk_score, trait_score], dim=-1)
            gap_feat = torch.cat([kc_gap, reason_gap, step_risk, error_risk, stu_traits, scalar_feedback], dim=-1)
            error_component = error_risk_score
            step_component = step_risk_score
        else:
            raise ValueError(f"Unsupported pair_gap_feature_mode: {self.pair_gap_feature_mode}")
        gap_target_raw = kc_gap_score + 0.5 * reason_gap_score + 0.3 * error_component + 0.4 * step_component + 0.2 * trait_score
        gap_target = self.normalize_pair_gap_target(gap_target_raw)
        return gap_feat, gap_target, {
            "kc_gap_mean": kc_gap_score.detach(),
            "reason_gap_mean": reason_gap_score.detach(),
            "error_gap_mean": error_component.detach(),
            "step_gap_mean": step_component.detach(),
            "gap_target_raw": gap_target_raw.detach(),
        }

    def _pair_gap_forward(self, gap_feat, gap_parts):
        h = self.pair_gap_encoder.backbone(gap_feat)
        delta_disc = self.pair_gap_encoder.to_disc(h)
        gap_score_raw = self.pair_gap_encoder.to_gap_score(h).view(-1)
        match_score_raw = self.pair_gap_encoder.to_match_score(h).view(-1)
        risk_score_raw = self.pair_gap_encoder.to_risk_score(h).view(-1)
        if self.pair_gap_score_source == "heuristic":
            gap_score_pred = self.normalize_pair_gap_target(gap_parts["gap_target_raw"])
        else:
            gap_score_pred = self.apply_gap_score_activation(gap_score_raw)
        match_score, risk_score = self.compute_match_risk_scores(match_score_raw, risk_score_raw)
        if self.pair_gap_mode in ["logit_match_risk_center", "logit_match_risk_center_gate"]:
            pair_delta, raw_center = self.compute_centered_pair_delta(match_score, risk_score)
        else:
            raw_center = match_score - risk_score
            pair_delta = torch.tanh(raw_center)
        return delta_disc, gap_score_pred, match_score, risk_score, pair_delta, raw_center

    def _behavior_matrices(self):
        self.extractor.graph_dict = self.extractor._move_graph_dict_to_current_device(self.extractor.graph_dict)
        s_all, e_all, k_all = self.extractor._fused_graph_forward(self.extractor.graph_dict, use_dropout=False)
        student_ts_all = self.extractor.transfer_student_layer(s_all)
        diff_ts_all = self.extractor.transfer_exercise_layer(e_all)
        disc_ts_all = self.extractor.disc_emb.weight
        knowledge_ts = self.extractor.transfer_knowledge_layer(k_all)
        return student_ts_all, diff_ts_all, disc_ts_all, knowledge_ts

    def get_student_behavior_embedding_for_kcd(self, student_ids):
        student_ts_all, _, _, _ = self._behavior_matrices()
        return student_ts_all[student_ids]

    def get_item_behavior_embedding_for_kcd(self, item_ids):
        _, diff_ts_all, disc_ts_all, _ = self._behavior_matrices()
        return torch.cat([diff_ts_all[item_ids], disc_ts_all[item_ids]], dim=-1)

    def compute_student_kcd_align_loss(self, stu_id):
        if self.student_kcd_align is None:
            zero = torch.tensor(0.0, device=stu_id.device)
            return zero, {}
        return self.student_kcd_align.compute_loss_from_batch(
            batch_student_ids=stu_id,
            student_semantics_all=self.student_semantics,
            get_student_behavior_fn=self.get_student_behavior_embedding_for_kcd,
            student_counts=self.student_inter_count,
        )

    def compute_item_kcd_align_loss(self, item_id):
        if self.item_kcd_align is None:
            zero = torch.tensor(0.0, device=item_id.device)
            return zero, {}
        return self.item_kcd_align.compute_loss_from_batch(
            batch_item_ids=item_id,
            item_semantics_all=self.item_semantics,
            get_item_behavior_fn=self.get_item_behavior_embedding_for_kcd,
            item_counts=self.item_inter_count,
        )

    def forward(self, stu_id, item_id, q_mask, epoch_i=None):
        student_ts_base, diff_ts_base, disc_ts_base, knowledge_ts, ssl_loss, diag = self.extractor.extract(stu_id, item_id)

        stu_sem_latent = delta_stu_emb = None
        if self.use_stu_sem or self.use_stu_prior_reg or self.use_student_kcd_align:
            stu_sem_latent, delta_stu_emb = self.student_sem_encoder(self.student_semantics[stu_id])
        item_sem_latent = delta_exer_emb = delta_disc_item = None
        if self.use_item_sem or self.use_item_kcd_align:
            item_sem_latent, delta_exer_emb, delta_disc_item = self.item_sem_encoder(self.item_semantics[item_id])

        student_ts = student_ts_base
        if stu_sem_latent is not None and delta_stu_emb is not None:
            student_ts, stat_diag = self.apply_student_semantics(student_ts_base, stu_id, stu_sem_latent, delta_stu_emb)
            diag.update(stat_diag)
        else:
            zero = torch.tensor(0.0, device=stu_id.device)
            diag.update({"stu_emb_w_mean": zero, "stu_sem_delta_norm": zero, "stu_stat_w_mean": zero, "stat_prior_diff": zero, "stat_shift": zero})

        diff_ts = diff_ts_base
        disc_ts = disc_ts_base
        if self.use_item_sem:
            if self.use_item_emb_sem and delta_exer_emb is not None:
                diff_ts = diff_ts + self.alpha_e * delta_exer_emb
            if self.use_item_disc_sem and delta_disc_item is not None:
                disc_ts = disc_ts + self.alpha_item_disc * delta_disc_item

        gap_score_pred = gap_target = pair_delta = None
        match_score = risk_score = raw_center = None
        pair_loss = torch.tensor(0.0, device=stu_id.device)
        node_loss = torch.tensor(0.0, device=stu_id.device)
        if self.use_pair_gap and self.pair_gap_mode != "none":
            gap_feat, gap_target, gap_parts = self.build_pair_gap(stu_id, item_id)
            delta_disc_gap, gap_score_pred, match_score, risk_score, pair_delta, raw_center = self._pair_gap_forward(gap_feat, gap_parts)
            if self.pair_gap_mode in ["disc", "disc_gate", "both"]:
                if self.pair_gap_mode == "disc_gate":
                    gate = torch.sigmoid(gap_score_pred).view(-1, 1)
                    disc_ts = disc_ts + self.alpha_gap_disc * gate * delta_disc_gap
                    diag["gap_gate_mean"] = gate.mean().detach()
                else:
                    disc_ts = disc_ts + self.alpha_gap_disc * delta_disc_gap
            if self.use_pair_loss:
                pair_loss = self.compute_pair_aux_loss(gap_score_pred, gap_target)
            diag.update({
                "gap_pred_mean": gap_score_pred.mean().detach(),
                "gap_tgt_mean": gap_target.mean().detach(),
                "kc_gap_mean": gap_parts["kc_gap_mean"].mean().detach(),
                "reason_gap_mean": gap_parts["reason_gap_mean"].mean().detach(),
                "error_gap_mean": gap_parts["error_gap_mean"].mean().detach(),
                "step_gap_mean": gap_parts["step_gap_mean"].mean().detach(),
                "match_score_mean": match_score.mean().detach(),
                "risk_score_mean": risk_score.mean().detach(),
                "pair_delta_mean": pair_delta.mean().detach(),
                "pair_delta_abs_mean": pair_delta.abs().mean().detach(),
                "pair_delta_centered_mean": raw_center.mean().detach(),
            })
        else:
            zero = torch.tensor(0.0, device=stu_id.device)
            diag.update({"gap_pred_mean": zero, "gap_tgt_mean": zero, "kc_gap_mean": zero, "reason_gap_mean": zero, "error_gap_mean": zero, "step_gap_mean": zero, "match_score_mean": zero, "risk_score_mean": zero, "pair_delta_mean": zero, "pair_delta_abs_mean": zero, "pair_delta_centered_mean": zero})

        base_prob = self.inter_func.compute(student_ts=student_ts, diff_ts=diff_ts, disc_ts=disc_ts, knowledge_ts=knowledge_ts, q_mask=q_mask)
        base_logit = _prob_to_logit(base_prob).view(-1)
        final_logit = base_logit
        if self.use_pair_gap and gap_score_pred is not None:
            if self.pair_gap_mode in ["logit_penalty", "both"]:
                beta_base = self.get_beta_gap()
                scale = self.scheduled_weight(1.0, epoch_i, self.pair_gap_penalty_warmup_epoch, self.pair_gap_penalty_ramp_epoch)
                beta_eff = beta_base * float(scale)
                penalty = beta_eff * gap_score_pred
                final_logit = base_logit - penalty
                diag["beta_gap_base"] = beta_base.detach()
                diag["pair_gap_penalty_scale"] = torch.tensor(float(scale), device=stu_id.device)
                diag["beta_gap"] = beta_eff.detach()
                diag["gap_penalty_mean"] = penalty.mean().detach()
            elif self.pair_gap_mode == "logit_gate":
                beta_base = self.get_beta_gap()
                scale = self.scheduled_weight(1.0, epoch_i, self.pair_gap_penalty_warmup_epoch, self.pair_gap_penalty_ramp_epoch)
                beta_eff = beta_base * float(scale)
                gate = torch.sigmoid(gap_score_pred)
                factor = torch.clamp(1.0 - beta_eff * gate, min=0.0, max=1.0)
                final_logit = base_logit * factor
                diag["beta_gap_base"] = beta_base.detach()
                diag["pair_gap_penalty_scale"] = torch.tensor(float(scale), device=stu_id.device)
                diag["beta_gap"] = beta_eff.detach()
                diag["gap_gate_mean"] = gate.mean().detach()
                diag["gap_factor_mean"] = factor.mean().detach()
            elif self.pair_gap_mode in ["logit_match_risk", "logit_match_risk_gate", "logit_match_risk_center", "logit_match_risk_center_gate"]:
                gamma_base = self.get_beta_gap()
                scale = self.scheduled_weight(1.0, epoch_i, self.pair_gap_penalty_warmup_epoch, self.pair_gap_penalty_ramp_epoch)
                gamma_eff = gamma_base * float(scale)
                if self.pair_gap_mode in ["logit_match_risk_gate", "logit_match_risk_center_gate"]:
                    unc = self.compute_uncertainty_gate(base_logit)
                else:
                    unc = torch.ones_like(base_logit)
                correction = gamma_eff * unc * pair_delta
                final_logit = base_logit + correction
                diag["beta_gap_base"] = gamma_base.detach()
                diag["pair_gap_penalty_scale"] = torch.tensor(float(scale), device=stu_id.device)
                diag["beta_gap"] = gamma_eff.detach()
                diag["pair_uncertainty_mean"] = unc.mean().detach()
                diag["pair_correction_mean"] = correction.mean().detach()
                diag["pair_correction_abs_mean"] = correction.abs().mean().detach()
        for k in ["beta_gap_base", "pair_gap_penalty_scale", "beta_gap", "gap_penalty_mean", "gap_gate_mean", "gap_factor_mean", "pair_uncertainty_mean", "pair_correction_mean", "pair_correction_abs_mean"]:
            if k not in diag:
                diag[k] = torch.tensor(0.0, device=stu_id.device)
        pred = torch.sigmoid(final_logit).view(-1)
        diag["base_logit_mean"] = base_logit.mean().detach()
        diag["final_logit_mean"] = final_logit.mean().detach()

        if self.use_node_loss and self.node_loss_mode != "off":
            terms = []
            if self.node_loss_mode == "legacy":
                if self.use_stu_node_loss and self.use_stu_sem and stu_sem_latent is not None and self.student_sem_inject_mode != "none":
                    stu_node_repr = self.student_node_proj(student_ts_base)
                    if self.stu_node_low_count_threshold >= 0:
                        count = self.student_inter_count[stu_id]
                        mask = (count <= self.stu_node_low_count_threshold).float()
                        per = cosine_mse_loss_per_sample(stu_node_repr, stu_sem_latent.detach())
                        terms.append((per * mask).sum() / (mask.sum() + 1e-8))
                    else:
                        terms.append(cosine_mse_loss(stu_node_repr, stu_sem_latent.detach()))
                if self.use_item_node_loss and self.use_item_sem and item_sem_latent is not None:
                    item_node_repr = self.item_node_proj(torch.cat([diff_ts_base, disc_ts_base], dim=-1))
                    terms.append(cosine_mse_loss(item_node_repr, item_sem_latent.detach()))
            elif self.node_loss_mode == "item_adapter":
                if self.use_item_node_loss and self.use_item_sem and item_sem_latent is not None:
                    de = torch.zeros_like(diff_ts_base) if delta_exer_emb is None else delta_exer_emb
                    dd = torch.zeros_like(disc_ts_base) if delta_disc_item is None else delta_disc_item
                    terms.append(cosine_mse_loss(self.item_adapter_node_proj(torch.cat([de, dd], dim=-1)), item_sem_latent.detach()))
            if terms:
                node_loss = sum(terms)

        stu_prior_reg_loss = torch.tensor(0.0, device=stu_id.device)
        if self.use_stu_sem and self.use_stu_prior_reg:
            prior = self.build_student_prior_reg_target(stu_id, delta_stu_emb=delta_stu_emb)
            posterior = torch.sigmoid(student_ts)
            stu_prior_reg_loss, prior_diag = self.compute_student_prior_reg_loss(posterior, prior, stu_id)
            diag.update(prior_diag)
        else:
            zero = torch.tensor(0.0, device=stu_id.device)
            diag.update({"stu_prior_reg_loss": zero, "stu_prior_reg_w_mean": zero, "stu_prior_reg_diff": zero})

        lambda_node_eff = self.scheduled_weight(self.lambda_node, epoch_i, self.node_loss_warmup_epoch, self.node_loss_ramp_epoch)
        lambda_pair_eff = self.scheduled_weight(self.lambda_pair, epoch_i, self.pair_loss_warmup_epoch, self.pair_loss_ramp_epoch)
        lambda_stu_prior_eff = self.scheduled_weight(self.lambda_stu_prior, epoch_i, self.stu_prior_reg_warmup_epoch, self.stu_prior_reg_ramp_epoch)
        aux_total = torch.tensor(0.0, device=stu_id.device)
        if self.use_node_loss and self.node_loss_mode != "off":
            aux_total = aux_total + lambda_node_eff * node_loss
        if self.use_pair_gap and self.use_pair_loss:
            aux_total = aux_total + lambda_pair_eff * pair_loss
        if self.use_stu_sem and self.use_stu_prior_reg:
            aux_total = aux_total + lambda_stu_prior_eff * stu_prior_reg_loss

        lambda_student_kcd_eff = self.scheduled_weight(self.student_kcd_align_lambda, epoch_i, self.student_kcd_align_warmup_epoch, self.student_kcd_align_ramp_epoch)
        if self.use_student_kcd_align:
            stu_kcd_loss, stu_kcd_diag = self.compute_student_kcd_align_loss(stu_id)
            aux_total = aux_total + lambda_student_kcd_eff * stu_kcd_loss
            diag["student_kcd_align_loss"] = stu_kcd_diag.get("student_kcd_total", stu_kcd_loss.detach())
            diag["student_kcd_global"] = stu_kcd_diag.get("student_kcd_global", torch.tensor(0.0, device=stu_id.device))
            diag["student_kcd_local"] = stu_kcd_diag.get("student_kcd_local", torch.tensor(0.0, device=stu_id.device))
            diag["student_kcd_unique_n"] = stu_kcd_diag.get("student_kcd_unique_n", torch.tensor(0.0, device=stu_id.device))
        else:
            zero = torch.tensor(0.0, device=stu_id.device)
            diag.update({"student_kcd_align_loss": zero, "student_kcd_global": zero, "student_kcd_local": zero, "student_kcd_unique_n": zero})

        lambda_item_kcd_eff = self.scheduled_weight(self.item_kcd_align_lambda, epoch_i, self.item_kcd_align_warmup_epoch, self.item_kcd_align_ramp_epoch)
        if self.use_item_kcd_align:
            item_kcd_loss, item_kcd_diag = self.compute_item_kcd_align_loss(item_id)
            aux_total = aux_total + lambda_item_kcd_eff * item_kcd_loss
            diag["item_kcd_align_loss"] = item_kcd_diag.get("item_kcd_total", item_kcd_loss.detach())
            diag["item_kcd_global"] = item_kcd_diag.get("item_kcd_global", torch.tensor(0.0, device=stu_id.device))
            diag["item_kcd_local"] = item_kcd_diag.get("item_kcd_local", torch.tensor(0.0, device=stu_id.device))
            diag["item_kcd_unique_n"] = item_kcd_diag.get("item_kcd_unique_n", torch.tensor(0.0, device=stu_id.device))
        else:
            zero = torch.tensor(0.0, device=stu_id.device)
            diag.update({"item_kcd_align_loss": zero, "item_kcd_global": zero, "item_kcd_local": zero, "item_kcd_unique_n": zero})

        diag["lambda_node_eff"] = torch.tensor(lambda_node_eff, device=stu_id.device)
        diag["lambda_pair_eff"] = torch.tensor(lambda_pair_eff, device=stu_id.device)
        diag["lambda_stu_prior_eff"] = torch.tensor(lambda_stu_prior_eff, device=stu_id.device)
        diag["lambda_student_kcd_eff"] = torch.tensor(lambda_student_kcd_eff, device=stu_id.device)
        diag["lambda_item_kcd_eff"] = torch.tensor(lambda_item_kcd_eff, device=stu_id.device)
        diag["node_loss"] = node_loss.detach()
        diag["pair_loss"] = pair_loss.detach()
        return pred, ssl_loss, aux_total, diag

    def diagnose(self):
        mastery, knowledge = self.extractor.mastery_matrix()
        return self.inter_func.transform(mastery, knowledge)

    def monotonicity(self):
        self.inter_func.monotonicity()


class ORCDF_prism_cd(CDM):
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
        latent_dim=None,
        warm_item_mask=None,
        item_base_mode="normal",
        gcn_layers=3,
        keep_prob=0.9,
        mode="all",
        flip_ratio=0.1,
        ssl_temp=0.8,
        ssl_weight=1e-2,
        **sem_kwargs,
    ):
        super().__init__()
        self.knowledge_n = knowledge_n
        self.exer_n = exer_n
        self.student_n = student_n
        self.log_name = log_name
        self.best_model = best_model
        self.flip_ratio = flip_ratio
        self.item_base_mode = item_base_mode
        self.net = ORCDFPrismCDNet(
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
            latent_dim=latent_dim if latent_dim is not None else knowledge_n,
            warm_item_mask=warm_item_mask,
            item_base_mode=item_base_mode,
            gcn_layers=gcn_layers,
            keep_prob=keep_prob,
            mode=mode,
            ssl_temp=ssl_temp,
            ssl_weight=ssl_weight,
            hidden_dims=[256, 128],
            device="cpu",
            **sem_kwargs,
        )
        self._graph_built = False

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

    def _ensure_graph(self, train_data, device):
        if self._graph_built:
            return
        graph_dict = build_orcdf_graph_from_dataloader(train_loader=train_data, student_n=self.student_n, exer_n=self.exer_n, knowledge_n=self.knowledge_n)
        moved = {}
        for k, v in graph_dict.items():
            moved[k] = v.coalesce().to(device) if torch.is_tensor(v) else v
        self.net.set_graph(moved)
        self._graph_built = True

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False, early_stop=False, patience=5, min_delta=1e-4, monitor="auc"):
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
        self._ensure_graph(train_data, device)
        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.net.parameters(), lr=lr)
        best_metric = None
        best_epoch = -1
        bad_count = 0
        if early_stop:
            self._write_log(f"Early stopping enabled: monitor={monitor}, patience={patience}, min_delta={min_delta}")
        diag_keys = [
            "ssl_loss", "student_norm", "exercise_norm", "knowledge_norm", "node_loss", "pair_loss", "gap_pred_mean", "gap_tgt_mean",
            "kc_gap_mean", "reason_gap_mean", "error_gap_mean", "step_gap_mean", "match_score_mean", "risk_score_mean",
            "pair_delta_mean", "pair_delta_abs_mean", "pair_delta_centered_mean", "pair_uncertainty_mean", "pair_correction_mean",
            "student_kcd_align_loss", "student_kcd_global", "student_kcd_local", "item_kcd_align_loss", "item_kcd_global", "item_kcd_local",
            "stu_prior_reg_loss", "stu_prior_reg_w_mean", "stu_prior_reg_diff", "lambda_node_eff", "lambda_pair_eff", "lambda_stu_prior_eff",
            "lambda_student_kcd_eff", "lambda_item_kcd_eff", "base_logit_mean", "final_logit_mean",
        ]
        for epoch_i in range(epoch):
            self.net.train()
            self.net.refresh_flip_graph(flip_ratio=self.flip_ratio)
            epoch_bce, epoch_ssl, epoch_aux, epoch_total = [], [], [], []
            diag_acc = {k: [] for k in diag_keys}
            for batch_data in tqdm(train_data, f"Epoch {epoch_i + 1}/{epoch}", disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)
                pred, ssl_loss, aux_total, diag = self.net(user_id, item_id, knowledge_emb, epoch_i=epoch_i)
                bce_loss = loss_function(pred, y)
                loss = bce_loss + ssl_loss + aux_total
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.net.monotonicity()
                epoch_bce.append(float(bce_loss.detach().cpu().item()))
                epoch_ssl.append(float(ssl_loss.detach().cpu().item()))
                epoch_aux.append(float(aux_total.detach().cpu().item()))
                epoch_total.append(float(loss.detach().cpu().item()))
                for k in diag_keys:
                    v = diag.get(k, torch.tensor(0.0, device=device))
                    diag_acc[k].append(float(v.detach().float().mean().cpu().item()))
            now = time.time()
            bce_m = float(np.mean(epoch_bce)) if epoch_bce else 0.0
            ssl_m = float(np.mean(epoch_ssl)) if epoch_ssl else 0.0
            aux_m = float(np.mean(epoch_aux)) if epoch_aux else 0.0
            total_m = float(np.mean(epoch_total)) if epoch_total else 0.0
            diag_mean = {k: float(np.mean(v)) if v else 0.0 for k, v in diag_acc.items()}
            msg = (
                f"[Epoch {epoch_i + 1}/{epoch}] loss(total={total_m:.6f}, bce={bce_m:.6f}, ssl={ssl_m:.6f}, aux={aux_m:.6f}) | "
                f"lambda(node={diag_mean['lambda_node_eff']:.6f}, pair={diag_mean['lambda_pair_eff']:.6f}, prior={diag_mean['lambda_stu_prior_eff']:.6f}, stu_kcd={diag_mean['lambda_student_kcd_eff']:.6f}, item_kcd={diag_mean['lambda_item_kcd_eff']:.6f}) | "
                f"node={diag_mean['node_loss']:.6f} pair={diag_mean['pair_loss']:.6f} prior={diag_mean['stu_prior_reg_loss']:.6f} | "
                f"kcd(stu={diag_mean['student_kcd_align_loss']:.6f}, item={diag_mean['item_kcd_align_loss']:.6f}) | "
                f"gap(pred={diag_mean['gap_pred_mean']:.4f}, tgt={diag_mean['gap_tgt_mean']:.4f}, kc={diag_mean['kc_gap_mean']:.4f}, err={diag_mean['error_gap_mean']:.4f}) | "
                f"match_risk(match={diag_mean['match_score_mean']:.4f}, risk={diag_mean['risk_score_mean']:.4f}, delta={diag_mean['pair_delta_mean']:.4f}, abs={diag_mean['pair_delta_abs_mean']:.4f}, corr={diag_mean['pair_correction_mean']:.6f}) | "
                f"logit(base={diag_mean['base_logit_mean']:.4f}, final={diag_mean['final_logit_mean']:.4f}) | time={now - last_time:.2f}s"
            )
            self._write_log(msg)
            last_time = now
            if test_data is not None:
                auc, accuracy, rmse = self.eval(test_data, device=device, save=False, name="Valid", silence=silence)
                current_metric = self._get_monitor_value(auc, accuracy, rmse, monitor)
                self._write_log("[Epoch %d/%d] valid auc: %.6f, accuracy: %.6f, rmse: %.6f, %s: %.6f" % (epoch_i + 1, epoch, auc, accuracy, rmse, monitor, current_metric))
                if self._is_better(current_metric, best_metric, monitor, min_delta):
                    best_metric = current_metric
                    best_epoch = epoch_i + 1
                    bad_count = 0
                    self._write_log(f"Update best model! best_epoch={best_epoch}, best_{monitor}={best_metric:.6f}")
                    self.save(self.best_model)
                else:
                    bad_count += 1
                    self._write_log(f"No improvement. bad_count={bad_count}/{patience}, best_epoch={best_epoch}, best_{monitor}={best_metric:.6f}")
                    if early_stop and bad_count >= patience:
                        self._write_log(f"Early stopped at epoch {epoch_i + 1}. best_epoch={best_epoch}, best_{monitor}={best_metric:.6f}")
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
                pred, _, _, _ = self.net(user_id, item_id, knowledge_emb, epoch_i=None)
                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())
        y_true_bin = (np.array(y_true) >= 0.5).astype(np.int32)
        y_pred_arr = np.array(y_pred, dtype=np.float32)
        auc = 0.5 if len(np.unique(y_true_bin)) < 2 else roc_auc_score(y_true_bin, y_pred_arr)
        rmse = float(np.sqrt(mean_squared_error(y_true_bin, y_pred_arr)))
        acc = float((y_true_bin == (y_pred_arr >= 0.5).astype(np.int32)).mean())
        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("%s auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (name, auc, acc, rmse))
        return auc, acc, rmse

    def diagnose(self):
        self.net.eval()
        with torch.no_grad():
            return self.net.diagnose()

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.net.state_dict(), filepath)
        print(f"[INFO] ORCDF_prism_cd model saved to {filepath}")

    def load(self, filepath):
        self.net.load_state_dict(torch.load(filepath, map_location="cpu"))
        print(f"[INFO] ORCDF_prism_cd model loaded from {filepath}")
