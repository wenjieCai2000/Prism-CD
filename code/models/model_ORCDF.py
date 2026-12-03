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


class PosLinear(nn.Linear):
    """
    Same monotonic layer style as your KaNCD implementation.
    """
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
# Utilities
# =========================================================
def sparse_dropout(adj: torch.Tensor, keep_prob: float) -> torch.Tensor:
    """
    Sparse edge dropout for a coalesced sparse COO tensor.
    """
    if keep_prob >= 1.0:
        return adj.coalesce()

    adj = adj.coalesce()
    idx = adj.indices()
    val = adj.values()

    if val.numel() == 0:
        return adj

    mask = torch.rand(val.size(0), device=val.device) < keep_prob

    if mask.sum() == 0:
        return adj

    idx = idx[:, mask]
    val = val[mask] / keep_prob

    return torch.sparse_coo_tensor(
        idx,
        val,
        adj.shape,
        device=adj.device,
        dtype=adj.dtype
    ).coalesce()


def cosine_infonce(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.8) -> torch.Tensor:
    """
    Lightweight symmetric InfoNCE used as the SSL term.
    """
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    logits = torch.matmul(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)

    loss_12 = F.cross_entropy(logits, labels)
    loss_21 = F.cross_entropy(logits.t(), labels)

    return 0.5 * (loss_12 + loss_21)


def build_orcdf_graph_from_numpy(response, q_matrix, student_n, exer_n, knowledge_n, device, dtype):
    """
    Build ORCDF-style normalized sparse graphs on the target device.
    """
    def get_csr(r, c, shape):
        if len(r) == 0:
            return sp.csr_matrix(shape, dtype=np.float32)

        values = np.ones_like(r, dtype=np.float32)
        return sp.csr_matrix((values, (r, c)), shape=shape, dtype=np.float32)

    def sp_to_tensor(sp_mat):
        coo = sp_mat.tocoo().astype(np.float32)
        idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        val = torch.from_numpy(coo.data).to(dtype=dtype)

        return torch.sparse_coo_tensor(
            idx,
            val,
            coo.shape,
            dtype=dtype,
            device=device
        ).coalesce()

    def final_graph(se, ek):
        # student-exercise-knowledge tripartite graph
        se_num = student_n + exer_n
        sek_num = se_num + knowledge_n

        r_se, c_se = se.nonzero()
        data_se = se.data.astype(np.float32)

        r_ek, c_ek = np.nonzero(ek)
        data_ek = ek[r_ek, c_ek].astype(np.float32)

        rows = []
        cols = []
        data = []

        # student -> exercise and reverse
        if len(r_se) > 0:
            rows.append(r_se)
            cols.append(c_se + student_n)
            data.append(data_se)

            rows.append(c_se + student_n)
            cols.append(r_se)
            data.append(data_se)

        # exercise -> knowledge and reverse
        if len(r_ek) > 0:
            rows.append(r_ek + student_n)
            cols.append(c_ek + se_num)
            data.append(data_ek)

            rows.append(c_ek + se_num)
            cols.append(r_ek + student_n)
            data.append(data_ek)

        # self-loops
        rows.append(np.arange(sek_num, dtype=np.int64))
        cols.append(np.arange(sek_num, dtype=np.int64))
        data.append(np.ones(sek_num, dtype=np.float32))

        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        data = np.concatenate(data)

        graph = sp.csr_matrix(
            (data, (rows, cols)),
            shape=(sek_num, sek_num),
            dtype=np.float32
        )

        rowsum = np.array(graph.sum(1)).flatten()
        d_inv = np.power(rowsum, -0.5, where=rowsum > 0)
        d_inv[~np.isfinite(d_inv)] = 0.0

        d_mat_inv = sp.diags(d_inv)
        graph = d_mat_inv @ graph @ d_mat_inv

        return sp_to_tensor(graph)

    right = response[response[:, 2] == 1]
    wrong = response[response[:, 2] == 0]

    se_right = (
        get_csr(right[:, 0], right[:, 1], (student_n, exer_n))
        if len(right)
        else sp.csr_matrix((student_n, exer_n), dtype=np.float32)
    )

    se_wrong = (
        get_csr(wrong[:, 0], wrong[:, 1], (student_n, exer_n))
        if len(wrong)
        else sp.csr_matrix((student_n, exer_n), dtype=np.float32)
    )

    se_all = (
        get_csr(response[:, 0], response[:, 1], (student_n, exer_n))
        if len(response)
        else sp.csr_matrix((student_n, exer_n), dtype=np.float32)
    )

    return {
        "response": np.asarray(response, dtype=np.int64),
        "Q_Matrix": np.asarray(q_matrix, dtype=np.float32),
        "right": final_graph(se_right, q_matrix),
        "wrong": final_graph(se_wrong, q_matrix),
        "all": final_graph(se_all, q_matrix),
    }


def build_orcdf_graph_from_dataloader(train_loader, student_n: int, exer_n: int, knowledge_n: int):
    """
    Reconstruct ORCDF-style graph resources directly from your existing DataLoader.
    """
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

    response = (
        np.concatenate(rows, axis=0)
        if rows
        else np.zeros((0, 3), dtype=np.int64)
    )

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
# ORCDF-style extractor
# =========================================================
class ORCDF_Extractor_Lite(nn.Module):
    """
    A compact ORCDF-style extractor adapted to your pipeline.
    """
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

        self.register_buffer(
            "warm_item_mask",
            torch.tensor(warm_item_mask, dtype=torch.float32)
        )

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
        """
        Rebuild a flip graph by randomly flipping a subset of response labels.
        """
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
            [
                self.student_emb.weight,
                self.exercise_emb.weight,
                self.knowledge_emb
            ],
            dim=0,
        )

    def _propagate_once(self, graph: torch.Tensor, all_emb: torch.Tensor) -> torch.Tensor:
        if graph.device != all_emb.device:
            graph = graph.to(all_emb.device)

        return torch.sparse.mm(graph, all_emb)

    def _graph_forward(
        self,
        graph: torch.Tensor,
        use_dropout: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
# KaNCD interaction function in ORCDF style
# =========================================================
class KANCD_IF_Lite(nn.Module):
    """
    Close to ORCDF's inscd/interfunc/kancd.py implementation.
    """
    def __init__(
        self,
        knowledge_num: int,
        latent_dim: int,
        hidden_dims: list,
        dropout: float = 0.5,
        dtype=torch.float32
    ):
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
# Full model
# =========================================================
class ORCDFNet(nn.Module):
    def __init__(
        self,
        knowledge_n,
        exer_n,
        student_n,
        latent_dim=None,
        warm_item_mask=None,
        item_base_mode="normal",
        gcn_layers=3,
        keep_prob=0.9,
        mode="all",
        ssl_temp=0.8,
        ssl_weight=1e-2,
        hidden_dims=None,
        dtype=torch.float32,
        device="cpu",
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128]

        if latent_dim is None:
            latent_dim = knowledge_n

        self.extractor = ORCDF_Extractor_Lite(
            student_num=student_n,
            exercise_num=exer_n,
            knowledge_num=knowledge_n,
            latent_dim=latent_dim,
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
            knowledge_num=knowledge_n,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            dropout=0.5,
            dtype=dtype,
        )

    def set_graph(self, graph_dict):
        self.extractor.get_graph_dict(graph_dict)

    def refresh_flip_graph(self, flip_ratio=0.1):
        self.extractor.get_flip_graph(flip_ratio=flip_ratio)

    def forward(self, stu_id, item_id, q_mask):
        student_ts, diff_ts, disc_ts, knowledge_ts, ssl_loss, diag = self.extractor.extract(
            stu_id,
            item_id
        )

        pred = self.inter_func.compute(
            student_ts=student_ts,
            diff_ts=diff_ts,
            disc_ts=disc_ts,
            knowledge_ts=knowledge_ts,
            q_mask=q_mask,
        )

        return pred, ssl_loss, diag

    def diagnose(self):
        mastery, knowledge = self.extractor.mastery_matrix()
        return self.inter_func.transform(mastery, knowledge)

    def monotonicity(self):
        self.inter_func.monotonicity()


class ORCDF(CDM):
    """
    Adapted ORCDF wrapper for your project.
    """
    def __init__(
        self,
        knowledge_n,
        exer_n,
        student_n,
        log_name,
        best_model,
        latent_dim=None,
        warm_item_mask=None,
        item_base_mode="normal",
        gcn_layers=3,
        keep_prob=0.9,
        mode="all",
        flip_ratio=0.1,
        ssl_temp=0.8,
        ssl_weight=1e-2,
    ):
        super().__init__()

        self.knowledge_n = knowledge_n
        self.exer_n = exer_n
        self.student_n = student_n
        self.log_name = log_name
        self.best_model = best_model
        self.flip_ratio = flip_ratio
        self.item_base_mode = item_base_mode

        self.net = ORCDFNet(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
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

        graph_dict = build_orcdf_graph_from_dataloader(
            train_loader=train_data,
            student_n=self.student_n,
            exer_n=self.exer_n,
            knowledge_n=self.knowledge_n,
        )

        moved = {}

        for k, v in graph_dict.items():
            if torch.is_tensor(v):
                moved[k] = v.coalesce().to(device)
            else:
                moved[k] = v

        self.net.set_graph(moved)
        self._graph_built = True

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
        """
        train_data: 训练集
        test_data: 验证集，主函数里建议传 valid_set
        early_stop: 是否启用早停
        patience: 连续多少轮没有提升后提前停止
        min_delta: 最小提升幅度
        monitor:
            - auc: 越大越好
            - accuracy: 越大越好
            - rmse: 越小越好
        """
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
            self._write_log(
                f"Early stopping enabled: monitor={monitor}, "
                f"patience={patience}, min_delta={min_delta}"
            )

        for epoch_i in range(epoch):
            self.net.train()
            self.net.refresh_flip_graph(flip_ratio=self.flip_ratio)

            epoch_bce, epoch_ssl, epoch_total = [], [], []

            diag_acc = {
                "ssl_loss": [],
                "student_norm": [],
                "exercise_norm": [],
                "knowledge_norm": [],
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

                pred, ssl_loss, diag = self.net(user_id, item_id, knowledge_emb)

                bce_loss = loss_function(pred, y)
                loss = bce_loss + ssl_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                self.net.monotonicity()

                epoch_bce.append(float(bce_loss.detach().cpu().item()))
                epoch_ssl.append(float(ssl_loss.detach().cpu().item()))
                epoch_total.append(float(loss.detach().cpu().item()))

                for k in diag_acc.keys():
                    diag_acc[k].append(float(diag[k].detach().cpu().item()))

            now = time.time()

            bce_m = float(np.mean(epoch_bce)) if epoch_bce else 0.0
            ssl_m = float(np.mean(epoch_ssl)) if epoch_ssl else 0.0
            total_m = float(np.mean(epoch_total)) if epoch_total else 0.0
            diag_mean = {
                k: float(np.mean(v)) if v else 0.0
                for k, v in diag_acc.items()
            }

            msg = (
                f"[Epoch {epoch_i + 1}/{epoch}] "
                f"loss(total={total_m:.6f}, bce={bce_m:.6f}, ssl={ssl_m:.6f}, ssl/bce={ssl_m / (bce_m + 1e-12):.4f}) | "
                f"stu_norm={diag_mean['student_norm']:.4f} exer_norm={diag_mean['exercise_norm']:.4f} "
                f"know_norm={diag_mean['knowledge_norm']:.4f} | "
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

                current_metric = self._get_monitor_value(
                    auc,
                    accuracy,
                    rmse,
                    monitor
                )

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

                pred, _, _ = self.net(user_id, item_id, knowledge_emb)

                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        y_true_bin = (np.array(y_true) >= 0.5).astype(np.int32)
        y_pred_arr = np.array(y_pred, dtype=np.float32)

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

    def diagnose(self):
        self.net.eval()

        with torch.no_grad():
            return self.net.diagnose()

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.net.state_dict(), filepath)
        print(f"[INFO] ORCDF model saved to {filepath}")

    def load(self, filepath):
        self.net.load_state_dict(torch.load(filepath, map_location="cpu"))
        print(f"[INFO] ORCDF model loaded from {filepath}")
