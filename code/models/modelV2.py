import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error
from EduCDM_local import CDM
import time
import os


# =========================================================
# Helpers: alignment + robust dict access (int/str keys)
# =========================================================
def _get_by_id(d, idx):
    """Return d[idx] if key is int or str(int). Return None if missing."""
    if d is None:
        return None
    if idx in d:
        return d[idx]
    sidx = str(idx)
    if sidx in d:
        return d[sidx]
    return None


def dict_to_aligned_array_safe(d, n, name="emb", strict=False):
    """
    Align dict {id: vec} -> array [n, dim]
    Supports key int or str(int).
    Missing -> zeros (unless strict=True).
    Also prints missing/zero_row stats.
    """
    first_vec = None
    for i in range(n):
        v = _get_by_id(d, i)
        if v is not None:
            first_vec = v
            break
    if first_vec is None:
        raise ValueError(f"[ALIGN] {name}: cannot find any valid vector within 0..{n-1}. "
                         f"sample keys={list(d.keys())[:10]}")

    dim = len(first_vec)
    arr = np.zeros((n, dim), dtype=np.float32)
    miss = 0
    for i in range(n):
        v = _get_by_id(d, i)
        if v is None:
            miss += 1
            if strict:
                raise KeyError(f"[ALIGN] {name}: missing id={i}. sample keys={list(d.keys())[:10]}")
            continue
        arr[i] = np.asarray(v, dtype=np.float32)

    zero_row = float((np.abs(arr).sum(axis=1) == 0).mean())
    print(f"[ALIGN] emb dict -> array: n={n}, dim={dim}, missing={miss} ({miss/float(n):.4%}), zero_row={zero_row:.4%}")
    return arr


def build_neighbor_tensor(sim_dict, n, name="neighbors", strict=False):
    """
    sim_dict: {id: [k neighbors]} with int or str keys
    Return LongTensor shape [n, k] in id order (0..n-1)
    Missing -> [i]
    """
    rows = []
    miss = 0
    inferred_k = None

    if sim_dict is not None and len(sim_dict) > 0:
        for v in sim_dict.values():
            if isinstance(v, list) and len(v) > 0:
                inferred_k = len(v)
                break

    for i in range(n):
        neigh = _get_by_id(sim_dict, i)
        if neigh is None:
            miss += 1
            if strict:
                raise KeyError(f"[ALIGN] {name}: missing id={i}. sample keys={list(sim_dict.keys())[:10]}")
            if inferred_k is None:
                neigh = [i]
            else:
                neigh = [i] * inferred_k
        elif not isinstance(neigh, list) or len(neigh) == 0:
            if strict:
                raise ValueError(f"[ALIGN] {name}: invalid neighbor list for id={i}")
            if inferred_k is None:
                neigh = [i]
            else:
                neigh = [i] * inferred_k

        rows.append(neigh)

    t = torch.tensor(rows, dtype=torch.long)
    print(f"[ALIGN] {name}: n={n}, k={t.shape[1]}, missing={miss} ({miss/float(n):.4%})")
    return t


def dict_to_aligned_array(d, n):
    """把 {id: emb} 对齐成 shape=[n, dim] 的数组；缺失用 0 填。"""
    first_val = next(iter(d.values()))
    dim = len(first_val)
    arr = np.zeros((n, dim), dtype=np.float32)
    for k, v in d.items():
        idx = int(k)
        if 0 <= idx < n:
            arr[idx] = np.asarray(v, dtype=np.float32)
    return arr


# =========================================================
# Losses
# =========================================================
def cal_infonce_loss(z1, z2, all_z2, temp=0.5):
    """
    z1: [B, D]
    z2: [B, D]  (positive for each row)
    all_z2: [N, D] (neg pool)
    """
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    all_z2 = F.normalize(all_z2, dim=-1)

    pos = torch.exp((z1 * z2).sum(dim=-1) / temp)
    neg = torch.exp(z1 @ all_z2.t() / temp).sum(dim=-1)

    loss = -torch.log(pos / (neg + 1e-8) + 1e-8).mean()
    return loss


def ssl_con_loss(x, y, temp=0.5):
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    mole = torch.exp(torch.sum(x * y, dim=1) / temp)
    deno = torch.exp(x @ y.t() / temp).sum(dim=1)
    return -torch.log(mole / (deno + 1e-8) + 1e-8).mean()

def cosine_mse_loss(x, y):
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    cos = 1.0 - (x * y).sum(dim=-1)
    mse = F.mse_loss(x, y, reduction="none").mean(dim=-1)
    return (cos + mse).mean()



# =========================================================
# Mask for gen
# =========================================================
class DynamicNodeMask(nn.Module):
    def __init__(self, base_mask_ratio, embedding_size, min_mask_dims=0):
        super().__init__()
        self.base_mask_ratio = float(base_mask_ratio)
        self.embedding_size = int(embedding_size)
        self.min_mask_dims = int(min_mask_dims)
        self.mask_token = nn.Parameter(torch.zeros(1, embedding_size))

    def forward(self, embeds, dynamic_factors):
        B, D = embeds.shape

        if not torch.is_tensor(dynamic_factors):
            dynamic_factors = torch.tensor(dynamic_factors, device=embeds.device, dtype=torch.float32)
        dynamic_factors = dynamic_factors.to(device=embeds.device, dtype=torch.float32).view(B)

        # Per-sample mask ratio: [B]
        mask_ratios = (self.base_mask_ratio * dynamic_factors).clamp(0.0, 1.0)

        if D == 1:
            # Bernoulli mask: vectorized over batch
            do_mask = (torch.rand(B, device=embeds.device) < mask_ratios).float().unsqueeze(1)  # [B,1]
            masked = embeds * (1.0 - do_mask) + self.mask_token * do_mask
        else:
            # Per-sample random k dims to mask
            ks = (mask_ratios * D).long().clamp(min=self.min_mask_dims, max=D)  # [B]
            # Random rank per sample via argsort of uniform noise
            rand_scores = torch.rand(B, D, device=embeds.device)          # [B, D]
            rank = rand_scores.argsort(dim=1).argsort(dim=1)              # [B, D] rank of each dim
            keep = (rank >= ks.unsqueeze(1)).to(embeds.dtype)             # [B, D] 1=keep, 0=mask
            masked = embeds * keep + self.mask_token * (1.0 - keep)

        return masked, []


class PosLinear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)

# =========================================================
# def model
# =========================================================
class NCDNet(nn.Module):
    def __init__(self, knowledge_n, exer_n, student_n):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.stu_dim = self.knowledge_dim
        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1, self.prednet_len2 = 512, 256

        self.student_emb = nn.Embedding(self.emb_num, self.stu_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_difficulty = nn.Embedding(self.exer_n, 1)

        self.prednet_full1 = PosLinear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param)

    def forward(self, stu_id, input_exercise, input_knowledge_point):
        stu_emb = self.student_emb(stu_id)
        stat_emb = torch.sigmoid(stu_emb)
        k_difficulty = torch.sigmoid(self.k_difficulty(input_exercise))
        e_difficulty = torch.sigmoid(self.e_difficulty(input_exercise))

        input_x = input_knowledge_point * (stat_emb - k_difficulty) * e_difficulty
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        output = torch.sigmoid(self.prednet_full3(input_x))
        return output.view(-1)

    def get_embeddings(self):
        return self.student_emb

# =========================================================
# DINA model (adapted from EduCDM GD version)
# Compatible with current NCD-style pipeline:
# input: (user_id, item_id, knowledge_emb, score)
# =========================================================
class STEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        return (input > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        return F.hardtanh(grad_output)


class StraightThroughEstimator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return STEFunction.apply(x)


class DINANet(nn.Module):
    """
    Adapted GD-DINA backbone for your current pipeline.

    Args:
        knowledge_n: number of concepts
        exer_n: number of items
        student_n: number of students
        max_slip: upper bound for slip
        max_guess: upper bound for guess
        ste: whether to use straight-through estimator version
    """
    def __init__(self, knowledge_n, exer_n, student_n, max_slip=0.4, max_guess=0.4, ste=False):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.max_slip = float(max_slip)
        self.max_guess = float(max_guess)
        self.use_ste = bool(ste)

        self.theta = nn.Embedding(self.emb_num, self.knowledge_dim)
        self.guess = nn.Embedding(self.exer_n, 1)
        self.slip = nn.Embedding(self.exer_n, 1)

        # for smooth DINA annealing
        self.step = 0
        self.max_step = 1000

        if self.use_ste:
            self.sign = StraightThroughEstimator()

        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param)

    def forward(self, stu_id, input_exercise, input_knowledge_point):
        """
        stu_id: [B]
        input_exercise: [B]
        input_knowledge_point: [B, K] multi-hot Q-row
        """
        knowledge = (input_knowledge_point > 0.5).float()

        slip = torch.sigmoid(self.slip(input_exercise)).view(-1) * self.max_slip
        guess = torch.sigmoid(self.guess(input_exercise)).view(-1) * self.max_guess

        if self.use_ste:
            # STE version: more faithful to discrete mastery in DINA
            theta = self.sign(self.theta(stu_id))   # [B, K], in {0,1}
            mask_theta = (knowledge == 0).float() + (knowledge == 1).float() * theta
            eta = torch.prod(mask_theta, dim=-1)    # [B]
            pred = torch.pow(1 - slip, eta) * torch.pow(guess, 1 - eta)
            return pred.view(-1)

        # smooth training version from GD-DINA
        theta = self.theta(stu_id)                  # [B, K]
        n = torch.sum(knowledge * (torch.sigmoid(theta) - 0.5), dim=1)

        t = max((np.sin(2 * np.pi * self.step / self.max_step) + 1) / 2 * 100, 1e-6)
        self.step = self.step + 1 if self.step < self.max_step else 0

        logits = torch.stack([n, torch.zeros_like(n)], dim=1) / t
        weights = torch.softmax(logits, dim=-1)    # [B, 2]
        pred = torch.sum(torch.stack([1 - slip, guess], dim=1) * weights, dim=1)
        return pred.view(-1)

    def get_embeddings(self):
        return self.theta


# =========================================================
# con model
# =========================================================
class NCDNet_con(nn.Module):
    def __init__(self, knowledge_n, exer_n, student_n, usr_emb, itm_emb, similar_students, similar_exercises):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.stu_dim = self.knowledge_dim
        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1, self.prednet_len2 = 512, 256

        sim_stu = build_neighbor_tensor(similar_students, student_n, name="similar_students", strict=False)
        sim_exe = build_neighbor_tensor(similar_exercises, exer_n, name="similar_exercises", strict=False)
        self.register_buffer("similar_students", sim_stu)
        self.register_buffer("similar_exercises", sim_exe)

        if isinstance(usr_emb, dict):
            usr_arr = dict_to_aligned_array_safe(usr_emb, student_n, name="usr_emb", strict=False)
        else:
            usr_arr = np.asarray(usr_emb, dtype=np.float32)
            print(f"[ALIGN] usr_emb: array shape={usr_arr.shape} (expect [{student_n}, dim])")

        if isinstance(itm_emb, dict):
            itm_arr = dict_to_aligned_array_safe(itm_emb, exer_n, name="itm_emb", strict=False)
        else:
            itm_arr = np.asarray(itm_emb, dtype=np.float32)
            print(f"[ALIGN] itm_emb: array shape={itm_arr.shape} (expect [{exer_n}, dim])")

        self.register_buffer("usrprf_embeds", torch.tensor(usr_arr, dtype=torch.float32))
        self.register_buffer("itmprf_embeds", torch.tensor(itm_arr, dtype=torch.float32))

        with torch.no_grad():
            u_zero = (self.usrprf_embeds.abs().sum(dim=1) == 0).float().mean().item()
            i_zero = (self.itmprf_embeds.abs().sum(dim=1) == 0).float().mean().item()
            print(f"[ALIGN] zero-row ratio: user={u_zero:.4%}, item={i_zero:.4%}")

        self.student_emb = nn.Embedding(self.emb_num, self.stu_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_difficulty = nn.Embedding(self.exer_n, 1)

        self.prednet_full1 = PosLinear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        self.mlp_stu = nn.Sequential(
            nn.Linear(self.usrprf_embeds.shape[1], (self.usrprf_embeds.shape[1] + self.stu_dim) // 2),
            nn.ReLU(),
            nn.Linear((self.usrprf_embeds.shape[1] + self.stu_dim) // 2, self.stu_dim)
        )
        self.mlp_pro = nn.Sequential(
            nn.Linear(self.itmprf_embeds.shape[1], (self.itmprf_embeds.shape[1] + 2000) // 2),
            nn.ReLU(),
            nn.Linear((self.itmprf_embeds.shape[1] + 2000) // 2, 1 + self.knowledge_dim)
        )

        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param)

    @staticmethod
    def _sim_stats(z1, z2, pool):
        z1n = F.normalize(z1, dim=-1)
        z2n = F.normalize(z2, dim=-1)
        pooln = F.normalize(pool, dim=-1)

        pos_sim = (z1n * z2n).sum(dim=-1).mean()
        neg_sim = (z1n @ pooln.t()).mean()
        return pos_sim, neg_sim

    def forward(self, stu_id, input_exercise, input_knowledge_point):
        stu_emb = self.student_emb(stu_id)
        stat_emb = torch.sigmoid(stu_emb)
        k_difficulty = torch.sigmoid(self.k_difficulty(input_exercise))
        e_difficulty = torch.sigmoid(self.e_difficulty(input_exercise))

        input_x = input_knowledge_point * (stat_emb - k_difficulty) * e_difficulty
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        output = torch.sigmoid(self.prednet_full3(input_x))

        pro_emb = torch.cat((self.e_difficulty(input_exercise), self.k_difficulty(input_exercise)), dim=1)

        usrprf_proj_all = self.mlp_stu(self.usrprf_embeds)
        itmprf_proj_all = self.mlp_pro(self.itmprf_embeds)

        usr_prf = usrprf_proj_all[stu_id]
        itm_prf = itmprf_proj_all[input_exercise]

        simi_user_idx = self.similar_students[stu_id]
        simi_exer_idx = self.similar_exercises[input_exercise]
        simi_user_pool = usrprf_proj_all[simi_user_idx].reshape(-1, self.stu_dim)
        simi_exer_pool = itmprf_proj_all[simi_exer_idx].reshape(-1, 1 + self.knowledge_dim)

        kd_u = cal_infonce_loss(stu_emb, usr_prf, usrprf_proj_all, temp=0.5)
        kd_i = cal_infonce_loss(pro_emb, itm_prf, itmprf_proj_all, temp=0.5)
        kd_loss = kd_u + kd_i

        sim_u = cal_infonce_loss(stu_emb, usr_prf, simi_user_pool, temp=0.5)
        sim_i = cal_infonce_loss(pro_emb, itm_prf, simi_exer_pool, temp=0.5)
        simi_loss = sim_u + sim_i

        aux_total = 0.015 * simi_loss + 0.04 * kd_loss

        kd_pos_u, kd_neg_u = self._sim_stats(stu_emb, usr_prf, usrprf_proj_all)
        kd_pos_i, kd_neg_i = self._sim_stats(pro_emb, itm_prf, itmprf_proj_all)
        sim_pos_u, sim_neg_u = self._sim_stats(stu_emb, usr_prf, simi_user_pool)
        sim_pos_i, sim_neg_i = self._sim_stats(pro_emb, itm_prf, simi_exer_pool)

        diag = {
            "kd_pos_u": kd_pos_u.detach(),
            "kd_neg_u": kd_neg_u.detach(),
            "kd_pos_i": kd_pos_i.detach(),
            "kd_neg_i": kd_neg_i.detach(),
            "sim_pos_u": sim_pos_u.detach(),
            "sim_neg_u": sim_neg_u.detach(),
            "sim_pos_i": sim_pos_i.detach(),
            "sim_neg_i": sim_neg_i.detach(),
        }

        return output.view(-1), aux_total, kd_loss, simi_loss, diag

    def get_embeddings(self):
        return self.student_emb


# =========================================================
# gen model
# =========================================================
class NCDNet_gen(nn.Module):
    def __init__(self, knowledge_n, exer_n, student_n, usr_emb, itm_emb, stu_ratio, exer_ratio):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.stu_dim = self.knowledge_dim
        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1, self.prednet_len2 = 512, 256
        self.mode = 0

        if isinstance(usr_emb, dict):
            usr_arr = dict_to_aligned_array(usr_emb, student_n)
        else:
            usr_arr = np.asarray(usr_emb, dtype=np.float32)

        if isinstance(itm_emb, dict):
            itm_arr = dict_to_aligned_array(itm_emb, exer_n)
        else:
            itm_arr = np.asarray(itm_emb, dtype=np.float32)

        self.register_buffer("usrprf_embeds", torch.tensor(usr_arr, dtype=torch.float32))
        self.register_buffer("itmprf_embeds", torch.tensor(itm_arr, dtype=torch.float32))
        self.register_buffer("stu_ratio", torch.tensor(stu_ratio, dtype=torch.float32))
        self.register_buffer("exer_ratio", torch.tensor(exer_ratio, dtype=torch.float32))

        self.student_emb = nn.Embedding(self.emb_num, self.stu_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_difficulty = nn.Embedding(self.exer_n, 1)

        self.prednet_full1 = PosLinear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        self.masker_stu = DynamicNodeMask(base_mask_ratio=0.05, embedding_size=self.stu_dim, min_mask_dims=1)
        self.masker_pro = DynamicNodeMask(base_mask_ratio=0.05, embedding_size=1, min_mask_dims=0)

        self.mlp_stu = nn.Sequential(
            nn.Linear(self.stu_dim, (self.usrprf_embeds.shape[1] + 20000) // 2),
            nn.ReLU(),
            nn.Linear((self.usrprf_embeds.shape[1] + 20000) // 2, self.usrprf_embeds.shape[1])
        )
        self.mlp_pro = nn.Sequential(
            nn.Linear(1, (self.itmprf_embeds.shape[1] + 10000) // 2),
            nn.ReLU(),
            nn.Linear((self.itmprf_embeds.shape[1] + 10000) // 2, self.itmprf_embeds.shape[1])
        )

        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param)

    def _mask_stu(self, embeds, ratio):
        return self.masker_stu(embeds, ratio)

    def _mask_pro(self, embeds, ratio):
        return self.masker_pro(embeds, ratio)

    def forward(self, stu_id, input_exercise, input_knowledge_point):
        if self.mode == 0:
            stu_emb = self.student_emb(stu_id)
            exer_emb = self.e_difficulty(input_exercise)

            stu_ratio = self.stu_ratio[stu_id]
            exer_ratio = self.exer_ratio[input_exercise]

            masked_stu_emb, _ = self._mask_stu(stu_emb, stu_ratio)
            masked_pro_emb, _ = self._mask_pro(exer_emb, exer_ratio)

            stu_semantic = self.usrprf_embeds[stu_id]
            exer_semantic = self.itmprf_embeds[input_exercise]

            stat_emb = torch.sigmoid(masked_stu_emb)
            e_difficulty = torch.sigmoid(masked_pro_emb)
            k_difficulty = torch.sigmoid(self.k_difficulty(input_exercise))

            input_x = e_difficulty * (stat_emb - k_difficulty) * input_knowledge_point
            input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
            input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
            output = torch.sigmoid(self.prednet_full3(input_x))

            recon_loss = 2.0 * self._reconstruction(masked_stu_emb, masked_pro_emb, stu_semantic, exer_semantic)
            return output.view(-1), recon_loss

        stu_emb = self.student_emb(stu_id)
        stat_emb = torch.sigmoid(stu_emb)
        k_difficulty = torch.sigmoid(self.k_difficulty(input_exercise))
        e_difficulty = torch.sigmoid(self.e_difficulty(input_exercise))

        input_x = input_knowledge_point * (stat_emb - k_difficulty) * e_difficulty
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        output = torch.sigmoid(self.prednet_full3(input_x))
        return output.view(-1)

    def _reconstruction(self, stu_embeds, pro_embeds, stu_semantic, exer_semantic):
        cdm_stu_embeds = self.mlp_stu(stu_embeds)
        cdm_exer_embeds = self.mlp_pro(pro_embeds)
        recon_loss = ssl_con_loss(cdm_stu_embeds, stu_semantic, temp=0.5) + \
                     ssl_con_loss(cdm_exer_embeds, exer_semantic, temp=0.5)
        return recon_loss

    def get_embeddings(self):
        return self.student_emb


# =========================================================
# Wrappers (CDM)
# =========================================================
class NCD_gen(CDM):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model, usr_emb, itm_emb, stu_ratio, exer_ratio):
        super().__init__()
        self.ncdm_net = NCDNet_gen(knowledge_n, exer_n, student_n, usr_emb, itm_emb, stu_ratio, exer_ratio)
        self.log_name = log_name
        self.best_model = best_model

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False,
              early_stop=False, patience=3, min_delta=1e-4, monitor="auc"):
        last_time = time.time()
        best_auc = 0.0
        no_improve = 0
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.train()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.ncdm_net.parameters(), lr=lr)

        for epoch_i in range(epoch):
            epoch_bce, epoch_aux, epoch_total = [], [], []

            for batch_data in tqdm(train_data, "Epoch %s" % epoch_i, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred, recon_loss = self.ncdm_net(user_id, item_id, knowledge_emb)
                bce_loss = loss_function(pred, y)
                loss = bce_loss + recon_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_bce.append(float(bce_loss.detach().mean().cpu().item()))
                epoch_aux.append(float(recon_loss.detach().mean().cpu().item()))
                epoch_total.append(float(loss.detach().mean().cpu().item()))

            now = time.time()
            avg_bce = float(np.mean(epoch_bce)) if epoch_bce else 0.0
            avg_aux = float(np.mean(epoch_aux)) if epoch_aux else 0.0
            avg_total = float(np.mean(epoch_total)) if epoch_total else 0.0
            ratio = avg_aux / (avg_bce + 1e-12)

            msg = (
                f"[Epoch {epoch_i}] train loss: "
                f"total={avg_total:.6f} bce={avg_bce:.6f} recon={avg_aux:.6f} recon/bce={ratio:.4f} "
                f"time cost: {(now - last_time):.2f}s"
            )
            print(msg)
            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(test_data, device=device)
                improved = auc - best_auc >= min_delta
                if improved:
                    best_auc = auc
                    no_improve = 0
                    print("Update best auc!")
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write("Update best auc!\n")
                    self.save(self.best_model)
                else:
                    no_improve += 1

                msg2 = "[Epoch %d] auc: %.6f, accuracy: %.6f, rmse: %.6f" % (epoch_i, auc, accuracy, rmse)
                print(msg2)
                with open(self.log_name, "a", encoding="utf-8") as f:
                    f.write(msg2 + "\n")

                if early_stop and no_improve >= patience:
                    msg_stop = f"[EarlyStop] No improvement for {patience} epochs. Best auc={best_auc:.6f}. Stopping."
                    print(msg_stop)
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write(msg_stop + "\n")
                    break

    def eval(self, test_data, device="cpu", save=False):
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.eval()
        self.ncdm_net.mode = 1

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                pred = self.ncdm_net(user_id, item_id, knowledge_emb)
                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        auc = roc_auc_score(np.array(y_true) >= 0.5, y_pred)
        mse = mean_squared_error(np.array(y_true) >= 0.5, y_pred)
        rmse = float(np.sqrt(mse))

        yb = (np.array(y_true) >= 0.5).astype(np.int32)
        pb = (np.array(y_pred) >= 0.5).astype(np.int32)
        acc = float((yb == pb).mean())

        self.ncdm_net.mode = 0
        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("Test auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (auc, acc, rmse))
        return auc, acc, rmse

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.ncdm_net.state_dict(), filepath)

    def load(self, filepath):
        self.ncdm_net.load_state_dict(torch.load(filepath, map_location="cpu"))

    def get_embeddings(self):
        return self.ncdm_net.get_embeddings()


class NCD_con(CDM):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model, usr_emb, itm_emb, similar_students, similar_exercises):
        super().__init__()
        self.ncdm_net = NCDNet_con(knowledge_n, exer_n, student_n, usr_emb, itm_emb, similar_students, similar_exercises)
        self.log_name = log_name
        self.best_model = best_model

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False):
        last_time = time.time()
        best_auc = 0.0
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.train()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.ncdm_net.parameters(), lr=lr)

        for epoch_i in range(epoch):
            epoch_bce, epoch_kd, epoch_simi, epoch_aux, epoch_total = [], [], [], [], []

            diag_acc = {
                "kd_pos_u": [], "kd_neg_u": [], "kd_pos_i": [], "kd_neg_i": [],
                "sim_pos_u": [], "sim_neg_u": [], "sim_pos_i": [], "sim_neg_i": [],
            }

            for batch_data in tqdm(train_data, "Epoch %s" % epoch_i, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred, aux_total, kd_loss, simi_loss, diag = self.ncdm_net(user_id, item_id, knowledge_emb)

                bce_loss = loss_function(pred, y)
                loss = bce_loss + aux_total

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_bce.append(float(bce_loss.detach().mean().cpu().item()))
                epoch_kd.append(float(kd_loss.detach().mean().cpu().item()))
                epoch_simi.append(float(simi_loss.detach().mean().cpu().item()))
                epoch_aux.append(float(aux_total.detach().mean().cpu().item()))
                epoch_total.append(float(loss.detach().mean().cpu().item()))

                for k in diag_acc.keys():
                    diag_acc[k].append(float(diag[k].cpu().item()))

            def _grad_norm(p):
                if p is None:
                    return 0.0
                if p.grad is None:
                    return 0.0
                return float(p.grad.detach().data.norm(2).cpu().item())

            g_stu_emb = _grad_norm(self.ncdm_net.student_emb.weight)
            g_kdiff = _grad_norm(self.ncdm_net.k_difficulty.weight)
            g_ediff = _grad_norm(self.ncdm_net.e_difficulty.weight)

            g_mlp_stu0 = 0.0
            for m in self.ncdm_net.mlp_stu:
                if isinstance(m, nn.Linear):
                    g_mlp_stu0 = _grad_norm(m.weight)
                    break

            g_mlp_pro0 = 0.0
            for m in self.ncdm_net.mlp_pro:
                if isinstance(m, nn.Linear):
                    g_mlp_pro0 = _grad_norm(m.weight)
                    break

            now = time.time()
            bce_m = float(np.mean(epoch_bce)) if epoch_bce else 0.0
            kd_m = float(np.mean(epoch_kd)) if epoch_kd else 0.0
            simi_m = float(np.mean(epoch_simi)) if epoch_simi else 0.0
            aux_m = float(np.mean(epoch_aux)) if epoch_aux else 0.0
            total_m = float(np.mean(epoch_total)) if epoch_total else 0.0
            aux_over_bce = aux_m / (bce_m + 1e-12)

            kd_part = 0.04 * kd_m
            simi_part = 0.015 * simi_m
            kd_share = kd_part / (aux_m + 1e-12)
            simi_share = simi_part / (aux_m + 1e-12)

            diag_mean = {k: (float(np.mean(v)) if v else 0.0) for k, v in diag_acc.items()}

            msg = (
                f"[Epoch {epoch_i}] "
                f"loss(total={total_m:.6f}) bce={bce_m:.6f} aux={aux_m:.6f} aux/bce={aux_over_bce:.4f} | "
                f"kd={kd_m:.6f} (0.04*kd={kd_part:.6f}, share={kd_share:.3f}) "
                f"simi={simi_m:.6f} (0.015*simi={simi_part:.6f}, share={simi_share:.3f}) | "
                f"diag(kd_u pos={diag_mean['kd_pos_u']:.4f} neg={diag_mean['kd_neg_u']:.4f}, "
                f"kd_i pos={diag_mean['kd_pos_i']:.4f} neg={diag_mean['kd_neg_i']:.4f}; "
                f"simi_u pos={diag_mean['sim_pos_u']:.4f} neg={diag_mean['sim_neg_u']:.4f}, "
                f"simi_i pos={diag_mean['sim_pos_i']:.4f} neg={diag_mean['sim_neg_i']:.4f}) | "
                f"grad(stu_emb={g_stu_emb:.3e}, kdiff={g_kdiff:.3e}, ediff={g_ediff:.3e}, "
                f"mlp_stu0={g_mlp_stu0:.3e}, mlp_pro0={g_mlp_pro0:.3e}) "
                f"time={now - last_time:.2f}s"
            )
            print(msg)
            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(test_data, device=device)
                if auc > best_auc:
                    best_auc = auc
                    print("Update best auc!")
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write("Update best auc!\n")
                    self.save(self.best_model)

                msg2 = "[Epoch %d] auc: %.6f, accuracy: %.6f, rmse: %.6f" % (epoch_i, auc, accuracy, rmse)
                print(msg2)
                with open(self.log_name, "a", encoding="utf-8") as f:
                    f.write(msg2 + "\n")

    def eval(self, test_data, device="cpu", save=False):
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                out = self.ncdm_net(user_id, item_id, knowledge_emb)
                pred = out[0] if isinstance(out, (tuple, list)) else out

                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        auc = roc_auc_score(np.array(y_true) >= 0.5, y_pred)
        mse = mean_squared_error(np.array(y_true) >= 0.5, y_pred)
        rmse = float(np.sqrt(mse))

        yb = (np.array(y_true) >= 0.5).astype(np.int32)
        pb = (np.array(y_pred) >= 0.5).astype(np.int32)
        acc = float((yb == pb).mean())

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("Test auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (auc, acc, rmse))
        return auc, acc, rmse

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.ncdm_net.state_dict(), filepath)

    def load(self, filepath):
        self.ncdm_net.load_state_dict(torch.load(filepath, map_location="cpu"))

    def get_embeddings(self):
        return self.ncdm_net.get_embeddings()


class NCD(CDM):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model):
        super().__init__()
        self.ncdm_net = NCDNet(knowledge_n, exer_n, student_n)
        self.log_name = log_name
        self.best_model = best_model

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False):
        last_time = time.time()
        best_auc = 0.0
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.train()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.ncdm_net.parameters(), lr=lr)

        for epoch_i in range(epoch):
            epoch_losses = []
            for batch_data in tqdm(train_data, "Epoch %s" % epoch_i, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred = self.ncdm_net(user_id, item_id, knowledge_emb)
                loss = loss_function(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu().item()))

            now = time.time()
            msg = f"[Epoch {epoch_i}] average loss on train: {np.mean(epoch_losses):1.6f} time cost: {(now - last_time):.6f}"
            print(msg)
            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(test_data, device=device)
                if auc > best_auc:
                    best_auc = auc
                    print("Update best auc!")
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write("Update best auc!\n")
                    self.save(self.best_model)
                msg2 = "[Epoch %d] auc: %.6f, accuracy: %.6f, rmse: %.6f" % (epoch_i, auc, accuracy, rmse)
                print(msg2)
                with open(self.log_name, "a", encoding="utf-8") as f:
                    f.write(msg2 + "\n")

    def eval(self, test_data, device="cpu", save=False):
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                pred = self.ncdm_net(user_id, item_id, knowledge_emb)
                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        auc = roc_auc_score(np.array(y_true) >= 0.5, y_pred)
        mse = mean_squared_error(np.array(y_true) >= 0.5, y_pred)
        rmse = float(np.sqrt(mse))

        yb = (np.array(y_true) >= 0.5).astype(np.int32)
        pb = (np.array(y_pred) >= 0.5).astype(np.int32)
        acc = float((yb == pb).mean())

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("Test auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (auc, acc, rmse))
        return auc, acc, rmse

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.ncdm_net.state_dict(), filepath)
        print(f"[INFO] Model saved to {filepath}")

    def load(self, filepath):
        self.ncdm_net.load_state_dict(torch.load(filepath, map_location="cpu"))

    def get_embeddings(self):
        return self.ncdm_net.get_embeddings()

class DINA(CDM):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model,
                 ste=False, max_slip=0.4, max_guess=0.4):
        super().__init__()
        self.dina_net = DINANet(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
            max_slip=max_slip,
            max_guess=max_guess,
            ste=ste
        )
        self.log_name = log_name
        self.best_model = best_model
        self.ste = ste

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False):
        last_time = time.time()
        best_auc = 0.0
        self.dina_net = self.dina_net.to(device)
        self.dina_net.train()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.dina_net.parameters(), lr=lr)

        for epoch_i in range(epoch):
            epoch_losses = []

            for batch_data in tqdm(train_data, "Epoch %s" % epoch_i, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred = self.dina_net(user_id, item_id, knowledge_emb)
                loss = loss_function(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_losses.append(float(loss.detach().cpu().item()))

            now = time.time()
            msg = f"[Epoch {epoch_i}] average loss on train: {np.mean(epoch_losses):1.6f} time cost: {(now - last_time):.6f}"
            print(msg)
            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(test_data, device=device)
                if auc > best_auc:
                    best_auc = auc
                    print("Update best auc!")
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write("Update best auc!\n")
                    self.save(self.best_model)

                msg2 = "[Epoch %d] auc: %.6f, accuracy: %.6f, rmse: %.6f" % (epoch_i, auc, accuracy, rmse)
                print(msg2)
                with open(self.log_name, "a", encoding="utf-8") as f:
                    f.write(msg2 + "\n")

    def eval(self, test_data, device="cpu", save=False):
        self.dina_net = self.dina_net.to(device)
        self.dina_net.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                pred = self.dina_net(user_id, item_id, knowledge_emb)
                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        auc = roc_auc_score(np.array(y_true) >= 0.5, y_pred)
        mse = mean_squared_error(np.array(y_true) >= 0.5, y_pred)
        rmse = float(np.sqrt(mse))

        yb = (np.array(y_true) >= 0.5).astype(np.int32)
        pb = (np.array(y_pred) >= 0.5).astype(np.int32)
        acc = float((yb == pb).mean())

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("Test auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (auc, acc, rmse))
        return auc, acc, rmse

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.dina_net.state_dict(), filepath)
        print(f"[INFO] DINA model saved to {filepath}")

    def load(self, filepath):
        self.dina_net.load_state_dict(torch.load(filepath, map_location="cpu"))

    def get_embeddings(self):
        return self.dina_net.get_embeddings()

# =========================================================
# sem model
# =========================================================
class StudentSemanticEncoder(nn.Module):
    def __init__(self, stu_sem_dim, knowledge_dim, sem_hidden=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(stu_sem_dim, sem_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(sem_hidden, sem_hidden),
            nn.ReLU()
        )
        self.to_stat = nn.Linear(sem_hidden, knowledge_dim)

    def forward(self, x):
        h = self.backbone(x)
        delta_stat = self.to_stat(h)
        return h, delta_stat


class ItemSemanticEncoder(nn.Module):
    def __init__(self, item_sem_dim, knowledge_dim, sem_hidden=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(item_sem_dim, sem_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(sem_hidden, sem_hidden),
            nn.ReLU()
        )
        self.to_kdiff = nn.Linear(sem_hidden, knowledge_dim)
        self.to_disc = nn.Linear(sem_hidden, 1)

    def forward(self, x):
        h = self.backbone(x)
        delta_kdiff = self.to_kdiff(h)
        delta_disc = self.to_disc(h)
        return h, delta_kdiff, delta_disc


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
        self.to_ediff = nn.Linear(sem_hidden, 1)
        self.to_gap_score = nn.Sequential(
            nn.Linear(sem_hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        h = self.backbone(x)
        delta_ediff = self.to_ediff(h)
        gap_score = self.to_gap_score(h).view(-1)
        return h, delta_ediff, gap_score


class NCDNet_sem(nn.Module):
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
        sem_hidden=128
    ):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1, self.prednet_len2 = 512, 256

        # semantic buffers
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

        # base CDM params
        self.student_emb = nn.Embedding(self.emb_num, self.knowledge_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_difficulty = nn.Embedding(self.exer_n, 1)

        # semantic encoders
        self.student_sem_encoder = StudentSemanticEncoder(
            stu_sem_dim=self.student_semantics.shape[1],
            knowledge_dim=self.knowledge_dim,
            sem_hidden=sem_hidden
        )
        self.item_sem_encoder = ItemSemanticEncoder(
            item_sem_dim=self.item_semantics.shape[1],
            knowledge_dim=self.knowledge_dim,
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

        # fuse scales
        self.alpha_s = nn.Parameter(torch.tensor(0.5))
        self.alpha_q = nn.Parameter(torch.tensor(0.5))
        self.alpha_item_disc = nn.Parameter(torch.tensor(0.3))
        self.alpha_gap_disc = nn.Parameter(torch.tensor(0.7))

        # prediction net
        self.prednet_full1 = PosLinear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        # alignment heads
        self.student_node_proj = nn.Linear(self.knowledge_dim, sem_hidden)
        self.item_node_proj = nn.Linear(self.knowledge_dim + 1, sem_hidden)

        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

    def build_pair_gap(self, stu_id, item_id):
        stu_kc = self.student_kc_mastery[stu_id]          # [B, Ks]
        item_req = self.item_kc_requirements[item_id]     # [B, Ks]

        # 只在题目真正涉及的 KC 上计算 gap
        req_mask = (item_req > 0).float()                 # [B, Ks]
        kc_gap = F.relu(item_req - stu_kc)                # [B, Ks]

        kc_gap_score = (kc_gap * req_mask).sum(dim=-1) / (req_mask.sum(dim=-1) + 1e-8)

        stu_reason = self.student_reasoning[stu_id]
        item_reason = self.item_reasoning[item_id]
        reason_gap = F.relu(item_reason - stu_reason)
        reason_gap_score = reason_gap.mean(dim=-1)

        stu_error = self.student_error[stu_id]
        item_error = self.item_error[item_id]
        error_gap = torch.abs(item_error - stu_error)
        error_gap_score = error_gap.mean(dim=-1)

        stu_traits = self.student_traits[stu_id]
        trait_score = stu_traits.mean(dim=-1)

        stu_steps = self.student_steps[stu_id]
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

        # ====== 新增：标准化（VERY IMPORTANT）======
        gap_target = (gap_target_raw - gap_target_raw.mean()) / (gap_target_raw.std() + 1e-6)

        return gap_feat, gap_target, {
            "kc_gap_mean": kc_gap_score.detach(),
            "reason_gap_mean": reason_gap_score.detach(),
            "error_gap_mean": error_gap_score.detach(),
            "step_gap_mean": step_gap_score.detach(),
        }


    def forward(self, stu_id, input_exercise, input_knowledge_point):
        # base embeddings
        stu_base = self.student_emb(stu_id)
        item_base = self.k_difficulty(input_exercise)
        disc_base = self.e_difficulty(input_exercise)

        # semantic inputs
        stu_sem_vec = self.student_semantics[stu_id]
        item_sem_vec = self.item_semantics[input_exercise]

        # semantic encodings
        stu_sem_latent, delta_stat = self.student_sem_encoder(stu_sem_vec)
        item_sem_latent, delta_kdiff, delta_disc_item = self.item_sem_encoder(item_sem_vec)

        # pair gap
        gap_feat, gap_target, gap_parts = self.build_pair_gap(stu_id, input_exercise)
        gap_latent, delta_disc_gap, gap_score_pred = self.pair_gap_encoder(gap_feat)

        # semantic-conditioned parameters
        stat_emb = torch.sigmoid(stu_base + self.alpha_s * delta_stat)
        k_difficulty = torch.sigmoid(item_base + self.alpha_q * delta_kdiff)
        e_difficulty = torch.sigmoid(
            disc_base + self.alpha_item_disc * delta_disc_item + self.alpha_gap_disc * delta_disc_gap
        )

        # predict
        input_x = input_knowledge_point * (stat_emb - k_difficulty) * e_difficulty
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        output = torch.sigmoid(self.prednet_full3(input_x)).view(-1)

        # semantic losses
        stu_node_repr = self.student_node_proj(stu_base)
        item_node_repr = self.item_node_proj(torch.cat([item_base, disc_base], dim=-1))

        node_loss = cosine_mse_loss(stu_node_repr, stu_sem_latent.detach()) + \
                    cosine_mse_loss(item_node_repr, item_sem_latent.detach())

        pair_loss = F.mse_loss(gap_score_pred, gap_target.detach())

        aux_total = 0.05 * node_loss + 0.10 * pair_loss

        diag = {
            "node_loss": node_loss.detach(),
            "pair_loss": pair_loss.detach(),
            "gap_pred_mean": gap_score_pred.mean().detach(),
            "gap_tgt_mean": gap_target.mean().detach(),
            "kc_gap_mean": gap_parts["kc_gap_mean"].mean().detach(),
            "reason_gap_mean": gap_parts["reason_gap_mean"].mean().detach(),
            "error_gap_mean": gap_parts["error_gap_mean"].mean().detach(),
            "step_gap_mean": gap_parts["step_gap_mean"].mean().detach(),
        }

        return output, aux_total, node_loss, pair_loss, diag

    def get_embeddings(self):
        return self.student_emb


class NCD_sem(CDM):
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
        item_steps
    ):
        super().__init__()
        self.ncdm_net = NCDNet_sem(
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
        )
        self.log_name = log_name
        self.best_model = best_model

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False):
        last_time = time.time()
        best_auc = 0.0
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.train()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.ncdm_net.parameters(), lr=lr)

        for epoch_i in range(epoch):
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
            }

            for batch_data in tqdm(train_data, "Epoch %s" % epoch_i, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred, aux_total, node_loss, pair_loss, diag = self.ncdm_net(user_id, item_id, knowledge_emb)
                bce_loss = loss_function(pred, y)
                loss = bce_loss + aux_total

                optimizer.zero_grad()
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
            diag_mean = {k: (float(np.mean(v)) if v else 0.0) for k, v in diag_acc.items()}

            msg = (
                f"[Epoch {epoch_i}] "
                f"loss(total={total_m:.6f}, bce={bce_m:.6f}, aux={aux_m:.6f}, aux/bce={aux_m/(bce_m+1e-12):.4f}) | "
                f"node={diag_mean['node_loss']:.6f} pair={diag_mean['pair_loss']:.6f} | "
                f"gap(pred={diag_mean['gap_pred_mean']:.4f}, tgt={diag_mean['gap_tgt_mean']:.4f}) | "
                f"kc_gap={diag_mean['kc_gap_mean']:.4f} reason_gap={diag_mean['reason_gap_mean']:.4f} "
                f"error_gap={diag_mean['error_gap_mean']:.4f} step_gap={diag_mean['step_gap_mean']:.4f} | "
                f"time={now - last_time:.2f}s"
            )
            print(msg)
            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(test_data, device=device)
                if auc > best_auc:
                    best_auc = auc
                    print("Update best auc!")
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write("Update best auc!\n")
                    self.save(self.best_model)

                msg2 = "[Epoch %d] auc: %.6f, accuracy: %.6f, rmse: %.6f" % (epoch_i, auc, accuracy, rmse)
                print(msg2)
                with open(self.log_name, "a", encoding="utf-8") as f:
                    f.write(msg2 + "\n")

    def eval(self, test_data, device="cpu", save=False):
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                out = self.ncdm_net(user_id, item_id, knowledge_emb)
                pred = out[0] if isinstance(out, (tuple, list)) else out

                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        auc = roc_auc_score(np.array(y_true) >= 0.5, y_pred)
        mse = mean_squared_error(np.array(y_true) >= 0.5, y_pred)
        rmse = float(np.sqrt(mse))

        yb = (np.array(y_true) >= 0.5).astype(np.int32)
        pb = (np.array(y_pred) >= 0.5).astype(np.int32)
        acc = float((yb == pb).mean())

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("Test auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (auc, acc, rmse))
        return auc, acc, rmse

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.ncdm_net.state_dict(), filepath)

    def load(self, filepath):
        self.ncdm_net.load_state_dict(torch.load(filepath, map_location="cpu"))

    def get_embeddings(self):
        return self.ncdm_net.get_embeddings()






