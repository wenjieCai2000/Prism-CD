#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Faithful reimplementation of DMC-CDM (AAAI 2025).
Source: https://github.com/ghzha0/DMC-CDM  (internally named inv_cog)

Key faithfulness points vs. our prior version:
  - x0 = user embedding (2H dim from SPE), NOT KC mastery states
  - Predictor: sigmoid(MLP(user_emb - item_emb)), NOT NCD head
  - Phase 2: SPE encoders (ce, se, adapter, cross_att_1, cross_att_2) are FROZEN
  - k*B batch expansion: each target paired with each neighbor separately
  - LRecon on both tgt and ctx sequences
  - noise_steps=5, p_steps=2, k=5  (from original model_config.yaml)

CDM adaptations:
  - Flat DataLoader → per-student sequences built once from train set
  - FAISS → PyTorch cosine k-NN (for portability)
  - Eval: precompute consolidated embeddings via k-path diffusion, then predict
"""

import math
import os
import time
import pickle
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error

from EduCDM_local import CDM


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class CrossAttentionBlock(nn.Module):
    """MHA(batch_first) + Add&Norm + FFN + Add&Norm  (cross_attention.py)."""
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn  = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn   = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim), nn.Dropout(dropout),
        )

    def forward(self, query, kv, key_padding_mask=None):
        out, _ = self.attn(query, kv, kv, key_padding_mask=key_padding_mask)
        x = self.norm1(query + out)
        return self.norm2(x + self.ffn(x))


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding + 2-layer MLP."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim),
        )

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        x = t.float().unsqueeze(1) * f.unsqueeze(0)
        return self.mlp(torch.cat([x.sin(), x.cos()], dim=-1))


# ─────────────────────────────────────────────────────────────────────────────
# InvCog  (faithful to inv_cog.py)
# ─────────────────────────────────────────────────────────────────────────────

class InvCog(nn.Module):
    """
    Single-perspective Extractor (SPE) + MPC denoiser + predictor.

    Named attributes match original freeze-list:
      ce            – collaborative item embeddings
      se            – frozen BGE-M3 item embeddings
      adapter       – MLP projecting se-dim → H
      cross_att_1   – collab queries semantic (SPE)
      cross_att_2   – semantic queries collab (SPE)
      denoiser_*    – MPC cross-attention denoiser (trainable in Phase 2)
      predictor     – MLP(user_emb - item_emb) → scalar
    """

    def __init__(self, item_num, sem_emb_matrix, ce_embed_size=512, num_heads=4, dropout=0.1):
        super().__init__()
        H       = ce_embed_size
        sem_dim = sem_emb_matrix.shape[1]
        self.item_num = item_num  # padding index (= exer_n)
        self.H        = H

        # ── collaborative extractor (frozen in Phase 2 as 'ce.*') ────────────
        self.ce = nn.Embedding(item_num + 1, H, padding_idx=item_num)

        # ── semantic extractor: frozen BGE-M3 + trainable adapter ────────────
        # ('se.*' frozen, 'adapter.*' frozen in Phase 2)
        sem_pad = torch.cat([sem_emb_matrix.float(), torch.zeros(1, sem_dim)], dim=0)
        self.se      = nn.Embedding.from_pretrained(sem_pad, freeze=True, padding_idx=item_num)
        self.adapter = nn.Sequential(nn.Linear(sem_dim, H), nn.LayerNorm(H))

        # ── answer embedding: 0=pad, 1=correct, 2=incorrect ──────────────────
        self.ans_emb = nn.Embedding(3, H, padding_idx=0)

        # ── SPE cross-attention fusion (frozen in Phase 2) ───────────────────
        self.cross_att_1 = CrossAttentionBlock(H, num_heads, dropout)  # collab→sem
        self.cross_att_2 = CrossAttentionBlock(H, num_heads, dropout)  # sem→collab

        # ── MPC denoiser (trainable in Phase 2) ──────────────────────────────
        self.denoiser_cross_att = CrossAttentionBlock(2 * H, num_heads, dropout)
        self.time_embedder      = TimestepEmbedder(2 * H)
        self.denoise_out        = nn.Sequential(
            nn.Linear(4 * H, 2 * H), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * H, 2 * H),
        )

        # ── predictor (trainable in Phase 2 via LRecon) ──────────────────────
        self.predictor = nn.Sequential(
            nn.Linear(2 * H, 2 * H), nn.LeakyReLU(0.1), nn.Dropout(dropout),
            nn.Linear(2 * H, 2 * H), nn.LeakyReLU(0.1),
            nn.Linear(2 * H, 1),
        )

    # ── item embedding (no answer info; used for prediction & LRecon) ────────
    def _get_item_embedding(self, item_ids):
        """(...) → (..., 2H). Works for both 1-D and 2-D item_ids."""
        collab = self.ce(item_ids)
        sem    = self.adapter(self.se(item_ids).float())
        return torch.cat([collab, sem], dim=-1)

    # ── SPE: cross-attention fused sequence encoding ──────────────────────────
    def log2feats(self, item_ids, answers):
        """
        item_ids : (B, N) int64
        answers  : (B, N) int64  {0=pad, 1=correct, 2=incorrect}
        Returns  : (B, N, 2H)
        """
        collab = self.ce(item_ids)
        sem    = self.adapter(self.se(item_ids).float())
        ans    = self.ans_emb(answers.clamp(0, 2))
        collab = collab + ans
        sem    = sem    + ans
        pad    = (item_ids == self.item_num)            # (B, N) True=pad
        collab_r = self.cross_att_1(collab, sem,    pad)
        sem_r    = self.cross_att_2(sem,    collab, pad)
        return torch.cat([collab_r, sem_r], dim=-1)     # (B, N, 2H)

    def get_user_embedding(self, item_ids, answers):
        """Masked mean-pool of log2feats. Returns (B, 2H)."""
        feats = self.log2feats(item_ids, answers)
        mask  = (item_ids != self.item_num).float().unsqueeze(-1)   # (B, N, 1)
        return (feats * mask).sum(1) / mask.sum(1).clamp(min=1)

    # ── MPC denoiser ──────────────────────────────────────────────────────────
    def forward(self, x_t, t, ctx_item_ids, ctx_answers, cfg_mask=None):
        """
        x_t          : (B, 2H) noisy user embedding
        t            : (B,)    int64 timestep
        cfg_mask     : (B,)    bool, True → zero context (CFG dropout)
        Returns (B, 2H) predicted x0.
        """
        ctx_feats = self.log2feats(ctx_item_ids, ctx_answers)       # (B, N, 2H)
        if cfg_mask is not None and cfg_mask.any():
            ctx_feats = ctx_feats * (~cfg_mask).float().view(-1, 1, 1)
        ctx_pad = (ctx_item_ids == self.item_num)
        refined = self.denoiser_cross_att(
            x_t.unsqueeze(1), ctx_feats, ctx_pad
        ).squeeze(1)                                                 # (B, 2H)
        t_emb   = self.time_embedder(t)                             # (B, 2H)
        return self.denoise_out(torch.cat([refined, t_emb], dim=-1))

    # ── loss functions ────────────────────────────────────────────────────────
    def compute_encoder_loss(self, item_ids, answers):
        """Phase 1: in-sequence BCE (same sequence for encode & predict)."""
        user_emb  = self.get_user_embedding(item_ids, answers)           # (B, 2H)
        item_embs = self._get_item_embedding(item_ids)                   # (B, N, 2H)
        logits    = self.predictor(user_emb.unsqueeze(1) - item_embs).squeeze(-1)
        mask      = (answers != 0) & (item_ids != self.item_num)
        if not mask.any():
            return torch.tensor(0.0, device=item_ids.device)
        return F.binary_cross_entropy(torch.sigmoid(logits[mask]),
                                      (answers[mask] == 1).float())

    def compute_reconstruction_loss(self, x_pred, item_ids, answers):
        """LRecon: BCE using consolidated embedding x_pred."""
        item_embs = self._get_item_embedding(item_ids)
        logits    = self.predictor(x_pred.unsqueeze(1) - item_embs).squeeze(-1)
        mask      = (answers != 0) & (item_ids != self.item_num)
        if not mask.any():
            return torch.tensor(0.0, device=x_pred.device)
        return F.binary_cross_entropy(torch.sigmoid(logits[mask]),
                                      (answers[mask] == 1).float())


# ─────────────────────────────────────────────────────────────────────────────
# Gaussian Diffusion  (denoising_diffusion_pytorch.py, START_X param.)
# ─────────────────────────────────────────────────────────────────────────────

class GaussianDiffusion(nn.Module):
    """
    Linear noise schedule: betas = linspace(noise_min, noise_max, steps).
    Original config: noise_min=0.0005, noise_max=0.005, steps=5, p_steps=2.
    The denoiser (self.model) IS InvCog (same object reference).
    """

    def __init__(
        self,
        model,
        noise_min=0.0005,
        noise_max=0.005,
        steps=5,
        p_steps=2,
        cfg_prob=0.1,
    ):
        super().__init__()
        self.model   = model
        self.steps   = steps
        self.p_steps = p_steps
        self.cfg_prob = cfg_prob

        betas   = torch.linspace(noise_min, noise_max, steps)
        alphas  = 1.0 - betas
        ac      = torch.cumprod(alphas, 0)
        ac_prev = torch.cat([torch.ones(1), ac[:-1]])

        self.register_buffer("betas",               betas)
        self.register_buffer("sqrt_ac",             ac.sqrt())
        self.register_buffer("sqrt_one_minus_ac",   (1.0 - ac).sqrt())
        self.register_buffer("post_log_var",
                             (betas * (1 - ac_prev) / (1 - ac)).clamp(min=1e-20).log())
        self.register_buffer("post_coef1",          betas * ac_prev.sqrt() / (1 - ac))
        self.register_buffer("post_coef2",          (1 - ac_prev) * alphas.sqrt() / (1 - ac))

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        return self.sqrt_ac[t].view(-1, 1) * x0 + self.sqrt_one_minus_ac[t].view(-1, 1) * noise

    def train_losses(self, inp):
        """
        inp keys: tgt_item_ids, tgt_answers, ctx_item_ids, ctx_answers  — all (k*B, N).
        Returns dict with 'loss' (LDiff scalar) and 'model_output' (k*B, 2H).
        """
        B  = inp['tgt_item_ids'].shape[0]
        x0 = self.model.get_user_embedding(inp['tgt_item_ids'], inp['tgt_answers'])
        t  = torch.randint(0, self.steps, (B,), device=x0.device)
        xt = self.q_sample(x0, t)
        cfg = (torch.rand(B, device=x0.device) < self.cfg_prob) if self.cfg_prob > 0 else None
        x_pred = self.model(xt, t, inp['ctx_item_ids'], inp['ctx_answers'], cfg)
        return {'loss': F.mse_loss(x_pred, x0), 'model_output': x_pred}

    def _step(self, x, t_int, ctx_ii, ctx_ans):
        B = x.shape[0]
        t = torch.full((B,), t_int, device=x.device, dtype=torch.long)
        x0 = self.model(x, t, ctx_ii, ctx_ans)
        if t_int == 0:
            return x0
        mean = self.post_coef1[t_int] * x0 + self.post_coef2[t_int] * x
        return mean + (0.5 * self.post_log_var[t_int]).exp() * torch.randn_like(x)

    @torch.no_grad()
    def p_sample(self, inp, p_steps=None):
        """Reverse diffusion. Returns (k*B, 2H) consolidated user embeddings."""
        if p_steps is None:
            p_steps = self.p_steps
        ctx_ii, ctx_ans = inp['ctx_item_ids'], inp['ctx_answers']
        B = ctx_ii.shape[0]

        # Start from target SPE embedding + noise (t_max)
        x     = self.model.get_user_embedding(inp['tgt_item_ids'], inp['tgt_answers'])
        t_max = self.steps - 1
        x     = self.q_sample(x, torch.full((B,), t_max, device=x.device, dtype=torch.long))

        t_seq = torch.linspace(t_max, 0, p_steps + 1, dtype=torch.long, device=x.device)
        for i in range(p_steps):
            x = self._step(x, t_seq[i].item(), ctx_ii, ctx_ans)
        return x  # (k*B, 2H)


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

class SequenceDataset(torch.utils.data.Dataset):
    """Per-student sequence dataset. Yields (student_idx, item_ids, answers)."""
    def __init__(self, item_seqs, ans_seqs):
        self.item_seqs = item_seqs   # (N, L) int64 tensor
        self.ans_seqs  = ans_seqs    # (N, L) int64 tensor

    def __len__(self):
        return self.item_seqs.shape[0]

    def __getitem__(self, idx):
        return idx, self.item_seqs[idx], self.ans_seqs[idx]


def cosine_knn(embs, k, device, chunk=512):
    """
    Pure-PyTorch cosine k-NN (INCLUDES self as first neighbor, like original FAISS search).
    Original run.py asserts I[:,0] == self, meaning self is always the 0th neighbor.
    Returns (N, k) indices, (N, k) cosine similarities.
    """
    N    = embs.shape[0]
    norm = F.normalize(embs, dim=-1)
    idx  = torch.zeros(N, k, dtype=torch.long)
    dist = torch.zeros(N, k)
    norm_gpu = norm.to(device)
    for s in range(0, N, chunk):
        e      = min(s + chunk, N)
        q      = norm_gpu[s:e]
        sim    = q @ norm_gpu.t()   # (C, N)  — self-sim = 1.0, appears at rank 0
        tv, ti = sim.topk(k, dim=-1)
        idx[s:e]  = ti.cpu()
        dist[s:e] = tv.cpu()
    return idx, dist


# ─────────────────────────────────────────────────────────────────────────────
# DMC_CDM  — CDM interface wrapper
# ─────────────────────────────────────────────────────────────────────────────

class DMC_CDM(CDM):
    """
    DMC-CDM cognitive diagnosis model.

    Parameters
    ----------
    knowledge_n, exer_n, student_n : dataset dimensions (knowledge_n unused internally)
    log_name, best_model            : logging and checkpoint paths
    item_emb_path                   : path to item_emb_bge.pkl  (exer_n, 1024) float32
    item2kc                         : unused (kept for API compatibility)
    ce_embed_size                   : H (default 512; user embedding dim = 2H)
    num_heads                       : attention heads (default 4)
    dropout                         : dropout (default 0.1)
    max_seq_len                     : truncation length for student sequences (default 200)
    k_neighbors                     : k for k-NN (default 5, from original config)
    noise_min/max                   : beta schedule bounds (default 0.0005 / 0.005)
    noise_steps                     : total diffusion steps (default 5)
    p_steps                         : reverse-diffusion inference steps (default 2)
    cfg_prob                        : classifier-free guidance drop prob (default 0.1)
    pretrain_epochs                 : Phase 1 epochs (default 10)
    seq_batch_size                  : batch size for sequence-level training (default 64)
    """

    def __init__(
        self,
        knowledge_n,
        exer_n,
        student_n,
        log_name,
        best_model,
        item_emb_path,
        item2kc=None,
        ce_embed_size=512,
        num_heads=4,
        dropout=0.1,
        max_seq_len=100,
        k_neighbors=5,
        noise_min=0.0005,
        noise_max=0.005,
        noise_steps=5,
        p_steps=2,
        cfg_prob=0.1,
        pretrain_epochs=10,
        seq_batch_size=64,
    ):
        super().__init__()
        self.knowledge_n     = int(knowledge_n)
        self.exer_n          = int(exer_n)
        self.student_n       = int(student_n)
        self.log_name        = log_name
        self.best_model      = best_model
        self.max_seq_len     = max_seq_len
        self.k_neighbors     = k_neighbors
        self.pretrain_epochs = pretrain_epochs
        self.seq_batch_size  = seq_batch_size
        self.ce_embed_size   = ce_embed_size

        # Load BGE-M3 item embeddings
        sem_matrix = self._load_sem_emb(item_emb_path)  # (exer_n, 1024)

        # Core model
        self.inv_cog   = InvCog(exer_n, sem_matrix, ce_embed_size, num_heads, dropout)
        self.diffusion = GaussianDiffusion(
            self.inv_cog, noise_min, noise_max, noise_steps, p_steps, cfg_prob
        )

        # Runtime buffers (filled by _build_seqs / _build_knn)
        self._item_seqs_t = None   # (student_n, max_seq_len) int64
        self._ans_seqs_t  = None   # (student_n, max_seq_len) int64
        self._knn_indices = None   # (student_n, k) int64
        self._knn_dists   = None   # (student_n, k) float32

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _load_sem_emb(path):
        with open(path, 'rb') as f:
            arr = pickle.load(f)
        if isinstance(arr, dict):
            n   = max(arr) + 1
            dim = len(next(iter(arr.values())))
            mat = np.zeros((n, dim), np.float32)
            for k, v in arr.items():
                mat[int(k)] = v
            arr = mat
        if isinstance(arr, np.ndarray):
            arr = torch.FloatTensor(arr)
        return arr  # (exer_n, sem_dim)

    def _log(self, msg):
        print(msg)
        with open(self.log_name, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')

    # ── data preparation ──────────────────────────────────────────────────────

    def _build_seqs(self, train_loader):
        """Build per-student sequences from flat (uid, iid, kc, score) DataLoader."""
        self._log("Building per-student sequences...")
        buf_i = defaultdict(list)
        buf_a = defaultdict(list)
        for batch in train_loader:
            uid, iid, _, score = batch
            for u, i, s in zip(uid.tolist(), iid.tolist(), score.tolist()):
                buf_i[u].append(i)
                buf_a[u].append(1 if s >= 0.5 else 2)

        N = self.student_n
        L = self.max_seq_len
        item_t = torch.full((N, L), self.exer_n, dtype=torch.long)
        ans_t  = torch.zeros((N, L), dtype=torch.long)
        for sid in range(N):
            items = buf_i[sid][-L:]
            ans   = buf_a[sid][-L:]
            if items:
                item_t[sid, :len(items)] = torch.tensor(items, dtype=torch.long)
                ans_t[sid,  :len(ans)  ] = torch.tensor(ans,   dtype=torch.long)

        self._item_seqs_t = item_t
        self._ans_seqs_t  = ans_t
        self._log(f"  Done: {N} students, max_seq_len={L}")

    @torch.no_grad()
    def _build_knn(self, device):
        """Encode all students via SPE and build cosine k-NN index."""
        self._log("Building k-NN index from SPE embeddings...")
        self.inv_cog.eval()
        N   = self.student_n
        bsz = self.seq_batch_size
        embs = []
        for s in range(0, N, bsz):
            e = min(s + bsz, N)
            ii  = self._item_seqs_t[s:e].to(device)
            ans = self._ans_seqs_t[s:e].to(device)
            embs.append(self.inv_cog.get_user_embedding(ii, ans).cpu())
        embs = torch.cat(embs, 0)                               # (N, 2H)
        self._knn_indices, self._knn_dists = cosine_knn(embs, self.k_neighbors, device)
        self._log(f"  knn_indices={tuple(self._knn_indices.shape)}, "
                  f"knn_dists={tuple(self._knn_dists.shape)}")

    # ── Phase 2 encoder freeze / unfreeze ────────────────────────────────────

    def _freeze_encoders(self):
        prefixes = ('ce.', 'se.', 'adapter.', 'cross_att_1.', 'cross_att_2.')
        frozen = 0
        for name, param in self.inv_cog.named_parameters():
            if any(name.startswith(p) for p in prefixes):
                param.requires_grad = False
                frozen += param.numel()
        self._log(f"  Frozen {frozen/1e6:.2f}M encoder params for Phase 2.")

    def _unfreeze_all(self):
        for p in self.inv_cog.parameters():
            p.requires_grad = True

    # ── k*B batch expansion ───────────────────────────────────────────────────

    def _expand_batch(self, sid_np, device):
        """
        Returns (tgt_ii, tgt_ans, ctx_ii, ctx_ans) each (k*B, N) on device.
        For each student, k copies of its sequence are paired with each of k neighbors.
        """
        k     = self.k_neighbors
        ti_ls, ta_ls, ci_ls, ca_ls = [], [], [], []
        for ki in range(k):
            nb_ids = self._knn_indices[sid_np, ki]      # (B,) int64
            ti_ls.append(self._item_seqs_t[sid_np])
            ta_ls.append(self._ans_seqs_t[sid_np])
            ci_ls.append(self._item_seqs_t[nb_ids])
            ca_ls.append(self._ans_seqs_t[nb_ids])
        return (
            torch.cat(ti_ls, 0).to(device),
            torch.cat(ta_ls, 0).to(device),
            torch.cat(ci_ls, 0).to(device),
            torch.cat(ca_ls, 0).to(device),
        )

    # ── training epochs ───────────────────────────────────────────────────────

    def _phase1_epoch(self, seq_ldr, optimizer, device):
        self.inv_cog.train()
        total, n = 0.0, 0
        for sid, ii, ans in seq_ldr:
            ii  = ii.to(device)
            ans = ans.to(device)
            loss = self.inv_cog.compute_encoder_loss(ii, ans)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.inv_cog.parameters(), 100.0)
            optimizer.step()
            B = ii.shape[0]
            total += loss.item() * B
            n     += B
        return total / max(n, 1)

    def _phase2_epoch(self, seq_ldr, optimizer, device):
        self.inv_cog.train()
        self.diffusion.train()
        total, n = 0.0, 0
        for sid, _, _ in seq_ldr:
            sid_np = sid.numpy()
            B      = len(sid_np)

            tgt_ii, tgt_ans, ctx_ii, ctx_ans = self._expand_batch(sid_np, device)

            inp    = dict(tgt_item_ids=tgt_ii, tgt_answers=tgt_ans,
                          ctx_item_ids=ctx_ii, ctx_answers=ctx_ans)
            result = self.diffusion.train_losses(inp)
            diff_l = result['loss']
            x_pred = result['model_output']                  # (k*B, 2H)

            recon1 = self.inv_cog.compute_reconstruction_loss(x_pred, tgt_ii, tgt_ans)
            recon2 = self.inv_cog.compute_reconstruction_loss(x_pred, ctx_ii, ctx_ans)

            loss = diff_l + recon1 + recon2
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.inv_cog.parameters(), 100.0)
            optimizer.step()
            total += loss.item() * B
            n     += B
        return total / max(n, 1)

    # ── evaluation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _precompute_user_embs(self, device):
        """k-path weighted user embeddings for every student. Returns (N, 2H) cpu."""
        self._log("  Precomputing consolidated user embeddings (k-path diffusion)...")
        self.inv_cog.eval()
        self.diffusion.model.eval()
        N   = self.student_n
        k   = self.k_neighbors
        bsz = max(1, self.seq_batch_size * 2 // max(k, 1))
        all_embs = []

        for s in tqdm(range(0, N, bsz), desc="k-path", leave=False):
            e      = min(s + bsz, N)
            B      = e - s
            sid_np = np.arange(s, e)

            tgt_ii, tgt_ans, ctx_ii, ctx_ans = self._expand_batch(sid_np, device)
            inp  = dict(tgt_item_ids=tgt_ii, tgt_answers=tgt_ans,
                        ctx_item_ids=ctx_ii, ctx_answers=ctx_ans)
            k_embs = self.diffusion.p_sample(inp)           # (k*B, 2H)
            k_embs = k_embs.view(k, B, -1).permute(1, 0, 2) # (B, k, 2H)

            dists  = self._knn_dists[s:e].to(device)        # (B, k)
            w      = F.normalize(dists.clamp(min=0) + 1e-8, p=1, dim=-1).unsqueeze(-1)
            user_e = (k_embs * w).sum(1)                    # (B, 2H)
            all_embs.append(user_e.cpu())

        return torch.cat(all_embs, 0)   # (N, 2H)

    @torch.no_grad()
    def _run_eval(self, data_loader, device, desc="Eval"):
        consolidated = self._precompute_user_embs(device)   # (N, 2H)
        self.inv_cog.eval()
        preds, labels = [], []
        for batch in tqdm(data_loader, desc=desc, leave=False):
            uid, iid, _, y = batch
            u_emb  = consolidated[uid].to(device)                              # (B, 2H)
            i_emb  = self.inv_cog._get_item_embedding(iid.to(device))         # (B, 2H)
            logit  = self.inv_cog.predictor(u_emb - i_emb).squeeze(-1)        # (B,)
            preds.extend(torch.sigmoid(logit).cpu().tolist())
            labels.extend(y.tolist())

        preds  = np.array(preds)
        labels = np.array(labels)
        auc    = roc_auc_score(labels, preds)
        acc    = float(((preds >= 0.5) == labels).mean())
        rmse   = float(np.sqrt(mean_squared_error(labels, preds)))
        return auc, acc, rmse

    # ── public API ────────────────────────────────────────────────────────────

    def train(
        self,
        train_data,
        test_data=None,
        epoch=50,
        device="cpu",
        lr=5e-4,
        early_stop=True,
        patience=10,
        min_delta=1e-4,
        monitor="auc",
    ):
        monitor = monitor.lower()
        device  = torch.device(device) if isinstance(device, str) else device
        self.inv_cog.to(device)
        self.diffusion.to(device)

        # Build sequences once
        if self._item_seqs_t is None:
            self._build_seqs(train_data)

        seq_ds  = SequenceDataset(self._item_seqs_t, self._ans_seqs_t)
        seq_ldr = torch.utils.data.DataLoader(
            seq_ds, batch_size=self.seq_batch_size, shuffle=True, num_workers=0
        )

        # ── Phase 1: encoder pretraining ─────────────────────────────────────
        self._log(f"\n=== Phase 1: Encoder Pretraining ({self.pretrain_epochs} epochs) ===")
        self._unfreeze_all()
        opt1 = optim.Adam(
            [p for p in self.inv_cog.parameters() if p.requires_grad], lr=lr
        )
        for ep in range(self.pretrain_epochs):
            t0   = time.time()
            loss = self._phase1_epoch(seq_ldr, opt1, device)
            self._log(f"[Phase1 {ep+1}/{self.pretrain_epochs}] "
                      f"loss={loss:.6f} time={time.time()-t0:.1f}s")

        # ── Build k-NN index after Phase 1 ───────────────────────────────────
        self._build_knn(device)

        # ── Phase 2: diffusion (freeze SPE encoders) ─────────────────────────
        self._freeze_encoders()
        self._log(f"\n=== Phase 2: Diffusion Training ({epoch} epochs) ===")
        if early_stop:
            self._log(f"  EarlyStop: monitor={monitor}, patience={patience}, "
                      f"min_delta={min_delta}")

        # GaussianDiffusion.model IS inv_cog (same object), so its buffers are the only
        # extra state — all trainable params live in inv_cog.
        trainable = [p for p in self.inv_cog.parameters() if p.requires_grad]
        opt2 = optim.Adam(trainable, lr=lr)

        best_metric, best_epoch, bad_count = None, -1, 0

        for ep in range(epoch):
            t0   = time.time()
            loss = self._phase2_epoch(seq_ldr, opt2, device)
            self._log(f"[Phase2 Ep {ep+1}/{epoch}] "
                      f"loss={loss:.6f} time={time.time()-t0:.1f}s")

            if test_data is not None:
                auc, acc, rmse = self._run_eval(test_data, device,
                                                desc=f"Valid Ep{ep+1}")
                self._log(f"[Phase2 Ep {ep+1}] "
                          f"valid auc={auc:.6f}, acc={acc:.6f}, rmse={rmse:.6f}")
                metric = {'auc': auc, 'accuracy': acc, 'rmse': rmse}[monitor]
                better = (
                    best_metric is None
                    or (monitor in ('auc', 'accuracy') and metric > best_metric + min_delta)
                    or (monitor == 'rmse'              and metric < best_metric - min_delta)
                )
                if better:
                    best_metric = metric
                    best_epoch  = ep + 1
                    bad_count   = 0
                    self.save(self.best_model)
                    self._log(f"  [Best] epoch={best_epoch}, {monitor}={best_metric:.6f}")
                else:
                    bad_count += 1
                    if early_stop and bad_count >= patience:
                        self._log(f"Early stopping at epoch {ep+1}. "
                                  f"Best={best_epoch}, {monitor}={best_metric:.6f}")
                        break

        if test_data is not None and os.path.exists(self.best_model):
            self._log(f"Loading best model from {self.best_model}")
            self.load(self.best_model)

    def eval(self, test_data, device="cpu", **kwargs):
        device = torch.device(device) if isinstance(device, str) else device
        self.inv_cog.to(device)
        self.diffusion.to(device)
        if self._knn_indices is None:
            raise RuntimeError("Call train() before eval() to build k-NN index.")
        auc, acc, rmse = self._run_eval(test_data, device, desc="Test")
        self._log(f"on test data: auc={auc:.6f}, accuracy={acc:.6f}, rmse={rmse:.6f}")
        return auc, acc, rmse

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        payload = {
            'inv_cog':    self.inv_cog.state_dict(),
            'diffusion':  self.diffusion.state_dict(),
        }
        if self._knn_indices is not None:
            payload['knn_indices']  = self._knn_indices
            payload['knn_dists']    = self._knn_dists
        if self._item_seqs_t is not None:
            payload['item_seqs_t']  = self._item_seqs_t
            payload['ans_seqs_t']   = self._ans_seqs_t
        torch.save(payload, filepath)

    def load(self, filepath):
        p = torch.load(filepath, map_location='cpu', weights_only=False)
        self.inv_cog.load_state_dict(p['inv_cog'])
        self.diffusion.load_state_dict(p['diffusion'])
        if 'knn_indices' in p:
            self._knn_indices = p['knn_indices']
            self._knn_dists   = p['knn_dists']
        if 'item_seqs_t' in p:
            self._item_seqs_t = p['item_seqs_t']
            self._ans_seqs_t  = p['ans_seqs_t']
