import os
import time
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from sklearn.metrics import roc_auc_score, mean_squared_error
from EduCDM_local import CDM


# =========================================================
# Shared utils used by ACD / ACD_sem
# =========================================================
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


class NoneNegClipper(object):
    """Keep weights non-negative to satisfy monotonicity assumption."""
    def __init__(self):
        super().__init__()

    def __call__(self, module):
        if hasattr(module, 'weight'):
            w = module.weight.data
            a = torch.relu(torch.neg(w))
            w.add_(a)


# =========================================================
# Original ACD
# =========================================================
class ACDNet(nn.Module):
    def __init__(self, knowledge_n, exer_n, student_n):
        super().__init__()
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.stu_dim = self.knowledge_dim
        self.affect_dim = self.knowledge_dim
        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1, self.prednet_len2 = 512, 256

        # original ACD structure
        self.student_emb = nn.Embedding(self.emb_num, self.stu_dim)
        self.student_affect = nn.Embedding(self.emb_num, self.affect_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_discrimination = nn.Embedding(self.exer_n, 1)

        self.prednet_affect = nn.Linear(self.knowledge_dim + self.affect_dim, 4)
        self.guess = nn.Linear(4, 1)
        self.slip = nn.Linear(4, 1)

        self.prednet_full1 = PosLinear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

    def forward(self, stu_id, exer_id, kn_emb):
        # mastery branch
        stu_emb = torch.sigmoid(self.student_emb(stu_id))                 # [B, K]
        k_difficulty = torch.sigmoid(self.k_difficulty(exer_id))          # [B, K]
        e_discrimination = torch.sigmoid(self.e_discrimination(exer_id)) * 10.0  # [B, 1]

        input_x = e_discrimination * (stu_emb - k_difficulty) * kn_emb
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        o = torch.sigmoid(self.prednet_full3(input_x))                    # [B, 1]

        # affect branch
        stu_affect = torch.sigmoid(self.student_affect(stu_id))           # [B, K]
        affect_feat = torch.sigmoid(
            self.prednet_affect(torch.cat((stu_affect, k_difficulty), dim=1))
        )                                                                 # [B, 4]

        g = torch.sigmoid(self.guess(affect_feat))                        # [B, 1]
        s = torch.sigmoid(self.slip(affect_feat))                         # [B, 1]

        output = (1.0 - s) * o + g * (1.0 - o)
        return output.view(-1)

    def apply_clipper(self):
        clipper = NoneNegClipper()
        self.prednet_full1.apply(clipper)
        self.prednet_full2.apply(clipper)
        self.prednet_full3.apply(clipper)

    def get_embeddings(self):
        return self.student_emb


class ACD(CDM):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model):
        super().__init__()
        self.acd_net = ACDNet(knowledge_n, exer_n, student_n)
        self.log_name = log_name
        self.best_model = best_model

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False):
        last_time = time.time()
        best_auc = 0.0
        self.acd_net = self.acd_net.to(device)
        self.acd_net.train()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.acd_net.parameters(), lr=lr)

        for epoch_i in range(epoch):
            epoch_losses = []

            for batch_data in tqdm(train_data, "Epoch %s" % epoch_i, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred = self.acd_net(user_id, item_id, knowledge_emb)
                loss = loss_function(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                self.acd_net.apply_clipper()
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
        self.acd_net = self.acd_net.to(device)
        self.acd_net.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                pred = self.acd_net(user_id, item_id, knowledge_emb)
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
        torch.save(self.acd_net.state_dict(), filepath)
        print(f"[INFO] ACD model saved to {filepath}")

    def load(self, filepath):
        self.acd_net.load_state_dict(torch.load(filepath, map_location="cpu"))

    def get_embeddings(self):
        return self.acd_net.get_embeddings()


# =========================================================
# Semantic ACD (TRUE LITE)
# =========================================================
class StudentSemanticEncoder_ACD(nn.Module):
    """
    lite版：只输出
    1) 语义 latent
    2) mastery 分支修正量 delta_mastery
    """
    def __init__(self, stu_sem_dim, knowledge_dim, sem_hidden=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(stu_sem_dim, sem_hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(sem_hidden, sem_hidden),
            nn.ReLU()
        )
        self.to_mastery = nn.Linear(sem_hidden, knowledge_dim)

    def forward(self, x):
        h = self.backbone(x)
        delta_mastery = self.to_mastery(h)
        return h, delta_mastery


class ItemSemanticEncoder_ACD(nn.Module):
    """
    输出：
    1) 题目语义 latent
    2) knowledge difficulty 修正量
    3) discrimination 修正量
    """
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


class PairGapEncoder_ACD(nn.Module):
    """
    pair gap -> discrimination 修正 + pair score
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
        self.to_disc_gap = nn.Linear(sem_hidden, 1)
        self.to_gap_score = nn.Sequential(
            nn.Linear(sem_hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        h = self.backbone(x)
        delta_disc_gap = self.to_disc_gap(h)
        gap_score = self.to_gap_score(h).view(-1)
        return h, delta_disc_gap, gap_score


class ACDNet_sem(nn.Module):
    """
    真正的 ACD_sem-lite：
    - 学生语义只修 mastery branch
    - 题目语义修 mastery branch 的 difficulty
    - pair gap 只轻量修正 discrimination
    - affect branch 保持原始 ACD 输入，不吃语义修正后的 difficulty
    """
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
        self.stu_dim = knowledge_n
        self.affect_dim = knowledge_n
        self.prednet_input_len = knowledge_n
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

        # original ACD params
        self.student_emb = nn.Embedding(self.emb_num, self.stu_dim)
        self.student_affect = nn.Embedding(self.emb_num, self.affect_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_discrimination = nn.Embedding(self.exer_n, 1)

        # affect branch
        self.prednet_affect = nn.Linear(self.knowledge_dim + self.affect_dim, 4)
        self.guess = nn.Linear(4, 1)
        self.slip = nn.Linear(4, 1)

        # mastery branch
        self.prednet_full1 = PosLinear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        # semantic encoders
        self.student_sem_encoder = StudentSemanticEncoder_ACD(
            stu_sem_dim=self.student_semantics.shape[1],
            knowledge_dim=self.knowledge_dim,
            sem_hidden=sem_hidden
        )
        self.item_sem_encoder = ItemSemanticEncoder_ACD(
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
        self.pair_gap_encoder = PairGapEncoder_ACD(gap_dim=gap_dim, sem_hidden=sem_hidden)

        # alignment heads
        self.student_node_proj = nn.Linear(self.knowledge_dim, sem_hidden)
        self.item_node_proj = nn.Linear(self.knowledge_dim + 1, sem_hidden)

        # lite semantic scaling
        self.alpha_s = nn.Parameter(torch.tensor(0.4))
        self.alpha_q = nn.Parameter(torch.tensor(0.4))
        self.alpha_item_disc = nn.Parameter(torch.tensor(0.2))
        self.alpha_gap_disc = nn.Parameter(torch.tensor(0.2))

        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

    def build_pair_gap(self, stu_id, item_id):
        stu_kc = self.student_kc_mastery[stu_id]          # [B, Ks]
        item_req = self.item_kc_requirements[item_id]     # [B, Ks]

        # only aggregate gaps on item-relevant KCs
        req_mask = (item_req > 0).float()
        kc_gap = F.relu(item_req - stu_kc)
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
        gap_target = (gap_target_raw - gap_target_raw.mean()) / (gap_target_raw.std() + 1e-6)

        return gap_feat, gap_target, {
            "kc_gap_mean": kc_gap_score.detach(),
            "reason_gap_mean": reason_gap_score.detach(),
            "error_gap_mean": error_gap_score.detach(),
            "step_gap_mean": step_gap_score.detach(),
        }

    def forward(self, stu_id, exer_id, kn_emb):
        # semantic inputs
        stu_sem_vec = self.student_semantics[stu_id]
        item_sem_vec = self.item_semantics[exer_id]

        # semantic encoders
        stu_sem_latent, delta_mastery = self.student_sem_encoder(stu_sem_vec)
        item_sem_latent, delta_kdiff, delta_disc_item = self.item_sem_encoder(item_sem_vec)

        gap_feat, gap_target, gap_parts = self.build_pair_gap(stu_id, exer_id)
        _, delta_disc_gap, gap_score_pred = self.pair_gap_encoder(gap_feat)

        # base params
        stu_base = self.student_emb(stu_id)
        kdiff_base = self.k_difficulty(exer_id)
        disc_base = self.e_discrimination(exer_id)

        # -------- mastery branch: semantic enhanced --------
        stu_emb = torch.sigmoid(stu_base + self.alpha_s * delta_mastery)
        k_difficulty_mastery = torch.sigmoid(kdiff_base + self.alpha_q * delta_kdiff)
        e_discrimination = torch.sigmoid(
            disc_base
            + self.alpha_item_disc * delta_disc_item
            + self.alpha_gap_disc * delta_disc_gap
        ) * 10.0

        input_x = e_discrimination * (stu_emb - k_difficulty_mastery) * kn_emb
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        o = torch.sigmoid(self.prednet_full3(input_x))                    # [B,1]

        # -------- affect branch: keep original ACD --------
        stu_affect = torch.sigmoid(self.student_affect(stu_id))
        k_difficulty_affect = torch.sigmoid(kdiff_base)   # IMPORTANT: no semantic enhancement here

        affect_feat = torch.sigmoid(
            self.prednet_affect(torch.cat((stu_affect, k_difficulty_affect), dim=1))
        )                                                 # [B,4]

        g = torch.sigmoid(self.guess(affect_feat))        # [B,1]
        s = torch.sigmoid(self.slip(affect_feat))         # [B,1]

        output = ((1.0 - s) * o + g * (1.0 - o)).view(-1)

        # auxiliary losses
        stu_node_repr = self.student_node_proj(stu_base)
        item_node_repr = self.item_node_proj(torch.cat([kdiff_base, disc_base], dim=-1))

        node_loss = cosine_mse_loss(stu_node_repr, stu_sem_latent.detach()) + \
                    cosine_mse_loss(item_node_repr, item_sem_latent.detach())

        pair_loss = F.mse_loss(gap_score_pred, gap_target.detach())

        # lite: only weak semantic regularization
        aux_total = 0.01 * node_loss + 0.02 * pair_loss

        diag = {
            "node_loss": node_loss.detach(),
            "pair_loss": pair_loss.detach(),
            "gap_pred_mean": gap_score_pred.mean().detach(),
            "gap_tgt_mean": gap_target.mean().detach(),
            "kc_gap_mean": gap_parts["kc_gap_mean"].mean().detach(),
            "reason_gap_mean": gap_parts["reason_gap_mean"].mean().detach(),
            "error_gap_mean": gap_parts["error_gap_mean"].mean().detach(),
            "step_gap_mean": gap_parts["step_gap_mean"].mean().detach(),
            "guess_mean": g.mean().detach(),
            "slip_mean": s.mean().detach(),
        }

        return output, aux_total, node_loss, pair_loss, diag

    def apply_clipper(self):
        clipper = NoneNegClipper()
        self.prednet_full1.apply(clipper)
        self.prednet_full2.apply(clipper)
        self.prednet_full3.apply(clipper)

    def get_embeddings(self):
        return self.student_emb


class ACD_sem(CDM):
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
        self.acd_net = ACDNet_sem(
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

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False, patience=4):
        last_time = time.time()
        best_auc = 0.0
        no_improve = 0

        self.acd_net = self.acd_net.to(device)
        self.acd_net.train()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.acd_net.parameters(), lr=lr)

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
                "guess_mean": [],
                "slip_mean": [],
            }

            for batch_data in tqdm(train_data, "Epoch %s" % epoch_i, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred, aux_total, node_loss, pair_loss, diag = self.acd_net(user_id, item_id, knowledge_emb)
                bce_loss = loss_function(pred, y)
                loss = bce_loss + aux_total

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                self.acd_net.apply_clipper()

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
                f"guess={diag_mean['guess_mean']:.4f} slip={diag_mean['slip_mean']:.4f} | "
                f"time={now - last_time:.2f}s"
            )
            print(msg)
            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(test_data, device=device)

                improved = auc > best_auc
                if improved:
                    best_auc = auc
                    no_improve = 0
                    print("Update best auc!")
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write("Update best auc!\n")
                    self.save(self.best_model)
                else:
                    no_improve += 1

                msg2 = "[Epoch %d] auc: %.6f, accuracy: %.6f, rmse: %.6f | no_improve=%d/%d" % (
                    epoch_i, auc, accuracy, rmse, no_improve, patience
                )
                print(msg2)
                with open(self.log_name, "a", encoding="utf-8") as f:
                    f.write(msg2 + "\n")

                if no_improve >= patience:
                    stop_msg = f"Early stopping triggered at epoch {epoch_i}, best_auc={best_auc:.6f}"
                    print(stop_msg)
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write(stop_msg + "\n")
                    break

    def eval(self, test_data, device="cpu", save=False):
        self.acd_net = self.acd_net.to(device)
        self.acd_net.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                out = self.acd_net(user_id, item_id, knowledge_emb)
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
        torch.save(self.acd_net.state_dict(), filepath)
        print(f"[INFO] ACD_sem model saved to {filepath}")

    def load(self, filepath):
        self.acd_net.load_state_dict(torch.load(filepath, map_location="cpu"))

    def get_embeddings(self):
        return self.acd_net.get_embeddings()
