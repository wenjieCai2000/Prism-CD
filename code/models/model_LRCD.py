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


class MapperMLP(nn.Module):
    """
    对应 LRCD 里的 language-cognitive mapper
    论文里说简单两层线性+ReLU就有效。
    """
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class LRCDNet(nn.Module):
    """
    基于你现有框架的 LRCD-NCD 版：
    - student/item/concept 都从 language embedding 经过 mapper 得到 cognitive embedding
    - 然后接一个 NCD 风格单调预测头
    """
    def __init__(
        self,
        knowledge_n: int,
        exer_n: int,
        student_n: int,
        student_lang_emb: np.ndarray,
        item_lang_emb: np.ndarray,
        concept_lang_emb: np.ndarray,
        latent_dim: int = 64,
        mapper_hidden: int = 256,
        prednet_len1: int = 512,
        prednet_len2: int = 256,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.knowledge_n = knowledge_n
        self.exer_n = exer_n
        self.student_n = student_n
        self.latent_dim = latent_dim

        # -------- language-space buffers --------
        self.register_buffer(
            "student_lang_emb",
            torch.tensor(student_lang_emb, dtype=torch.float32)
        )
        self.register_buffer(
            "item_lang_emb",
            torch.tensor(item_lang_emb, dtype=torch.float32)
        )
        self.register_buffer(
            "concept_lang_emb",
            torch.tensor(concept_lang_emb, dtype=torch.float32)
        )

        lang_dim_s = self.student_lang_emb.shape[1]
        lang_dim_i = self.item_lang_emb.shape[1]
        lang_dim_c = self.concept_lang_emb.shape[1]

        # -------- LRCD mappers --------
        self.student_mapper = MapperMLP(lang_dim_s, latent_dim, hidden_dim=mapper_hidden)
        self.item_mapper = MapperMLP(lang_dim_i, latent_dim, hidden_dim=mapper_hidden)
        self.concept_mapper = MapperMLP(lang_dim_c, latent_dim, hidden_dim=mapper_hidden)

        # -------- item params projected from mapped item vec --------
        self.item_diff_head = nn.Linear(latent_dim, latent_dim)
        self.item_disc_head = nn.Linear(latent_dim, 1)

        # -------- NCD-style prediction head --------
        self.prednet_full1 = PosLinear(latent_dim, prednet_len1)
        self.drop_1 = nn.Dropout(p=dropout)
        self.prednet_full2 = PosLinear(prednet_len1, prednet_len2)
        self.drop_2 = nn.Dropout(p=dropout)
        self.prednet_full3 = PosLinear(prednet_len2, 1)

        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

    def get_all_concept_cog(self):
        # [K, dl] -> [K, d]
        return self.concept_mapper(self.concept_lang_emb)

    def get_student_mastery(self):
        # 论文里最终 student mastery 是 student mapper 后得到的 cognitive representation
        stu = self.student_mapper(self.student_lang_emb)  # [N, d]
        return torch.sigmoid(stu)

    def forward(self, stu_id, exer_id, kn_emb):
        """
        stu_id: [B]
        exer_id: [B]
        kn_emb: [B, K]  Q-matrix one-hot/multi-hot
        """
        # 1) language -> cognitive
        stu_cog = self.student_mapper(self.student_lang_emb[stu_id])   # [B, d]
        item_cog = self.item_mapper(self.item_lang_emb[exer_id])      # [B, d]
        concept_cog_all = self.get_all_concept_cog()                  # [K, d]

        # 2) aggregate concept vectors by Q-mask
        q_norm = kn_emb / (kn_emb.sum(dim=1, keepdim=True) + 1e-8)    # [B, K]
        concept_cog = q_norm @ concept_cog_all                        # [B, d]

        # 3) project item to difficulty/discrimination
        stu_mastery = torch.sigmoid(stu_cog)
        k_difficulty = torch.sigmoid(self.item_diff_head(item_cog))
        e_discrimination = torch.sigmoid(self.item_disc_head(item_cog)) * 10.0

        # 4) NCD-style monotonic interaction
        input_x = e_discrimination * (stu_mastery - k_difficulty) * torch.sigmoid(concept_cog)
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        output = torch.sigmoid(self.prednet_full3(input_x))

        return output.view(-1)

    def apply_clipper(self):
        clipper = NoneNegClipper()
        self.prednet_full1.apply(clipper)
        self.prednet_full2.apply(clipper)
        self.prednet_full3.apply(clipper)


class LRCD(CDM):
    def __init__(
        self,
        knowledge_n,
        exer_n,
        student_n,
        log_name,
        best_model,
        student_lang_emb,
        item_lang_emb,
        concept_lang_emb,
        latent_dim=64,
        mapper_hidden=256,
    ):
        super().__init__()
        self.lr_net = LRCDNet(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
            student_lang_emb=student_lang_emb,
            item_lang_emb=item_lang_emb,
            concept_lang_emb=concept_lang_emb,
            latent_dim=latent_dim,
            mapper_hidden=mapper_hidden,
        )
        self.log_name = log_name
        self.best_model = best_model

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False, patience=4):
        last_time = time.time()
        best_auc = 0.0
        no_improve = 0

        self.lr_net = self.lr_net.to(device)
        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.lr_net.parameters(), lr=lr)

        for epoch_i in range(epoch):
            self.lr_net.train()
            epoch_losses = []

            for batch_data in tqdm(train_data, f"Epoch {epoch_i}", disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred = self.lr_net(user_id, item_id, knowledge_emb)
                loss = loss_function(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.lr_net.apply_clipper()

                epoch_losses.append(float(loss.detach().cpu().item()))

            now = time.time()
            msg = f"[Epoch {epoch_i}] average loss on train: {np.mean(epoch_losses):.6f} time cost: {now - last_time:.2f}s"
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
                    self.save(self.best_model)
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write("Update best auc!\n")
                else:
                    no_improve += 1

                msg2 = f"[Epoch {epoch_i}] auc: {auc:.6f}, accuracy: {accuracy:.6f}, rmse: {rmse:.6f} | no_improve={no_improve}/{patience}"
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
        self.lr_net = self.lr_net.to(device)
        self.lr_net.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                pred = self.lr_net(user_id, item_id, knowledge_emb)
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
        torch.save(self.lr_net.state_dict(), filepath)
        print(f"[INFO] LRCD model saved to {filepath}")

    def load(self, filepath):
        self.lr_net.load_state_dict(torch.load(filepath, map_location="cpu"))

    def get_embeddings(self):
        # 返回学生 mastery 表示，便于你后面可扩展 DOA
        self.lr_net.eval()
        with torch.no_grad():
            return self.lr_net.get_student_mastery().cpu().numpy()
