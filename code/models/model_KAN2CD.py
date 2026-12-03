# model_KAN2CD.py
import os
import time
import logging
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from EduCDM_local import CDM


# =========================================================
# Import QKAN / FastKAN
# 你需要把原作者仓库中的相应目录拷到本项目：
#
# kan2cd_src/
#   qkan/qkan.py
#   fastkan/fastkan.py
#
# 若 fastkan 的类名不是 FastKAN，请按你实际文件改一下下面导入
# =========================================================
try:
    from kan2cd_src.qkan.qkan import QKAN
except ImportError as e:
    raise ImportError(
        "Cannot import QKAN. Please copy the author's `src/qkan` folder into "
        "`kan2cd_src/qkan` under your project."
    ) from e

try:
    from kan2cd_src.fastkan.fastkan import FastKAN
except ImportError:
    FastKAN = None


def _make_kan_cls(kan_type: str):
    kan_type = str(kan_type).lower()
    if kan_type == "qkan":
        return QKAN
    if kan_type == "fastkan":
        if FastKAN is None:
            raise ImportError(
                "Cannot import FastKAN. Please copy the author's FastKAN implementation "
                "into `kan2cd_src/fastkan/fastkan.py`."
            )
        return FastKAN
    raise ValueError(f"Unknown kan_type: {kan_type}")


def t_to_1(tensor: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(tensor, num_classes=num_classes).float()


class PosLinear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)


# =========================================================
# KAN2CD-native
# 这是 manner 1：把 NCD 风格里的 FC/KAN 做替换
# =========================================================
class KAN2CDNet(nn.Module):
    def __init__(self, knowledge_n, exer_n, student_n, kan_type="qkan"):
        super().__init__()
        self.knowledge_dim = int(knowledge_n)
        self.exer_n = int(exer_n)
        self.student_n = int(student_n)

        KAN = _make_kan_cls(kan_type)

        self.student_emb = nn.Embedding(self.student_n, self.knowledge_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.exercise_emb = nn.Embedding(self.exer_n, self.knowledge_dim)

        self.kan_disc = KAN([self.knowledge_dim, 1])
        self.kan_pred = KAN([self.knowledge_dim, 1])

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.student_emb.weight)
        nn.init.xavier_normal_(self.k_difficulty.weight)
        nn.init.xavier_normal_(self.exercise_emb.weight)

    def forward(self, stu_id, input_exercise, input_knowledge_point):
        stu_emb = self.student_emb(stu_id)
        stat_emb = torch.sigmoid(stu_emb)

        k_difficulty = torch.sigmoid(self.k_difficulty(input_exercise))
        exer_emb = self.exercise_emb(input_exercise)

        e_difficulty = torch.sigmoid(self.kan_disc(exer_emb))
        input_x = input_knowledge_point * (stat_emb - k_difficulty) * e_difficulty
        output = torch.sigmoid(self.kan_pred(input_x))
        return output.view(-1)

    def get_embeddings(self):
        return self.student_emb


# =========================================================
# KAN2CD-e base net
# 这是 manner 2 的 vanilla embedding 版本
# 结构上保持你当前适配版逻辑：
# - 学生 one-hot -> 多个子KAN分支
# - 题目 one-hot -> 多个子KAN分支
# - 知识 multi-hot -> 多个子KAN分支
# - 最后 15 维融合到一个上层 KAN
#
# 论文中 manner 2 就是 lower KANs + upper unified KAN，
# KAN2CD-e 用普通 embedding module，FastKAN 只是把 KAN 实现换快。:contentReference[oaicite:2]{index=2}
# =========================================================
class _KAN2CDEBaseNet(nn.Module):
    def __init__(self, knowledge_n, exer_n, student_n, kan_type="qkan", num_branches=5):
        super().__init__()
        self.stu_num = int(student_n)
        self.know_num = int(knowledge_n)
        self.exer_num = int(exer_n)
        self.embed_dim = int(knowledge_n)
        self.num_branches = int(num_branches)
        self.kan_type = str(kan_type).lower()

        KAN = _make_kan_cls(self.kan_type)

        # -----------------------------
        # exercise branches
        # input: exercise one-hot [B, exer_num]
        # output per branch: [B, 1]
        # -----------------------------
        e_size = [self.exer_num, self.embed_dim, 1]
        self.exercise_kans = nn.ModuleList([KAN(e_size) for _ in range(self.num_branches)])

        # -----------------------------
        # knowledge branches
        # input: knowledge multi-hot [B, know_num]
        # output per branch: [B, 1]
        # -----------------------------
        k_size = [self.know_num, self.embed_dim, 1]
        self.knowledge_kans = nn.ModuleList([KAN(k_size) for _ in range(self.num_branches)])

        # -----------------------------
        # student branches
        # input: student one-hot [B, stu_num]
        # output per branch: [B, 1]
        # -----------------------------
        s_size = [self.stu_num, self.embed_dim, 1]
        self.student_kans = nn.ModuleList([KAN(s_size) for _ in range(self.num_branches)])

        # upper fusion KAN
        # 5(e) + 5(k) + 5(s) = 15
        self.fusion_kan = KAN([self.num_branches * 3, 1])

        self.reset_parameters()

    def reset_parameters(self):
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

    def forward(self, stu_id, exe_id, know_id):
        e_one_hot = t_to_1(exe_id, self.exer_num)
        s_one_hot = t_to_1(stu_id, self.stu_num)
        k_input = know_id.float()

        e_feats = [kan(e_one_hot) for kan in self.exercise_kans]
        k_feats = [kan(k_input) for kan in self.knowledge_kans]
        s_feats = [kan(s_one_hot) for kan in self.student_kans]

        e_all = torch.cat(e_feats, dim=1)   # [B, 5]
        k_all = torch.cat(k_feats, dim=1)   # [B, 5]
        s_all = torch.cat(s_feats, dim=1)   # [B, 5]

        all_feat = torch.cat((e_all, k_all, s_all), dim=1)  # [B, 15]
        output = torch.sigmoid(self.fusion_kan(all_feat))
        return output.view(-1)

    def get_embeddings(self):
        return None


class KAN2CDE_Net_QKAN(_KAN2CDEBaseNet):
    def __init__(self, knowledge_n, exer_n, student_n, num_branches=5):
        super().__init__(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
            kan_type="qkan",
            num_branches=num_branches,
        )


class KAN2CDE_Net_FastKAN(_KAN2CDEBaseNet):
    def __init__(self, knowledge_n, exer_n, student_n, num_branches=5):
        super().__init__(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
            kan_type="fastkan",
            num_branches=num_branches,
        )


# =========================================================
# Common wrapper
# =========================================================
class _BaseKANCDM(CDM):
    def _train_loop(self, model, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False):
        model.to(device)
        model.train()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        best_auc = 0.0
        last_time = time.time()

        for epoch_i in range(epoch):
            epoch_losses = []

            for batch_data in tqdm(train_data, f"Epoch {epoch_i}", disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred = model(user_id, item_id, knowledge_emb).float()
                loss = loss_function(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_losses.append(float(loss.detach().cpu().item()))

            now = time.time()
            avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            msg = f"[Epoch {epoch_i}] average loss on train: {avg_loss:.6f} time cost: {now - last_time:.6f}"
            print(msg)
            with open(self.log_name, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self._eval_loop(model, test_data, device=device)
                if auc > best_auc:
                    best_auc = auc
                    print("Update best auc!")
                    with open(self.log_name, "a", encoding="utf-8") as f:
                        f.write("Update best auc!\n")
                    self.save(self.best_model)

                msg2 = f"[Epoch {epoch_i}] auc: {auc:.6f}, accuracy: {accuracy:.6f}, rmse: {rmse:.6f}"
                print(msg2)
                with open(self.log_name, "a", encoding="utf-8") as f:
                    f.write(msg2 + "\n")

    def _eval_loop(self, model, test_data, device="cpu"):
        model.to(device)
        model.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, "Evaluating"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                pred = model(user_id, item_id, knowledge_emb)
                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        y_true_bin = (np.array(y_true) >= 0.5).astype(np.int32)
        y_pred_arr = np.array(y_pred)

        auc = roc_auc_score(y_true_bin, y_pred_arr)
        mse = mean_squared_error(y_true_bin, y_pred_arr)
        rmse = float(np.sqrt(mse))
        acc = float(((y_pred_arr >= 0.5).astype(np.int32) == y_true_bin).mean())

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write(f"Test auc: {auc:.6f}, accuracy: {acc:.6f}, rmse: {rmse:.6f}\n")

        return auc, acc, rmse


# =========================================================
# KAN2CD-native wrapper
# =========================================================
class KAN2CD(_BaseKANCDM):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model, kan_type="qkan"):
        super().__init__()
        self.kan2cd_net = KAN2CDNet(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
            kan_type=kan_type,
        )
        self.log_name = log_name
        self.best_model = best_model

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False):
        self._train_loop(self.kan2cd_net, train_data, test_data, epoch, device, lr, silence)

    def eval(self, test_data, device="cpu", save=False):
        return self._eval_loop(self.kan2cd_net, test_data, device=device)

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.kan2cd_net.state_dict(), filepath)
        logging.info("save parameters to %s", filepath)

    def load(self, filepath):
        self.kan2cd_net.load_state_dict(torch.load(filepath, map_location="cpu"))
        logging.info("load parameters from %s", filepath)

    def get_embeddings(self):
        return self.kan2cd_net.get_embeddings()


# =========================================================
# shared wrapper for KAN2CD-e variants
# =========================================================
class _BaseKAN2CDE(_BaseKANCDM):
    def __init__(self, net, log_name, best_model):
        super().__init__()
        self.kan2cde_net = net
        self.log_name = log_name
        self.best_model = best_model

    def train(self, train_data, test_data=None, epoch=10, device="cpu", lr=0.002, silence=False):
        self._train_loop(self.kan2cde_net, train_data, test_data, epoch, device, lr, silence)

    def eval(self, test_data, device="cpu", save=False):
        return self._eval_loop(self.kan2cde_net, test_data, device=device)

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.kan2cde_net.state_dict(), filepath)
        logging.info("save parameters to %s", filepath)

    def load(self, filepath):
        self.kan2cde_net.load_state_dict(torch.load(filepath, map_location="cpu"))
        logging.info("load parameters from %s", filepath)

    def get_embeddings(self):
        return self.kan2cde_net.get_embeddings()


class KAN2CDE_QKAN(_BaseKAN2CDE):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model, num_branches=5):
        net = KAN2CDE_Net_QKAN(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
            num_branches=num_branches,
        )
        super().__init__(net=net, log_name=log_name, best_model=best_model)


class KAN2CDE_FastKAN(_BaseKAN2CDE):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model, num_branches=5):
        net = KAN2CDE_Net_FastKAN(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
            num_branches=num_branches,
        )
        super().__init__(net=net, log_name=log_name, best_model=best_model)


# =========================================================
# backward-compatible alias
# 默认仍然把 KAN2CDE 指向 QKAN 版，避免你旧代码直接崩
# =========================================================
class KAN2CDE(KAN2CDE_QKAN):
    pass
