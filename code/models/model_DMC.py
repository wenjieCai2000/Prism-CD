import os
import time
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error

import torch
import torch.nn as nn
import torch.optim as optim

from EduCDM_local import CDM


# =========================
# Component Networks
# =========================

class ComponentNet(nn.Module):
    def __init__(self, input_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):
        return self.net(x).view(-1)


class GatingNet(nn.Module):
    def __init__(self, input_dim, n_components=3, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_components)
        )

    def forward(self, x):
        return torch.softmax(self.net(x), dim=-1)


# =========================
# DMC Backbone
# =========================

class DMCNet_strict(nn.Module):
    def __init__(self, knowledge_n, exer_n, student_n, dim):
        super().__init__()

        self.knowledge_n = knowledge_n
        self.emb_dim = dim

        # ===== embeddings =====
        self.student_emb = nn.Embedding(student_n, dim)
        self.item_emb = nn.Embedding(exer_n, dim)
        self.knowledge_emb = nn.Parameter(torch.randn(knowledge_n, dim))

        # ===== component networks =====
        input_dim = dim * 2 + knowledge_n

        self.comp_student = ComponentNet(input_dim)
        self.comp_item = ComponentNet(input_dim)
        self.comp_interaction = ComponentNet(input_dim)

        # ===== gating =====
        gate_input_dim = dim * 2
        self.gate = GatingNet(gate_input_dim, n_components=3)

    def forward(self, stu, item, q):
        bs = stu.size(0)

        stu_emb = self.student_emb(stu)
        item_emb = self.item_emb(item)

        # ===== knowledge interaction =====
        stu_expand = stu_emb.unsqueeze(1).repeat(1, self.knowledge_n, 1)
        item_expand = item_emb.unsqueeze(1).repeat(1, self.knowledge_n, 1)
        k_expand = self.knowledge_emb.unsqueeze(0).repeat(bs, 1, 1)

        interaction = (stu_expand * k_expand).sum(-1)
        difficulty = (item_expand * k_expand).sum(-1)

        x = torch.cat([interaction, difficulty, q], dim=-1)

        # ===== components =====
        comp1 = self.comp_student(x)
        comp2 = self.comp_item(x)
        comp3 = self.comp_interaction(x)

        comps = torch.stack([comp1, comp2, comp3], dim=-1)

        # ===== gating =====
        gate_input = torch.cat([stu_emb, item_emb], dim=-1)
        weights = self.gate(gate_input)

        # ===== fusion =====
        output = (weights * comps).sum(dim=-1)

        return torch.sigmoid(output)


# =========================
# Wrapper
# =========================

class DMC_STRICT(CDM):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model, dim=None):
        super().__init__()

        dim = dim if dim else knowledge_n

        self.net = DMCNet_strict(
            knowledge_n=knowledge_n,
            exer_n=exer_n,
            student_n=student_n,
            dim=dim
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
        lr=1e-3,
        silence=False,
        early_stop=False,
        patience=5,
        min_delta=1e-4,
        monitor="auc"
    ):
        """
        train_data: 训练集
        test_data: 验证集，主函数里传 valid_set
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

        self.net = self.net.to(device)

        optimizer = optim.Adam(self.net.parameters(), lr=lr)
        loss_fn = nn.BCELoss()

        best_metric = None
        best_epoch = -1
        bad_count = 0
        last_time = time.time()

        if early_stop:
            self._write_log(
                f"Early stopping enabled: monitor={monitor}, "
                f"patience={patience}, min_delta={min_delta}"
            )

        for ep in range(epoch):
            self.net.train()
            losses = []

            for batch in tqdm(
                train_data,
                f"Epoch {ep + 1}/{epoch}",
                disable=silence
            ):
                u, i, q, y = batch

                u = u.to(device)
                i = i.to(device)
                q = q.to(device)
                y = (y > 0.5).float().to(device)

                pred = self.net(u, i, q)
                loss = loss_fn(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                losses.append(float(loss.detach().cpu().item()))

            now = time.time()
            mean_loss = float(np.mean(losses)) if losses else 0.0

            self._write_log(
                f"[Epoch {ep + 1}/{epoch}] "
                f"loss={mean_loss:.6f} time={now - last_time:.2f}s"
            )

            last_time = now

            if test_data is not None:
                auc, acc, rmse = self.eval(
                    test_data,
                    device=device,
                    save=False,
                    name="Valid",
                    silence=silence
                )

                current_metric = self._get_monitor_value(
                    auc,
                    acc,
                    rmse,
                    monitor
                )

                self._write_log(
                    "[Epoch %d/%d] valid auc: %.6f, accuracy: %.6f, rmse: %.6f, %s: %.6f"
                    % (
                        ep + 1,
                        epoch,
                        auc,
                        acc,
                        rmse,
                        monitor,
                        current_metric
                    )
                )

                if self._is_better(current_metric, best_metric, monitor, min_delta):
                    best_metric = current_metric
                    best_epoch = ep + 1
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
                            f"Early stopped at epoch {ep + 1}. "
                            f"best_epoch={best_epoch}, best_{monitor}={best_metric:.6f}"
                        )
                        break

                self.net.train()

    def eval(self, data, device="cpu", save=False, name="Eval", silence=False):
        if save and name == "Eval":
            name = "Test"

        self.net = self.net.to(device)
        self.net.eval()

        y_true, y_pred = [], []

        with torch.no_grad():
            for batch in tqdm(data, name, disable=silence):
                u, i, q, y = batch

                pred = self.net(
                    u.to(device),
                    i.to(device),
                    q.to(device)
                )

                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())

        y_true_bin = (np.array(y_true) >= 0.5).astype(np.int32)
        y_pred_arr = np.array(y_pred, dtype=np.float32)

        if len(np.unique(y_true_bin)) < 2:
            auc = 0.5
        else:
            auc = roc_auc_score(y_true_bin, y_pred_arr)

        rmse = float(np.sqrt(mean_squared_error(y_true_bin, y_pred_arr)))

        y_pred_bin = (y_pred_arr >= 0.5).astype(np.int32)
        acc = float((y_pred_bin == y_true_bin).mean())

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("%s auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (name, auc, acc, rmse))

        return auc, acc, rmse

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.net.state_dict(), path)
        print(f"[INFO] DMC_STRICT model saved to {path}")

    def load(self, path):
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"[INFO] DMC_STRICT model loaded from {path}")
