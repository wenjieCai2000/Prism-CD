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


class PosLinear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)


class NCDNet(nn.Module):
    def __init__(self, knowledge_n, exer_n, student_n):
        super().__init__()
        self.knowledge_dim = int(knowledge_n)
        self.exer_n = int(exer_n)
        self.emb_num = int(student_n)
        self.stu_dim = self.knowledge_dim

        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1 = 512
        self.prednet_len2 = 256

        self.student_emb = nn.Embedding(self.emb_num, self.stu_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_difficulty = nn.Embedding(self.exer_n, 1)

        self.prednet_full1 = PosLinear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_normal_(param)

    def forward(self, stu_id, input_exercise, input_knowledge_point):
        stu_emb = self.student_emb(stu_id)
        stat_emb = torch.sigmoid(stu_emb)

        k_difficulty = torch.sigmoid(self.k_difficulty(input_exercise))
        e_difficulty = torch.sigmoid(self.e_difficulty(input_exercise))

        input_x = input_knowledge_point * (stat_emb - k_difficulty) * e_difficulty
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        output = torch.sigmoid(self.prednet_full3(input_x)).view(-1)

        return output

    def get_embeddings(self):
        return self.student_emb


class NCD(CDM):
    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model):
        super().__init__()
        self.ncdm_net = NCDNet(knowledge_n, exer_n, student_n)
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
        lr=0.002,
        silence=False,
        early_stop=False,
        patience=5,
        min_delta=1e-4,
        monitor="auc"
    ):
        monitor = monitor.lower()
        if monitor not in ["auc", "accuracy", "rmse"]:
            raise ValueError(f"Unsupported monitor metric: {monitor}")

        if early_stop and test_data is None:
            self._write_log("[WARN] early_stop=True but validation data is None, early stopping disabled.")
            early_stop = False

        last_time = time.time()
        best_metric = None
        best_epoch = -1
        bad_count = 0

        self.ncdm_net = self.ncdm_net.to(device)
        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.ncdm_net.parameters(), lr=lr)

        if early_stop:
            self._write_log(
                f"Early stopping enabled: monitor={monitor}, "
                f"patience={patience}, min_delta={min_delta}"
            )

        for epoch_i in range(epoch):
            self.ncdm_net.train()
            epoch_losses = []

            for batch_data in tqdm(train_data, f"Epoch {epoch_i + 1}/{epoch}", disable=silence):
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
            loss_m = float(np.mean(epoch_losses)) if epoch_losses else 0.0

            self._write_log(
                f"[Epoch {epoch_i + 1}/{epoch}] "
                f"loss={loss_m:.6f} time={now - last_time:.2f}s"
            )
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(
                    test_data,
                    device=device,
                    save=False,
                    name="Valid",
                    silence=silence
                )

                current_metric = self._get_monitor_value(auc, accuracy, rmse, monitor)
                self._write_log(
                    "[Epoch %d/%d] valid auc: %.6f, accuracy: %.6f, rmse: %.6f, %s: %.6f"
                    % (epoch_i + 1, epoch, auc, accuracy, rmse, monitor, current_metric)
                )

                if self._is_better(current_metric, best_metric, monitor, min_delta):
                    best_metric = current_metric
                    best_epoch = epoch_i + 1
                    bad_count = 0
                    self._write_log(
                        f"Update best model! best_epoch={best_epoch}, best_{monitor}={best_metric:.6f}"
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

    def eval(self, test_data, device="cpu", save=False, name="Eval", silence=False):
        if save and name == "Eval":
            name = "Test"

        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.eval()

        y_true, y_pred = [], []

        with torch.no_grad():
            for batch_data in tqdm(test_data, name, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data

                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                pred = self.ncdm_net(user_id, item_id, knowledge_emb)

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
            f.write("%s auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (name, auc, acc, rmse))

        return auc, acc, rmse

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.ncdm_net.state_dict(), filepath)
        print(f"[INFO] NCD model saved to {filepath}")

    def load(self, filepath):
        self.ncdm_net.load_state_dict(torch.load(filepath, map_location="cpu"))
        print(f"[INFO] NCD model loaded from {filepath}")

    def get_embeddings(self):
        return self.ncdm_net.get_embeddings()
