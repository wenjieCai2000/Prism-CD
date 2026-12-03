import os
import time
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error

import torch
import torch.nn as nn
import torch.optim as optim

from EduCDM_local import CDM
from EduCDM import NCDM as EduNCDM


class NCD(CDM):
    """
    EduCDM NCDM wrapper for the existing main_new.py framework.

    This class uses EduCDM.NCDM and its original ncdm_net, but exposes the
    same engineering interface as the local model_NCD.NCD:
        - batch format: user_id, item_id, knowledge_emb, y
        - train(..., early_stop, patience, min_delta, monitor)
        - eval(...) -> auc, accuracy, rmse
        - save/load/get_embeddings
    """

    def __init__(self, knowledge_n, exer_n, student_n, log_name, best_model):
        super().__init__()
        self.knowledge_n = int(knowledge_n)
        self.exer_n = int(exer_n)
        self.student_n = int(student_n)
        self.log_name = log_name
        self.best_model = best_model

        # EduCDM NCDM signature: NCDM(knowledge_n, exer_n, student_n)
        self.cdm = EduNCDM(self.knowledge_n, self.exer_n, self.student_n)
        self.ncdm_net = self.cdm.ncdm_net

    def _sync_net(self):
        self.cdm.ncdm_net = self.ncdm_net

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
        monitor="auc",
    ):
        monitor = monitor.lower()
        if monitor not in ["auc", "accuracy", "rmse"]:
            raise ValueError(f"Unsupported monitor metric: {monitor}")
        if patience < 1:
            raise ValueError(f"patience should be >= 1, got {patience}")
        if early_stop and test_data is None:
            self._write_log("[WARN] early_stop=True but validation data is None, early stopping disabled.")
            early_stop = False

        self.ncdm_net = self.ncdm_net.to(device)
        self._sync_net()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.ncdm_net.parameters(), lr=lr)

        best_metric = None
        best_epoch = -1
        bad_count = 0
        last_time = time.time()

        if early_stop:
            self._write_log(
                f"Early stopping enabled: monitor={monitor}, patience={patience}, min_delta={min_delta}"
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

                pred = self.ncdm_net(user_id, item_id, knowledge_emb).view(-1)
                loss = loss_function(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_losses.append(float(loss.detach().cpu().item()))

            now = time.time()
            mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            self._write_log(
                f"[Epoch {epoch_i + 1}/{epoch}] loss={mean_loss:.6f} time={now - last_time:.2f}s"
            )
            last_time = now

            if test_data is not None:
                auc, accuracy, rmse = self.eval(
                    test_data,
                    device=device,
                    save=False,
                    name="Valid",
                    silence=silence,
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
        self._sync_net()
        self.ncdm_net.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, name, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                pred = self.ncdm_net(user_id, item_id, knowledge_emb).view(-1)
                y_pred.extend(pred.detach().cpu().reshape(-1).tolist())
                y_true.extend(y.detach().cpu().reshape(-1).tolist())

        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred, dtype=np.float32)
        y_true_bin = (y_true_arr >= 0.5).astype(np.int32)

        if len(np.unique(y_true_bin)) < 2:
            auc = 0.5
        else:
            auc = roc_auc_score(y_true_bin, y_pred_arr)

        rmse = float(np.sqrt(mean_squared_error(y_true_bin, y_pred_arr)))
        y_pred_bin = (y_pred_arr >= 0.5).astype(np.int32)
        accuracy = float((y_true_bin == y_pred_bin).mean())

        with open(self.log_name, "a", encoding="utf-8") as f:
            f.write("%s auc: %.6f, accuracy: %.6f, rmse: %.6f\n" % (name, auc, accuracy, rmse))

        return auc, accuracy, rmse

    def save(self, filepath):
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        torch.save(self.ncdm_net.state_dict(), filepath)
        print(f"[INFO] EduCDM-NCDM model saved to {filepath}")

    def load(self, filepath):
        self.ncdm_net.load_state_dict(torch.load(filepath, map_location="cpu"))
        self._sync_net()
        print(f"[INFO] EduCDM-NCDM model loaded from {filepath}")

    def get_embeddings(self):
        if hasattr(self.ncdm_net, "get_embeddings"):
            return self.ncdm_net.get_embeddings()
        return self.ncdm_net.student_emb


NCDM_edu = NCD
