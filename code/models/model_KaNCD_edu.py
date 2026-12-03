import os
import time
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, mean_squared_error

import torch
import torch.nn as nn
import torch.optim as optim

from EduCDM_local import CDM
from EduCDM import KaNCD as EduKaNCD


class KaNCD(CDM):
    """
    EduCDM KaNCD wrapper for the existing main_new.py framework.

    This class uses EduCDM.KaNCD and its original net, but exposes the same
    engineering interface as the local model_KaNCD.KaNCD:
        - batch format: user_id, item_id, knowledge_emb, y
        - train(..., early_stop, patience, min_delta, monitor)
        - eval(...) -> auc, accuracy, rmse
        - save/load/get_embeddings

    warm_item_mask / cold_student_mask / *_base_mode are accepted only to keep
    constructor compatibility with the local engineering interface. They are not
    used because vanilla EduCDM.KaNCD does not implement these cold-start masks.
    """

    def __init__(
        self,
        knowledge_n,
        exer_n,
        student_n,
        log_name,
        best_model,
        warm_item_mask=None,
        item_base_mode="normal",
        cold_student_mask=None,
        student_base_mode="normal",
        mf_type="gmf",
        dim=None,
    ):
        super().__init__()
        self.knowledge_n = int(knowledge_n)
        self.exer_n = int(exer_n)
        self.student_n = int(student_n)
        self.log_name = log_name
        self.best_model = best_model
        self.mf_type = mf_type
        self.dim = int(dim) if dim is not None else int(knowledge_n)
        self.item_base_mode = item_base_mode
        self.student_base_mode = student_base_mode

        # EduCDM KaNCD signature: KaNCD(exer_n=..., student_n=..., knowledge_n=..., mf_type=..., dim=...)
        self.cdm = EduKaNCD(
            exer_n=self.exer_n,
            student_n=self.student_n,
            knowledge_n=self.knowledge_n,
            mf_type=self.mf_type,
            dim=self.dim,
        )
        self.net = self.cdm.net

        if warm_item_mask is not None or cold_student_mask is not None or item_base_mode != "normal" or student_base_mode != "normal":
            self._write_log(
                "[WARN] EduCDM KaNCD does not support warm/cold mask base modes; "
                "these constructor arguments were accepted for interface compatibility and ignored."
            )

    def _sync_net(self):
        self.cdm.net = self.net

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

        self.net = self.net.to(device)
        self._sync_net()

        loss_function = nn.BCELoss()
        optimizer = optim.Adam(self.net.parameters(), lr=lr)

        best_metric = None
        best_epoch = -1
        bad_count = 0
        last_time = time.time()

        if early_stop:
            self._write_log(
                f"Early stopping enabled: monitor={monitor}, patience={patience}, min_delta={min_delta}"
            )

        for epoch_i in range(epoch):
            self.net.train()
            epoch_losses = []

            for batch_data in tqdm(train_data, f"Epoch {epoch_i + 1}/{epoch}", disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                pred = self.net(user_id, item_id, knowledge_emb).view(-1)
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

        self.net = self.net.to(device)
        self._sync_net()
        self.net.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in tqdm(test_data, name, disable=silence):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)

                pred = self.net(user_id, item_id, knowledge_emb).view(-1)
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
        torch.save(self.net.state_dict(), filepath)
        print(f"[INFO] EduCDM-KaNCD model saved to {filepath}")

    def load(self, filepath, load_feature_buffers=False):
        # load_feature_buffers accepted for interface compatibility with SEM models; ignored here.
        self.net.load_state_dict(torch.load(filepath, map_location="cpu"))
        self._sync_net()
        print(f"[INFO] EduCDM-KaNCD model loaded from {filepath}")

    def adapt_student_embeddings(
        self,
        support_data,
        device="cpu",
        lr=0.01,
        steps=20,
        init_cold_emb="zero",
        use_aux_loss=False,
    ):
        print("KaNCD few-shot cold adaptation started.")
        print(f"adapt_lr: {lr}, adapt_steps: {steps}")
        print(f"init_cold_emb: {init_cold_emb}")

        cold_student_ids = set()
        for batch_data in support_data:
            user_id, _, _, _ = batch_data
            for uid in user_id.tolist():
                cold_student_ids.add(int(uid))
        cold_student_ids = sorted(cold_student_ids)
        print(f"adapt_student_count: {len(cold_student_ids)}")

        cold_mask = torch.zeros(self.student_n, dtype=torch.float32)
        for uid in cold_student_ids:
            cold_mask[uid] = 1.0

        student_emb = self.net.student_emb
        with torch.no_grad():
            if init_cold_emb == "zero":
                for uid in cold_student_ids:
                    student_emb.weight.data[uid].zero_()
            elif init_cold_emb == "warm_mean":
                cold_set = set(cold_student_ids)
                warm_ids = [i for i in range(self.student_n) if i not in cold_set]
                warm_mean = student_emb.weight.data[warm_ids].mean(dim=0)
                for uid in cold_student_ids:
                    student_emb.weight.data[uid].copy_(warm_mean)
            # "current": keep existing values

        for param in self.net.parameters():
            param.requires_grad = False
        student_emb.weight.requires_grad = True

        self.net = self.net.to(device)
        self._sync_net()
        cold_mask = cold_mask.to(device)

        optimizer = torch.optim.Adam([student_emb.weight], lr=lr)
        loss_fn = torch.nn.BCELoss()

        for step in range(steps):
            step_losses = []
            for batch_data in tqdm(support_data, f"Cold Adapt Step {step}"):
                user_id, item_id, knowledge_emb, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                knowledge_emb = knowledge_emb.to(device)
                y = (y > 0.5).float().to(device)

                self.net.train()
                pred = self.net(user_id, item_id, knowledge_emb).view(-1)
                loss = loss_fn(pred, y)

                optimizer.zero_grad()
                loss.backward()

                if student_emb.weight.grad is not None:
                    student_emb.weight.grad.data.mul_(cold_mask.unsqueeze(-1))

                optimizer.step()
                step_losses.append(float(loss.item()))

            print(f"[Cold Adapt Step {step}] loss={float(np.mean(step_losses)):.6f}")

        for param in self.net.parameters():
            param.requires_grad = True

        self.student_base_mode = "normal"
        print("KaNCD few-shot cold adaptation finished.")

    def get_embeddings(self):
        if hasattr(self.net, "get_embeddings"):
            return self.net.get_embeddings()
        return self.net.student_emb


KaNCD_edu = KaNCD
