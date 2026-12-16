import datetime
import json
import math
import time
from pathlib import Path

import torch

from ..misc import dist_utils
from ..solver._solver import BaseSolver
from ..solver.ec_engine import train_one_epoch
from .checkpoint import checkpoint_sha256, prepare_ecdet_transfer_state
from .engine import evaluate
from .reporting import (
    select_train_wandb_metrics,
    select_val_wandb_metrics,
    select_wandb_summary_metrics,
    should_log_validation_images,
)


@torch.no_grad()
def evaluate_holdout(model, evaluator, loader, device):
    model.eval()
    evaluator.reset()
    for samples, targets in loader:
        evaluator(model(samples.to(device)), targets)
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    metrics = evaluator.get_metrics()
    if metrics["total_images"] != len(loader.dataset) or not metrics["total_gt"]:
        raise RuntimeError("Incomplete or empty validation set")
    if not math.isfinite(metrics["selection_score"]):
        raise RuntimeError("Invalid selection score")
    evaluator.summarize()
    return metrics


class GazeSolver(BaseSolver):
    _ECDET_TUNING_POLICY = "ecdet_to_edgegaze"

    def _uses_ecdet_tuning_policy(self):
        return (
            self.cfg.yaml_cfg.get("tuning_policy")
            == self._ECDET_TUNING_POLICY
        )

    def _setup(self):
        if (
            self._uses_ecdet_tuning_policy()
            and self.cfg.tuning
            and self.cfg.resume
        ):
            raise ValueError(
                "ecdet_to_edgegaze tuning and resume checkpoints are mutually "
                "exclusive"
            )
        if (
            self._uses_ecdet_tuning_policy()
            and not self.cfg.tuning
            and not self.cfg.resume
        ):
            raise ValueError(
                "tuning_policy=ecdet_to_edgegaze requires --tuning/-t "
                "or a resume checkpoint"
            )

        super()._setup()

        if (
            not self._uses_ecdet_tuning_policy()
            or not self.cfg.tuning
            or not dist_utils.is_main_process()
        ):
            return

        report_text = json.dumps(self.pretrain_load_report, indent=2, sort_keys=True)
        (self.output_dir / "pretrain_load_report.json").write_text(
            report_text + "\n",
            encoding="utf-8",
        )
        if self.writer:
            self.writer.log_text("pretrain_load_report", report_text)

    def load_tuning_state(self, path: str):
        if not self._uses_ecdet_tuning_policy():
            return super().load_tuning_state(path)
        if path.startswith("http"):
            raise ValueError(
                "ecdet_to_edgegaze requires a local checkpoint so its SHA256 "
                "can be verified"
            )

        checkpoint_path = Path(path).resolve()
        actual_sha256 = checkpoint_sha256(checkpoint_path)
        expected_sha256 = self.cfg.yaml_cfg.get("tuning_expected_sha256")
        if not expected_sha256:
            raise ValueError(
                "ecdet_to_edgegaze requires tuning_expected_sha256"
            )
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"Checkpoint SHA256 mismatch for {checkpoint_path}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )

        checkpoint = self._load_local_checkpoint(str(checkpoint_path))
        if "model" not in checkpoint:
            raise KeyError(
                "ECDet tuning checkpoint must contain a top-level 'model' state"
            )

        module = dist_utils.de_parallel(self.model)
        transfer_state, report = prepare_ecdet_transfer_state(
            module.state_dict(),
            checkpoint["model"],
        )
        incompatible = module.load_state_dict(transfer_state, strict=False)
        expected_missing = set(report["reset_score_dn_keys"])
        expected_missing.update(report["regenerated_buffer_keys"])
        expected_missing.update(report["new_gaze_keys"])
        if set(incompatible.missing_keys) != expected_missing:
            raise RuntimeError(
                "Unexpected missing keys after ECDet transfer: "
                f"{sorted(set(incompatible.missing_keys) ^ expected_missing)}"
            )
        if incompatible.unexpected_keys:
            raise RuntimeError(
                "Unexpected keys after ECDet transfer: "
                f"{sorted(incompatible.unexpected_keys)}"
            )

        report.update(
            {
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": actual_sha256,
                "state_key": "model",
                "tuning_policy": self._ECDET_TUNING_POLICY,
            }
        )
        self.pretrain_load_report = report

        if dist_utils.is_main_process():
            print(
                "ECDet-to-EdgeGaze transfer: "
                f"loaded={report['loaded_tensor_count']}, "
                f"reset_score_dn={report['reset_score_dn_count']}, "
                f"regenerated_buffers={report['regenerated_buffer_count']}, "
                f"new_gaze={report['new_gaze_tensor_count']}"
            )

    def _initialize_best_tracking(self):
        self.best_metric_name = getattr(
            self.cfg,
            "best_metric",
            "gaze_heatmap_auc",
        )
        self.best_metric_mode = getattr(self.cfg, "best_metric_mode", "max")
        if self.best_metric_mode not in ("min", "max"):
            raise ValueError("best_metric_mode must be 'min' or 'max'")
        self.best_value = (
            float("-inf") if self.best_metric_mode == "max" else float("inf")
        )
        self._best_state_loaded = False

    def state_dict(self):
        state = super().state_dict()
        state["ablation"] = self.cfg.yaml_cfg.get("ablation", "full")
        state["selection"] = self.cfg.yaml_cfg.get("selection", "validation")
        state["gaze_best"] = {
            "metric": self.best_metric_name,
            "mode": self.best_metric_mode,
            "value": self.best_value,
        }
        return state

    def load_state_dict(self, state):
        for key in ("ablation", "selection"):
            if key in state and state[key] != self.cfg.yaml_cfg.get(key):
                raise ValueError(f"Cannot resume with different {key}")
        super().load_state_dict(state)
        saved_best = state.get("gaze_best")
        if not saved_best:
            return
        if (
            saved_best.get("metric") != self.best_metric_name
            or saved_best.get("mode") != self.best_metric_mode
        ):
            print("Ignore checkpoint best value because the configured metric changed")
            return
        self.best_value = float(saved_best["value"])
        self._best_state_loaded = True

    def _restore_best_from_metrics(self):
        if self._best_state_loaded or self.last_epoch < 0:
            return

        log_paths = [
            self.output_dir / "metrics.jsonl",
            self.output_dir / "log.txt",
        ]
        resume = getattr(self.cfg, "resume", None)
        if resume and not str(resume).startswith("http"):
            resume_dir = Path(resume).parent
            log_paths.extend(
                (resume_dir / "metrics.jsonl", resume_dir / "log.txt")
            )

        metric_key = f"val_{self.best_metric_name}"
        values = []
        for log_path in dict.fromkeys(log_paths):
            if not log_path.is_file():
                continue
            with log_path.open() as log_file:
                for line in log_file:
                    try:
                        record = json.loads(line)
                        value = float(record[metric_key])
                        epoch = int(record["epoch"])
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                        continue
                    if epoch <= self.last_epoch and math.isfinite(value):
                        values.append(value)

        if values:
            self.best_value = (
                max(values) if self.best_metric_mode == "max" else min(values)
            )
            self._best_state_loaded = True
            print(
                f"Restore {self.best_metric_name} best value "
                f"{self.best_value:.6f} from metrics"
            )

    def _write_metrics(self, metrics):
        with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")

    def fit(self):
        self._initialize_best_tracking()
        self.train()
        self._restore_best_from_metrics()
        args = self.cfg

        n_parameters = sum(parameter.numel() for parameter in self.model.parameters())
        print("-" * 42 + "Start training" + "-" * 43)

        start_time = time.time()
        start_epoch = self.last_epoch + 1

        for epoch in range(start_epoch, args.epochs):
            model_module = dist_utils.de_model(self.model)
            freeze_epoch = self.cfg.yaml_cfg.get("detection_freeze_epoch", None)
            if freeze_epoch is not None:
                model_module.set_detection_path_frozen(epoch >= freeze_epoch)

            self.criterion.matcher.set_epoch(epoch)
            self.evaluator.set_epoch(epoch)

            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            train_stats = train_one_epoch(
                False,
                self.lr_scheduler,
                self.model,
                self.criterion,
                self.train_dataloader,
                self.optimizer,
                self.device,
                epoch,
                max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                ema=self.ema,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
                limit_train_batches=self.cfg.yaml_cfg.get('limit_train_batches', 1.0),
            )

            if self.lr_scheduler is not None:
                if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                    self.lr_scheduler.step()

            self.last_epoch += 1

            module = self.ema.module if self.ema else self.model
            val_stats = evaluate_holdout(module, self.evaluator, self.val_dataloader, self.device)

            if self.writer and dist_utils.is_main_process():
                self.writer.log_scalars(
                    select_train_wandb_metrics(train_stats),
                    prefix="Train",
                    step=epoch,
                    step_metric="epoch",
                )
                self.writer.log_scalars(
                    select_val_wandb_metrics(
                        val_stats,
                        best_metric=self.best_metric_name,
                    ),
                    prefix="Val",
                    step=epoch,
                    step_metric="epoch",
                )
                self.writer.log_summary(select_wandb_summary_metrics(val_stats))

            metric_value = val_stats.get(self.best_metric_name)
            if metric_value is not None and math.isfinite(metric_value):
                is_better = (
                    metric_value > self.best_value
                    if self.best_metric_mode == "max"
                    else metric_value < self.best_value
                )
                if is_better:
                    self.best_value = metric_value
                    if self.output_dir:
                        dist_utils.save_on_master(self.state_dict(), self.output_dir / "best.pth")
                    if self.writer and dist_utils.is_main_process():
                        self.writer.log_summary(
                            {
                                "best_metric": self.best_metric_name,
                                "best_value": self.best_value,
                                "best_epoch": epoch,
                            }
                        )

            if self.output_dir:
                checkpoint_paths = [self.output_dir / "last.pth"]
                if args.checkpoint_freq and (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"val_{k}": v for k, v in val_stats.items()},
                "epoch": epoch,
                "n_parameters": n_parameters,
            }

            if self.output_dir and dist_utils.is_main_process():
                self._write_metrics(log_stats)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f"Training time {total_time_str}")

    def val(self):
        self._initialize_best_tracking()
        self.eval()

        epoch = self.last_epoch if self.last_epoch >= 0 else 0
        self.criterion.matcher.set_epoch(epoch)
        self.evaluator.set_epoch(epoch)

        module = self.ema.module if self.ema else self.model
        val_stats = evaluate(
            module,
            self.criterion,
            self.evaluator,
            self.val_dataloader,
            self.device,
            writer=self.writer,
            epoch=epoch,
            visualization_cfg=(self.cfg.wandb or {}) if self.writer else None,
            log_visualizations=False,
            header="Evaluation:",
        )

        print(val_stats)
        if self.output_dir and dist_utils.is_main_process():
            # Test-only runs never reach _write_metrics; persist the numbers so
            # batch evaluations can be collected without parsing console.log.
            payload = {
                key: (float(value) if isinstance(value, (int, float)) else value)
                for key, value in val_stats.items()
            }
            payload["checkpoint"] = str(self.cfg.resume) if self.cfg.resume else None
            payload["epoch"] = int(epoch)
            (self.output_dir / "eval_metrics.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return val_stats
