import os
from pathlib import Path


class WandbLogger:
    def __init__(
        self,
        project,
        output_dir=None,
        name=None,
        entity=None,
        group=None,
        tags=None,
        mode="online",
        job_type="train",
        config=None,
        run_id=None,
        resume="allow",
    ):
        import wandb

        self._wandb = wandb
        run_name = name or (Path(output_dir).name if output_dir else None)
        if output_dir:
            os.environ.setdefault("WANDB_DIR", str(output_dir))
        self._run = wandb.init(
            project=project,
            dir=str(output_dir) if output_dir else None,
            settings=wandb.Settings(symlink=False),
            name=run_name,
            entity=entity,
            group=group,
            tags=tags,
            mode=mode,
            job_type=job_type,
            config=config,
            id=run_id,
            resume=resume,
        )
        self._run.define_metric("train/global_step")
        self._run.define_metric("epoch")
        self._run.define_metric("Loss/*", step_metric="train/global_step")
        self._run.define_metric("Lr/*", step_metric="train/global_step")
        self._run.define_metric("Train/*", step_metric="epoch")
        self._run.define_metric("Val/*", step_metric="epoch")

    @staticmethod
    def _to_scalar(value):
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "item"):
            try:
                return value.item()
            except (ValueError, RuntimeError):
                return value
        return value

    def log_scalars(self, metrics, prefix=None, step=None, step_metric=None):
        payload = {}
        for key, value in metrics.items():
            name = f"{prefix}/{key}" if prefix else key
            if isinstance(value, (list, tuple)):
                for idx, item in enumerate(value):
                    payload[f"{name}_{idx}"] = self._to_scalar(item)
            else:
                payload[name] = self._to_scalar(value)

        if not payload:
            return
        if step_metric is not None and step is not None:
            payload[step_metric] = step
        self._run.log(payload)

    def log_images(self, tag, images, step=None, step_metric=None):
        if not images:
            return

        payload = {
            tag: [
                image if isinstance(image, self._wandb.Image) else self._wandb.Image(image)
                for image in images
            ]
        }
        if step_metric is not None and step is not None:
            payload[step_metric] = step
        self._run.log(payload)

    def log_text(self, tag, text):
        self._run.summary[tag] = text

    def log_summary(self, metrics):
        for key, value in metrics.items():
            self._run.summary[key] = self._to_scalar(value)

    def close(self):
        if self._run is not None:
            self._run.finish()
