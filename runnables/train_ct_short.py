import sys
sys.path.insert(0, '.')

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.utilities.seed import seed_everything

from src.data import SyntheticCancerDatasetCollection
from src.models.ct import CT
from src.models.utils import AlphaRise, resolve_trainer_device


if not hasattr(np, "Inf"):
    np.Inf = np.inf

torch.set_default_dtype(torch.double)
logger = logging.getLogger(__name__)


class ShortCT(CT):
    def validation_step(self, batch, batch_idx):
        treatment_pred, outcome_pred, _ = self(batch)

        if self.balancing == "grad_reverse":
            bce_loss = self.bce_loss(treatment_pred, batch["current_treatments"].double(), kind="predict")
        elif self.balancing == "domain_confusion":
            bce_loss = self.bce_loss(treatment_pred, batch["current_treatments"].double(), kind="confuse")
        else:
            raise NotImplementedError()

        mse_loss = F.mse_loss(outcome_pred, batch["outputs"], reduce=False)
        bce_loss = (batch["active_entries"].squeeze(-1) * bce_loss).sum() / batch["active_entries"].sum()
        mse_loss = (batch["active_entries"] * mse_loss).sum() / batch["active_entries"].sum()
        val_loss = bce_loss + mse_loss

        self.log("val_loss", val_loss, on_epoch=True, on_step=False, prog_bar=True, sync_dist=False)
        self.log("val_bce_loss", bce_loss, on_epoch=True, on_step=False, sync_dist=False)
        self.log("val_mse_loss", mse_loss, on_epoch=True, on_step=False, sync_dist=False)
        return val_loss


def build_args():
    base = OmegaConf.load("config/config.yaml")
    dataset_cfg = OmegaConf.load("config/dataset/cancer_sim.yaml")
    model_cfg = OmegaConf.load("config/backbone/ct.yaml")
    args = OmegaConf.merge(base, dataset_cfg, model_cfg)
    OmegaConf.set_struct(args, False)

    args.dataset.max_seq_length = 4
    args.dataset.projection_horizon = 2
    args.dataset.num_patients = {"train": 10000, "val": 1000, "test": 2000}
    args.dataset.coeff = 1.0
    args.dataset.seed = 10
    args.dataset.treatment_mode = "multiclass"

    args.exp.seed = 10
    args.exp.max_epochs = 100
    args.exp.logging = False
    args.exp.gpus = 0
    args.exp.weights_ema = True
    args.exp.alpha = 0.01
    args.exp.beta = 0.99
    args.exp.balancing = "domain_confusion"
    args.exp.update_alpha = False

    args.model.multi.max_seq_length = args.dataset.max_seq_length + args.dataset.projection_horizon
    args.model.multi.seq_hidden_units = 16
    args.model.multi.br_size = 12
    args.model.multi.fc_hidden_units = 24
    args.model.multi.dropout_rate = 0.1
    args.model.multi.num_layer = 1
    args.model.multi.num_heads = 2
    args.model.multi.batch_size = 128
    args.model.multi.max_grad_norm = 1.0
    args.model.multi.optimizer.learning_rate = 0.001
    args.model.multi.optimizer.weight_decay = 0.0
    args.model.multi.optimizer.lr_scheduler = False
    args.model.multi.augment_with_masked_vitals = False

    args.model.dim_treatments = 4
    args.model.dim_vitals = 0
    args.model.dim_static_features = 1
    args.model.dim_outcomes = 1

    return args


def main():
    args = build_args()
    seed_everything(args.exp.seed)

    dataset_collection = SyntheticCancerDatasetCollection(**OmegaConf.to_container(args.dataset, resolve=True))
    dataset_collection.process_data_multi()
    args.model.dim_outcomes = dataset_collection.train_f.data["outputs"].shape[-1]
    args.model.dim_treatments = dataset_collection.train_f.data["current_treatments"].shape[-1]
    args.model.dim_vitals = dataset_collection.train_f.data["vitals"].shape[-1] if dataset_collection.has_vitals else 0
    args.model.dim_static_features = dataset_collection.train_f.data["static_features"].shape[-1]

    model = ShortCT(
        args,
        dataset_collection,
        autoregressive=True,
        has_vitals=False,
        projection_horizon=2,
    ).double()

    output_dir = Path("outputs/ct_short")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(output_dir),
        filename="best-{epoch:03d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )

    trainer = Trainer(
        max_epochs=args.exp.max_epochs,
        callbacks=[AlphaRise(rate=args.exp.alpha_rate), checkpoint_callback],
        deterministic=True,
        logger=False,
        checkpoint_callback=True,
        terminate_on_nan=True,
        gradient_clip_val=args.model.multi.max_grad_norm,
        **resolve_trainer_device(args, logger),
    )
    trainer.fit(model)

    best_path_file = output_dir / "best_ckpt_path.txt"
    best_model_path = str(Path(checkpoint_callback.best_model_path).resolve())
    best_path_file.write_text(best_model_path + "\n")
    print(f"Best checkpoint: {best_model_path}")
    print(f"Saved checkpoint path to {best_path_file}")


if __name__ == "__main__":
    main()
