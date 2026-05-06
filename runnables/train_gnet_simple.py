import sys
sys.path.insert(0, '.')

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.utilities.seed import seed_everything

from src.data.simple_sim.dataset import SimpleDGPDataset, SimpleDGPDatasetCollection
from src.data.simple_sim.dgp import compute_counterfactuals
from src.models.gnet import GNet
from src.models.utils import resolve_trainer_device


if not hasattr(np, "Inf"):
    np.Inf = np.inf

torch.set_default_dtype(torch.double)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["sin", "linear"], default="linear")
    return parser.parse_args()


def variant_suffix(variant):
    return "" if variant == "sin" else f"_{variant}"


def build_simple_dataset_csv(dataset):
    data = dataset.data
    cf = compute_counterfactuals(data["X0"], data["E1"], data["EY"], variant=dataset.variant, **dataset.params)
    N = data["X0"].shape[0]
    A0 = data["A0"].astype(int)
    A1 = data["A1"].astype(int)

    rows = {
        "ID": np.arange(N),
        "X0": data["X0"],
        "A0": A0,
        "X1": data["X1"],
        "A1": A1,
        "Y": data["Y"],
        "factual_combo": A0 * 2 + A1,
        "Y_a00": cf["Y_cf"][:, 0, 0],
        "Y_a01": cf["Y_cf"][:, 0, 1],
        "Y_a10": cf["Y_cf"][:, 1, 0],
        "Y_a11": cf["Y_cf"][:, 1, 1],
        "X1_a0": cf["X1_cf"][:, 0],
        "X1_a1": cf["X1_cf"][:, 1],
    }
    columns = [
        "ID", "X0", "A0", "X1", "A1", "Y",
        "factual_combo",
        "Y_a00", "Y_a01", "Y_a10", "Y_a11",
        "X1_a0", "X1_a1",
    ]
    return pd.DataFrame(rows)[columns]


class ShortGNet(GNet):
    def validation_step(self, batch, batch_idx):
        outcome_next_vitals_pred = self(batch)
        outcome_pred = outcome_next_vitals_pred[:, :, :self.dim_outcome]
        outcome_mse_loss = F.mse_loss(outcome_pred, batch["outputs"], reduce=False)
        val_loss = (batch["active_entries"] * outcome_mse_loss).sum() / batch["active_entries"].sum()
        self.log("val_loss", val_loss, on_epoch=True, on_step=False, prog_bar=True, sync_dist=False)
        return val_loss


def build_args():
    base = OmegaConf.load("config/config.yaml")
    model_cfg = OmegaConf.load("config/backbone/gnet.yaml")
    args = OmegaConf.merge(base, model_cfg)
    OmegaConf.set_struct(args, False)

    args.exp.seed = 10
    args.exp.max_epochs = 100
    args.exp.logging = False
    args.exp.gpus = 0

    args.dataset.max_seq_length = 4
    args.dataset.projection_horizon = 2
    args.dataset.num_patients = {"train": 5000, "val": 500, "test": 1000}
    args.dataset.val_batch_size = 512
    args.dataset.treatment_mode = "multilabel"

    args.model.g_net.seq_hidden_units = 24
    args.model.g_net.num_layer = 1
    args.model.g_net.r_size = 18
    args.model.g_net.fc_hidden_units = 72
    args.model.g_net.optimizer.learning_rate = 0.01
    args.model.g_net.num_comp = 1
    args.model.g_net.mc_samples = 50
    args.model.g_net.dropout_rate = 0.1
    args.model.g_net.batch_size = 256
    args.model.g_net.comp_sizes = [1]
    args.model.g_net.fit_vitals = False

    args.model.dim_treatments = 1
    args.model.dim_vitals = 0
    args.model.dim_static_features = 1
    args.model.dim_outcomes = 1
    return args


def main():
    cli_args = parse_args()
    args = build_args()
    seed_everything(args.exp.seed)

    dataset_collection = SimpleDGPDatasetCollection(
        num_patients={"train": 5000, "val": 500, "test": 1000},
        seed=10,
        variant=cli_args.variant,
        treatment_mode="multilabel",
    )
    dataset_collection.process_data_multi()

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    suffix = variant_suffix(cli_args.variant)
    train_csv = data_dir / f"simple_train{suffix}.csv"
    test_csv = data_dir / f"simple_test{suffix}.csv"
    build_simple_dataset_csv(dataset_collection.train_f).to_csv(train_csv, index=False)
    print(f"Saved train CSV to {train_csv}")
    simple_test = SimpleDGPDataset(2000, "test", variant=cli_args.variant, seed=999, treatment_mode="multilabel")
    build_simple_dataset_csv(simple_test).to_csv(test_csv, index=False)
    print(f"Saved test CSV to {test_csv}")

    model = ShortGNet(
        args,
        dataset_collection,
        autoregressive=True,
        has_vitals=False,
        projection_horizon=2,
    ).double()

    output_dir = Path(f"outputs/gnet_simple{suffix}")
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
        callbacks=[checkpoint_callback],
        deterministic=True,
        logger=False,
        checkpoint_callback=True,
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
