import sys
sys.path.insert(0, '.')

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

from src.data import SyntheticCancerDatasetCollection
from src.data.cancer_sim.cancer_simulation import TUMOUR_DEATH_THRESHOLD, simulate_factual
from src.models.gnet import GNet
from src.models.utils import resolve_trainer_device


if not hasattr(np, "Inf"):
    np.Inf = np.inf

torch.set_default_dtype(torch.double)
logger = logging.getLogger(__name__)

_CHEMO_AMT = 5.0
_RADIO_AMT = 2.0
_DECAY     = 0.5                               # exp(-log(2) / half_life=1)
_COMBOS    = [(0, 0), (1, 0), (0, 1), (1, 1)]  # (chemo, radio) for combo ids 0-3
_EPS       = 1e-8


def build_dataset_csv(data, params) -> pd.DataFrame:
    """
    Build a flat CSV from a factual simulation data dict and patient params.
    Counterfactual outcomes are derived analytically by extracting the per-patient
    noise terms implied by the factual trajectory and replaying them with each
    counterfactual treatment assignment.
    """
    vol       = data['cancer_volume']       # (N, 4): Y0, X1, X2, Y
    chemo_d   = data['chemo_dosage']        # (N, 4): continuous dosage
    radio_d   = data['radio_dosage']        # (N, 4)
    chemo_app = data['chemo_application']   # (N, 4): binary indicator
    radio_app = data['radio_application']   # (N, 4)

    alpha  = params['alpha']   # (N,)
    beta   = params['beta']
    beta_c = params['beta_c']
    rho    = params['rho']
    K      = params['K']

    N  = vol.shape[0]
    Y0, X1, X2, Y = vol[:, 0], vol[:, 1], vol[:, 2], vol[:, 3]
    A1_C, A1_R = chemo_app[:, 1], radio_app[:, 1]
    A2_C, A2_R = chemo_app[:, 2], radio_app[:, 2]
    A1 = A1_C.astype(int) + 2 * A1_R.astype(int)
    A2 = A2_C.astype(int) + 2 * A2_R.astype(int)

    def growth_adj(v, cd, rd):
        return (rho * np.log(np.maximum(K / np.maximum(v, _EPS), _EPS))
                - beta_c * cd - (alpha * rd + beta * rd**2))

    # Recover implied per-patient noise from factual trajectory
    noise_2 = X2 / np.maximum(X1, _EPS) - 1.0 - growth_adj(X1, chemo_d[:, 1], radio_d[:, 1])
    noise_3 = Y  / np.maximum(X2, _EPS) - 1.0 - growth_adj(X2, chemo_d[:, 2], radio_d[:, 2])

    # Counterfactual X2 under each A1 = k  (previous dosage at t=0 is 0, no carry-over)
    X2_cf = np.zeros((N, 4))
    for k, (ck, rk) in enumerate(_COMBOS):
        X2_cf[:, k] = np.clip(
            X1 * (1.0 + growth_adj(X1, ck * _CHEMO_AMT, rk * _RADIO_AMT) + noise_2),
            0.0, TUMOUR_DEATH_THRESHOLD,
        )

    # Counterfactual Y under each (A1=i, A2=j)
    Y_cf = np.zeros((N, 4, 4))
    for i, (ci, ri) in enumerate(_COMBOS):
        cd1_i = ci * _CHEMO_AMT
        x2_i  = X2_cf[:, i]
        for j, (cj, rj) in enumerate(_COMBOS):
            cd2 = cd1_i * _DECAY + cj * _CHEMO_AMT  # chemo half-life carry-over from t=1
            Y_cf[:, i, j] = np.clip(
                x2_i * (1.0 + growth_adj(x2_i, cd2, rj * _RADIO_AMT) + noise_3),
                0.0, TUMOUR_DEATH_THRESHOLD,
            )

    rows = {
        'ID': np.arange(N),
        'Y0': Y0, 'X1': X1, 'A1': A1, 'A1_C': A1_C, 'A1_R': A1_R,
        'X2': X2, 'A2': A2, 'A2_C': A2_C, 'A2_R': A2_R,
        'Y': Y,
        'factual_combo': A1 * 4 + A2,
        'cancer_stage':  params['initial_stages'],
        'patient_type':  params['patient_types'],
        **{f'Y_a{i}{j}': Y_cf[:, i, j] for i in range(4) for j in range(4)},
        **{f'X2_a{k}':   X2_cf[:, k]   for k in range(4)},
    }
    columns = [
        'ID', 'Y0', 'X1', 'A1', 'A1_C', 'A1_R', 'X2', 'A2', 'A2_C', 'A2_R', 'Y',
        'factual_combo', 'cancer_stage', 'patient_type',
        'Y_a00', 'Y_a01', 'Y_a02', 'Y_a03',
        'Y_a10', 'Y_a11', 'Y_a12', 'Y_a13',
        'Y_a20', 'Y_a21', 'Y_a22', 'Y_a23',
        'Y_a30', 'Y_a31', 'Y_a32', 'Y_a33',
        'X2_a0', 'X2_a1', 'X2_a2', 'X2_a3',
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
    dataset_cfg = OmegaConf.load("config/dataset/cancer_sim.yaml")
    model_cfg = OmegaConf.load("config/backbone/gnet.yaml")
    args = OmegaConf.merge(base, dataset_cfg, model_cfg)
    OmegaConf.set_struct(args, False)

    args.dataset.max_seq_length = 4
    args.dataset.projection_horizon = 2
    args.dataset.num_patients = {"train": 10000, "val": 1000, "test": 2000}
    args.dataset.coeff = 1.0
    args.dataset.seed = 10

    args.exp.seed = 10
    args.exp.max_epochs = 100
    args.exp.logging = False
    args.exp.gpus = 0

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

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    train_df = build_dataset_csv(dataset_collection.train_f.data, dataset_collection.train_f.params)
    train_df.to_csv(data_dir / "train.csv", index=False)
    print(f"Saved train CSV to {data_dir / 'train.csv'} ({len(train_df)} rows)")

    # Run a fresh factual simulation for test patients using their params.
    # test_cf_one_step holds the test patient params; simulate_factual gives us
    # cancer_volume, chemo_dosage, radio_dosage needed for counterfactual computation.
    test_params = dataset_collection.test_cf_one_step.params
    np.random.seed(args.dataset.seed + 100)
    test_factual_data = simulate_factual(test_params, seq_length=args.dataset.max_seq_length)
    test_df = build_dataset_csv(test_factual_data, test_params)
    test_df.to_csv(data_dir / "test.csv", index=False)
    print(f"Saved test  CSV to {data_dir / 'test.csv'} ({len(test_df)} rows)")

    model = ShortGNet(
        args,
        dataset_collection,
        autoregressive=True,
        has_vitals=False,
        projection_horizon=2,
    ).double()

    output_dir = Path("outputs/gnet_short")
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
