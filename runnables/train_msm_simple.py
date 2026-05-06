import sys
sys.path.insert(0, '.')

import argparse
import pickle
from pathlib import Path

import torch
from omegaconf import OmegaConf
from pytorch_lightning.utilities.seed import seed_everything

from src.data.simple_sim.dataset import SimpleDGPDatasetCollection
from src.models.msm import MSMPropensityHistory, MSMPropensityTreatment, MSMRegressor


torch.set_default_dtype(torch.double)


def build_args():
    base = OmegaConf.load("config/config.yaml")
    model_cfg = OmegaConf.load("config/backbone/msm.yaml")
    args = OmegaConf.merge(base, model_cfg)
    OmegaConf.set_struct(args, False)

    args.dataset.max_seq_length = 4
    args.dataset.projection_horizon = 1
    args.dataset.num_patients = {"train": 5000, "val": 500, "test": 1000}
    args.dataset.val_batch_size = 512
    args.dataset.treatment_mode = "multilabel"
    args.exp.seed = 10
    args.exp.max_epochs = 100
    args.exp.logging = False
    args.exp.gpus = 0

    args.model.dim_treatments = 1
    args.model.dim_vitals = 0
    args.model.dim_static_features = 1
    args.model.dim_outcomes = 1
    return args


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["sin", "linear"], default="linear")
    return parser.parse_args()


def variant_suffix(variant):
    return "" if variant == "sin" else f"_{variant}"


def main():
    cli_args = parse_args()
    args = build_args()
    seed_everything(args.exp.seed)

    dataset_collection = SimpleDGPDatasetCollection(
        num_patients={"train": 5000, "val": 500, "test": 1000},
        seed=10,
        variant=cli_args.variant,
        treatment_mode="multilabel",
        projection_horizon=1,
    )
    dataset_collection.process_data_multi()

    propensity_treatment = MSMPropensityTreatment(args, dataset_collection, autoregressive=True, has_vitals=False)
    propensity_treatment.fit()
    propensity_history = MSMPropensityHistory(args, dataset_collection, autoregressive=True, has_vitals=False)
    propensity_history.fit()
    msm_regressor = MSMRegressor(
        args, propensity_treatment, propensity_history, dataset_collection, autoregressive=True, has_vitals=False
    )
    msm_regressor.fit()

    output_dir = Path(f"outputs/msm_simple{variant_suffix(cli_args.variant)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "msm_models.pkl"
    with model_path.open("wb") as f:
        pickle.dump(
            {
                "args": args,
                "propensity_treatment": propensity_treatment,
                "propensity_history": propensity_history,
                "msm_regressor": msm_regressor,
            },
            f,
        )

    model_path_file = output_dir / "model_path.txt"
    model_path_file.write_text(str(model_path.resolve()) + "\n")
    print(f"Saved MSM artifacts to {model_path.resolve()}")
    print(f"Saved model path to {model_path_file.resolve()}")


if __name__ == "__main__":
    main()
