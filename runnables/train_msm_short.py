import sys
sys.path.insert(0, '.')

import pickle
from pathlib import Path

import torch
from omegaconf import OmegaConf
from pytorch_lightning.utilities.seed import seed_everything

from src.data import SyntheticCancerDatasetCollection
from src.models.msm import MSMPropensityHistory, MSMPropensityTreatment, MSMRegressor


torch.set_default_dtype(torch.double)


def build_args():
    base = OmegaConf.load("config/config.yaml")
    dataset_cfg = OmegaConf.load("config/dataset/cancer_sim.yaml")
    model_cfg = OmegaConf.load("config/backbone/msm.yaml")
    args = OmegaConf.merge(base, dataset_cfg, model_cfg)
    OmegaConf.set_struct(args, False)

    args.dataset.max_seq_length = 4
    # With max_seq_length=4, the MSM regressor has valid training rows only up to tau=1.
    # One-step MSM predictions are still sufficient for the Y3 evaluation script.
    args.dataset.projection_horizon = 1
    args.dataset.num_patients = {"train": 10000, "val": 1000, "test": 2000}
    args.dataset.coeff = 1.0
    args.dataset.seed = 10
    args.dataset.treatment_mode = "multilabel"

    args.exp.seed = 10
    args.exp.max_epochs = 100
    args.exp.logging = False
    args.exp.gpus = 0

    args.model.dim_treatments = 2
    args.model.dim_vitals = 0
    args.model.dim_static_features = 1
    args.model.dim_outcomes = 1

    return args


def main():
    args = build_args()
    seed_everything(args.exp.seed)

    dataset_collection = SyntheticCancerDatasetCollection(**OmegaConf.to_container(args.dataset, resolve=True))
    dataset_collection.process_data_multi()

    propensity_treatment = MSMPropensityTreatment(
        args,
        dataset_collection,
        autoregressive=True,
        has_vitals=False,
    )
    propensity_treatment.fit()

    propensity_history = MSMPropensityHistory(
        args,
        dataset_collection,
        autoregressive=True,
        has_vitals=False,
    )
    propensity_history.fit()

    msm_regressor = MSMRegressor(
        args,
        propensity_treatment,
        propensity_history,
        dataset_collection,
        autoregressive=True,
        has_vitals=False,
    )
    msm_regressor.fit()

    output_dir = Path("outputs/msm_short")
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
