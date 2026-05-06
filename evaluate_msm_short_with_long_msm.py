import sys
sys.path.insert(0, '.')

import pickle
from pathlib import Path
from types import SimpleNamespace
import unittest.mock as mock

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything

from src.data import SyntheticCancerDatasetCollection
from src.data.cancer_sim.cancer_simulation import generate_params, simulate_factual
from src.models.msm import MSMPropensityHistory, MSMPropensityTreatment, MSMRegressor


torch.set_default_dtype(torch.double)

LONG_RUN_DIR = Path("outputs/msm_m4_seed10_gamma1")
LONG_CONFIG_PATH = LONG_RUN_DIR / ".hydra" / "config.yaml"
OUTPUT_DIR = Path("outputs/msm_short_long_model")
MODEL_CACHE_PATH = OUTPUT_DIR / "long_msm_models.pkl"
SCATTER_PATH = OUTPUT_DIR / "counterfactual_scatter_y3_given_y0_y1_4x4.png"
SCATTER_LOG_PATH = OUTPUT_DIR / "counterfactual_scatter_y3_given_y0_y1_4x4_log1p.png"
SEQ_LENGTH = 4
NUM_PATIENTS = 2000
TREATMENT_NAMES = ["None", "Chemo", "Radio", "Both"]
TREATMENT_ACTIONS = {
    0: (0, 0),
    1: (1, 0),
    2: (0, 1),
    3: (1, 1),
}
FACTUAL_COLOR = "#FF9800"
COUNTERFACTUAL_COLOR = "#2196F3"


def safe_log1p(values):
    return np.log1p(np.clip(values, a_min=-0.999999, a_max=None))


def simulate_with_fixed_noise(simulation_params, seq_length, assigned_actions, noise_array):
    with mock.patch(
        "src.data.cancer_sim.cancer_simulation.np.random.randn",
        return_value=noise_array / 0.01,
    ):
        return simulate_factual(simulation_params, seq_length, assigned_actions=assigned_actions)


def build_assigned_actions(num_patients, seq_length, a1, a2):
    actions = np.zeros((num_patients, seq_length, 2), dtype=float)
    actions[:, 1, 0] = TREATMENT_ACTIONS[a1][0]
    actions[:, 1, 1] = TREATMENT_ACTIONS[a1][1]
    actions[:, 2, 0] = TREATMENT_ACTIONS[a2][0]
    actions[:, 2, 1] = TREATMENT_ACTIONS[a2][1]
    return actions


def decode_action_ids(chemo_application, radio_application):
    return chemo_application.astype(int) + 2 * radio_application.astype(int)


def build_long_msm():
    if MODEL_CACHE_PATH.exists():
        with MODEL_CACHE_PATH.open("rb") as f:
            saved = pickle.load(f)
        return saved["args"], saved["dataset_collection"], saved["msm_regressor"]

    if not LONG_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing long-model config at {LONG_CONFIG_PATH}")

    args = OmegaConf.load(LONG_CONFIG_PATH)
    seed_everything(args.exp.seed)

    dataset_collection = SyntheticCancerDatasetCollection(**OmegaConf.to_container(args.dataset, resolve=True))
    dataset_collection.process_data_multi()
    args.model.dim_outcomes = dataset_collection.train_f.data["outputs"].shape[-1]
    args.model.dim_treatments = dataset_collection.train_f.data["current_treatments"].shape[-1]
    args.model.dim_vitals = dataset_collection.train_f.data["vitals"].shape[-1] if dataset_collection.has_vitals else 0
    args.model.dim_static_features = dataset_collection.train_f.data["static_features"].shape[-1]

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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_CACHE_PATH.open("wb") as f:
        pickle.dump(
            {
                "args": args,
                "dataset_collection": dataset_collection,
                "msm_regressor": msm_regressor,
            },
            f,
        )

    return args, dataset_collection, msm_regressor


def predict_y3_given_y0_y1(msm_regressor, scaling_params, y0, y1, patient_types, a1, a2):
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])
    patient_type_mean = float(scaling_params["input_means"][1])
    patient_type_std = float(scaling_params["inputs_stds"][1])

    num_patients = y0.shape[0]
    current_treatments = np.zeros((num_patients, 3, 2), dtype=float)
    current_treatments[:, 1, 0] = TREATMENT_ACTIONS[a1][0]
    current_treatments[:, 1, 1] = TREATMENT_ACTIONS[a1][1]
    current_treatments[:, 2, 0] = TREATMENT_ACTIONS[a2][0]
    current_treatments[:, 2, 1] = TREATMENT_ACTIONS[a2][1]

    prev_treatments = np.zeros((num_patients, 3, 2), dtype=float)
    prev_treatments[:, 1:, :] = current_treatments[:, :-1, :]

    prev_outputs = np.zeros((num_patients, 3, 1), dtype=float)
    prev_outputs[:, 0, 0] = (y0 - output_mean) / output_std
    prev_outputs[:, 1, 0] = (y1 - output_mean) / output_std

    static_features = ((patient_types - patient_type_mean) / patient_type_std).reshape(-1, 1)
    active_entries = np.ones((num_patients, 3, 1), dtype=float)

    dataset = SimpleNamespace()
    dataset.subset_name = "short_with_long_msm"
    dataset.data = {
        "prev_treatments": prev_treatments,
        "current_treatments": current_treatments,
        "prev_outputs": prev_outputs,
        "static_features": static_features,
        "active_entries": active_entries,
    }

    inputs = msm_regressor.get_inputs(dataset, projection_horizon=1, tau=1)
    predicted_y3_scaled = msm_regressor.msm_regressor[1].predict(inputs).reshape(-1)
    return predicted_y3_scaled * output_std + output_mean


def main():
    long_args, long_dataset_collection, msm_regressor = build_long_msm()
    seed_everything(long_args.exp.seed)

    np.random.seed(10 + 999)
    simulation_params = generate_params(
        num_patients=NUM_PATIENTS,
        chemo_coeff=1.0,
        radio_coeff=1.0,
        window_size=long_args.dataset.window_size,
        lag=long_args.dataset.lag,
    )
    fixed_noise = 0.01 * np.random.randn(NUM_PATIENTS, SEQ_LENGTH)

    factual_sim = simulate_with_fixed_noise(
        simulation_params,
        seq_length=SEQ_LENGTH,
        assigned_actions=None,
        noise_array=fixed_noise,
    )
    factual_A1 = decode_action_ids(factual_sim["chemo_application"][:, 1], factual_sim["radio_application"][:, 1])
    factual_A2 = decode_action_ids(factual_sim["chemo_application"][:, 2], factual_sim["radio_application"][:, 2])

    y0 = factual_sim["cancer_volume"][:, 0]
    y1 = factual_sim["cancer_volume"][:, 1]
    patient_types = simulation_params["patient_types"]
    scaling_params = long_dataset_collection.train_f.scaling_params

    true_Y3 = {}
    predicted_Y3 = {}
    rmse_table = {}

    for a1 in range(4):
        for a2 in range(4):
            assigned_actions = build_assigned_actions(NUM_PATIENTS, SEQ_LENGTH, a1, a2)
            sim = simulate_with_fixed_noise(
                simulation_params,
                seq_length=SEQ_LENGTH,
                assigned_actions=assigned_actions,
                noise_array=fixed_noise,
            )
            true_Y3[(a1, a2)] = sim["cancer_volume"][:, 3]
            predicted_Y3[(a1, a2)] = predict_y3_given_y0_y1(
                msm_regressor=msm_regressor,
                scaling_params=scaling_params,
                y0=y0,
                y1=y1,
                patient_types=patient_types,
                a1=a1,
                a2=a2,
            )

    print(f"{'A1':<12} {'A2':<12} {'RMSE':>10}")
    print("-" * 36)
    for a1 in range(4):
        for a2 in range(4):
            residuals = true_Y3[(a1, a2)] - predicted_Y3[(a1, a2)]
            rmse = float(np.sqrt(np.mean(residuals ** 2)))
            rmse_table[(a1, a2)] = rmse
            print(f"{TREATMENT_NAMES[a1]:<12} {TREATMENT_NAMES[a2]:<12} {rmse:>10.4f}")

    for output_path, use_log in [(SCATTER_PATH, False), (SCATTER_LOG_PATH, True)]:
        fig, axes = plt.subplots(4, 4, figsize=(20, 20))
        for a1 in range(4):
            for a2 in range(4):
                ax = axes[a1][a2]
                true_vals = true_Y3[(a1, a2)]
                pred_vals = predicted_Y3[(a1, a2)]
                x_vals = safe_log1p(true_vals) if use_log else true_vals
                y_vals = safe_log1p(pred_vals) if use_log else pred_vals
                factual_mask = (factual_A1 == a1) & (factual_A2 == a2)

                ax.scatter(x_vals[~factual_mask], y_vals[~factual_mask], alpha=0.3, s=8,
                           color=COUNTERFACTUAL_COLOR, label="Counterfactual")
                ax.scatter(x_vals[factual_mask], y_vals[factual_mask], alpha=0.7, s=12,
                           color=FACTUAL_COLOR, label="Factual")

                lim = [0.0, max(x_vals.max(), y_vals.max())]
                ax.plot(lim, lim, "r--", linewidth=1)
                ax.set_xlim(left=0.0)
                ax.set_ylim(bottom=0.0)
                ax.set_title(
                    f"A1={TREATMENT_NAMES[a1]}, A2={TREATMENT_NAMES[a2]}\nRMSE={rmse_table[(a1, a2)]:.3f}",
                    fontsize=9,
                )
                ax.set_xlabel("log1p(True Y3)" if use_log else "True Y3", fontsize=8)
                ax.set_ylabel("log1p(Predicted Y3)" if use_log else "Predicted Y3", fontsize=8)
                if a1 == 0 and a2 == 0:
                    ax.legend(fontsize=7, loc="upper left")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.suptitle("Long MSM: True vs Predicted Y3 Given Y0, Y1 and (A1, A2)", fontsize=14, y=1.01)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {SCATTER_PATH}")
    print(f"Saved: {SCATTER_LOG_PATH}")


if __name__ == "__main__":
    main()
