import sys
sys.path.insert(0, '.')

from pathlib import Path
import unittest.mock as mock

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything

from src.data.cancer_sim.cancer_simulation import generate_params, simulate_factual
from src.models.gnet import GNet


torch.set_default_dtype(torch.double)

LONG_RUN_DIR = Path("outputs/gnet_m4_seed10_gamma1")
LONG_CONFIG_PATH = LONG_RUN_DIR / ".hydra" / "config.yaml"
OUTPUT_DIR = Path("outputs/gnet_short_long_model")
SCATTER_PATH = OUTPUT_DIR / "counterfactual_scatter_y3_given_y0_y1_4x4.png"
SCATTER_LOG_PATH = OUTPUT_DIR / "counterfactual_scatter_y3_given_y0_y1_4x4_log1p.png"
SEQ_LENGTH_LONG = 11
SCATTER_PATH_Y10 = OUTPUT_DIR / "counterfactual_scatter_y10_given_history_4x4.png"
SCATTER_PATH_Y10_LOG = OUTPUT_DIR / "counterfactual_scatter_y10_given_history_4x4_log1p.png"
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


def find_checkpoint(run_dir: Path) -> Path:
    explicit_checkpoint = run_dir / "checkpoints" / "last.ckpt"
    if explicit_checkpoint.exists():
        return explicit_checkpoint

    checkpoints = list(run_dir.rglob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found under {run_dir}")
    best_checkpoints = [path for path in checkpoints if "best" in path.name.lower()]
    candidates = best_checkpoints or checkpoints
    return max(candidates, key=lambda path: path.stat().st_mtime)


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


def build_assigned_actions_long(num_patients, seq_length, factual_chemo_1_to_7, factual_radio_1_to_7, a8, a9):
    """
    Keeps factual treatments at t=1..7 and intervenes with (a8, a9) at t=8 and t=9.
    All other timesteps (t=0, t=10) get no treatment.
    """
    actions = np.zeros((num_patients, seq_length, 2), dtype=float)
    actions[:, 1:8, 0] = factual_chemo_1_to_7
    actions[:, 1:8, 1] = factual_radio_1_to_7
    actions[:, 8, 0] = TREATMENT_ACTIONS[a8][0]
    actions[:, 8, 1] = TREATMENT_ACTIONS[a8][1]
    actions[:, 9, 0] = TREATMENT_ACTIONS[a9][0]
    actions[:, 9, 1] = TREATMENT_ACTIONS[a9][1]
    return actions


def to_one_hot_treatments(action_ids):
    return np.eye(4, dtype=float)[action_ids]


def decode_action_ids(chemo_application, radio_application):
    return chemo_application.astype(int) + 2 * radio_application.astype(int)


def build_long_model():
    if not LONG_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing long-model config at {LONG_CONFIG_PATH}")

    args = OmegaConf.load(LONG_CONFIG_PATH)
    dataset_collection = hydra.utils.instantiate(args.dataset, _recursive_=True)
    dataset_collection.process_data_multi()
    args.model.dim_outcomes = dataset_collection.train_f.data["outputs"].shape[-1]
    args.model.dim_treatments = dataset_collection.train_f.data["current_treatments"].shape[-1]
    args.model.dim_vitals = dataset_collection.train_f.data["vitals"].shape[-1] if dataset_collection.has_vitals else 0
    args.model.dim_static_features = dataset_collection.train_f.data["static_features"].shape[-1]
    args.model.g_net.comp_sizes = [
        (args.model.dim_outcomes + args.model.dim_vitals) // args.model.g_net.num_comp
    ] * args.model.g_net.num_comp

    ckpt_path = find_checkpoint(LONG_RUN_DIR)
    model = GNet(
        args,
        dataset_collection,
        autoregressive=True,
        has_vitals=False,
        projection_horizon=dataset_collection.projection_horizon,
    ).double()
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return args, dataset_collection, model, ckpt_path


def predict_y3_given_y0_y1(model, y0, y1, patient_types, a1, a2, scaling_params):
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])
    patient_type_mean = float(scaling_params["input_means"][1])
    patient_type_std = float(scaling_params["inputs_stds"][1])

    num_patients = y0.shape[0]
    action_ids = np.zeros((num_patients, 3), dtype=int)
    action_ids[:, 0] = 0
    action_ids[:, 1] = a1
    action_ids[:, 2] = a2

    current_treatments = torch.tensor(to_one_hot_treatments(action_ids), dtype=torch.double)
    prev_treatments = torch.zeros_like(current_treatments)
    prev_treatments[:, 1:, :] = current_treatments[:, :-1, :]

    prev_outputs = torch.zeros((num_patients, 3, 1), dtype=torch.double)
    prev_outputs[:, 0, 0] = torch.tensor((y0 - output_mean) / output_std, dtype=torch.double)
    prev_outputs[:, 1, 0] = torch.tensor((y1 - output_mean) / output_std, dtype=torch.double)

    static_features = torch.tensor(
        ((patient_types - patient_type_mean) / patient_type_std).reshape(-1, 1),
        dtype=torch.double,
    )
    active_entries = torch.ones((num_patients, 3, 1), dtype=torch.double)

    batch = {
        "current_treatments": current_treatments,
        "prev_treatments": prev_treatments,
        "prev_outputs": prev_outputs,
        "static_features": static_features,
        "active_entries": active_entries,
    }

    with torch.no_grad():
        outputs = model(batch)[:, :, 0]

    prev_outputs[:, 2, 0] = outputs[:, 1]
    batch["prev_outputs"] = prev_outputs

    with torch.no_grad():
        outputs = model(batch)[:, :, 0]

    predicted_y3 = outputs[:, 2].cpu().numpy() * output_std + output_mean
    return predicted_y3


def predict_y10_given_history(model, y0_to_y8, patient_types, factual_a1_to_a7, a8, a9, scaling_params):
    """
    Autoregressively predicts Y10 given observed Y0..Y8 and factual A1..A7,
    then intervening with a8 at t=8 and a9 at t=9.

    y0_to_y8 : ndarray (num_patients, 9) -- observed tumor volumes t=0..8
    factual_a1_to_a7 : ndarray (num_patients, 7) -- int category ids (0..3)
    """
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])
    patient_type_mean = float(scaling_params["input_means"][1])
    patient_type_std = float(scaling_params["inputs_stds"][1])

    num_patients = y0_to_y8.shape[0]

    action_ids = np.zeros((num_patients, 10), dtype=int)
    action_ids[:, 1:8] = factual_a1_to_a7
    action_ids[:, 8] = a8
    action_ids[:, 9] = a9

    current_treatments = torch.tensor(to_one_hot_treatments(action_ids), dtype=torch.double)
    prev_treatments = torch.zeros_like(current_treatments)
    prev_treatments[:, 1:, :] = current_treatments[:, :-1, :]

    prev_outputs = torch.zeros((num_patients, 10, 1), dtype=torch.double)
    for i in range(9):
        prev_outputs[:, i, 0] = torch.tensor((y0_to_y8[:, i] - output_mean) / output_std, dtype=torch.double)

    static_features = torch.tensor(
        ((patient_types - patient_type_mean) / patient_type_std).reshape(-1, 1),
        dtype=torch.double,
    )
    active_entries = torch.ones((num_patients, 10, 1), dtype=torch.double)

    batch = {
        "current_treatments": current_treatments,
        "prev_treatments": prev_treatments,
        "prev_outputs": prev_outputs,
        "static_features": static_features,
        "active_entries": active_entries,
    }

    with torch.no_grad():
        outputs = model(batch)[:, :, 0]

    prev_outputs[:, 9, 0] = outputs[:, 8]
    batch["prev_outputs"] = prev_outputs

    with torch.no_grad():
        outputs = model(batch)[:, :, 0]

    predicted_y10 = outputs[:, 9].cpu().numpy() * output_std + output_mean
    return predicted_y10


def main():
    long_args, long_dataset_collection, model, ckpt_path = build_long_model()
    seed_everything(long_args.exp.seed)

    print(f"Using long-model checkpoint: {ckpt_path}")

    np.random.seed(10 + 999)
    simulation_params = generate_params(
        num_patients=NUM_PATIENTS,
        chemo_coeff=1.0,
        radio_coeff=1.0,
        window_size=long_args.dataset.window_size,
        lag=long_args.dataset.lag,
    )
    fixed_noise = 0.01 * np.random.randn(NUM_PATIENTS, SEQ_LENGTH)
    fixed_noise_long = 0.01 * np.random.randn(NUM_PATIENTS, SEQ_LENGTH_LONG)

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

    factual_sim_long = simulate_with_fixed_noise(
        simulation_params,
        seq_length=SEQ_LENGTH_LONG,
        assigned_actions=None,
        noise_array=fixed_noise_long,
    )
    y0_to_y8 = factual_sim_long["cancer_volume"][:, :9]
    factual_A1_to_A7_chemo = factual_sim_long["chemo_application"][:, 1:8]
    factual_A1_to_A7_radio = factual_sim_long["radio_application"][:, 1:8]
    factual_A8 = decode_action_ids(factual_sim_long["chemo_application"][:, 8], factual_sim_long["radio_application"][:, 8])
    factual_A9 = decode_action_ids(factual_sim_long["chemo_application"][:, 9], factual_sim_long["radio_application"][:, 9])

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
                model=model,
                y0=y0,
                y1=y1,
                patient_types=patient_types,
                a1=a1,
                a2=a2,
                scaling_params=scaling_params,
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
        plt.suptitle("Long GNet: True vs Predicted Y3 Given Y0, Y1 and (A1, A2)", fontsize=14, y=1.01)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {SCATTER_PATH}")
    print(f"Saved: {SCATTER_LOG_PATH}")

    true_Y10 = {}
    predicted_Y10 = {}
    rmse_table_y10 = {}

    for a8 in range(4):
        for a9 in range(4):
            assigned_actions_long = build_assigned_actions_long(
                NUM_PATIENTS,
                SEQ_LENGTH_LONG,
                factual_A1_to_A7_chemo,
                factual_A1_to_A7_radio,
                a8,
                a9,
            )
            sim_long = simulate_with_fixed_noise(
                simulation_params,
                seq_length=SEQ_LENGTH_LONG,
                assigned_actions=assigned_actions_long,
                noise_array=fixed_noise_long,
            )
            true_Y10[(a8, a9)] = sim_long["cancer_volume"][:, 10]

            factual_a1_to_a7_ids = decode_action_ids(
                factual_A1_to_A7_chemo,
                factual_A1_to_A7_radio,
            )
            predicted_Y10[(a8, a9)] = predict_y10_given_history(
                model=model,
                y0_to_y8=y0_to_y8,
                patient_types=patient_types,
                factual_a1_to_a7=factual_a1_to_a7_ids,
                a8=a8,
                a9=a9,
                scaling_params=scaling_params,
            )

    print(f"\n{'A8':<12} {'A9':<12} {'RMSE (Y10)':>12}")
    print("-" * 38)
    for a8 in range(4):
        for a9 in range(4):
            residuals = true_Y10[(a8, a9)] - predicted_Y10[(a8, a9)]
            rmse = float(np.sqrt(np.mean(residuals ** 2)))
            rmse_table_y10[(a8, a9)] = rmse
            print(f"{TREATMENT_NAMES[a8]:<12} {TREATMENT_NAMES[a9]:<12} {rmse:>12.4f}")

    for output_path, use_log in [(SCATTER_PATH_Y10, False), (SCATTER_PATH_Y10_LOG, True)]:
        fig2, axes2 = plt.subplots(4, 4, figsize=(20, 20))
        for a8 in range(4):
            for a9 in range(4):
                ax = axes2[a8][a9]
                true_vals = true_Y10[(a8, a9)]
                pred_vals = predicted_Y10[(a8, a9)]
                x_vals = safe_log1p(true_vals) if use_log else true_vals
                y_vals = safe_log1p(pred_vals) if use_log else pred_vals
                factual_mask = (factual_A8 == a8) & (factual_A9 == a9)

                ax.scatter(x_vals[~factual_mask], y_vals[~factual_mask], alpha=0.3, s=8,
                           color=COUNTERFACTUAL_COLOR, label="Counterfactual")
                ax.scatter(x_vals[factual_mask], y_vals[factual_mask], alpha=0.7, s=12,
                           color=FACTUAL_COLOR, label="Factual")

                lim = [0.0, max(x_vals.max(), y_vals.max())]
                ax.plot(lim, lim, "r--", linewidth=1)
                ax.set_xlim(left=0.0)
                ax.set_ylim(bottom=0.0)
                ax.set_title(
                    f"A8={TREATMENT_NAMES[a8]}, A9={TREATMENT_NAMES[a9]}\nRMSE={rmse_table_y10[(a8, a9)]:.3f}",
                    fontsize=9,
                )
                ax.set_xlabel("log1p(True Y10)" if use_log else "True Y10", fontsize=8)
                ax.set_ylabel("log1p(Predicted Y10)" if use_log else "Predicted Y10", fontsize=8)
                if a8 == 0 and a9 == 0:
                    ax.legend(fontsize=7, loc="upper left")

        plt.suptitle(
            "Long GNet: True vs Predicted Y10 Given Y0-Y8, A1-A7 (factual) and (A8, A9)",
            fontsize=14, y=1.01,
        )
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig2)
    print(f"Saved: {SCATTER_PATH_Y10}")
    print(f"Saved: {SCATTER_PATH_Y10_LOG}")


if __name__ == "__main__":
    main()
