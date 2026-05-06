import sys
sys.path.insert(0, '.')

import contextlib
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from pytorch_lightning.utilities.seed import seed_everything

from src.data.cancer_sim.cancer_simulation import (
    TUMOUR_CELL_DENSITY,
    TUMOUR_DEATH_THRESHOLD,
    generate_params,
    simulate_factual,
)
from src.models.gnet import GNet


RUN_DIR = Path("outputs/gnet_m4_seed10_gamma1")
CONFIG_PATH = RUN_DIR / ".hydra" / "config.yaml"
SCATTER_PATH = RUN_DIR / "counterfactual_scatter.png"
SCATTER_LOG_PATH = RUN_DIR / "counterfactual_scatter_log1p.png"
TREND_PATH = RUN_DIR / "tumor_volume_trend.png"
HISTORY_LENGTH = 60
NUM_PATIENTS = 2000
TREATMENTS = [
    ("No treatment", (0, 0)),
    ("Chemo only", (1, 0)),
    ("Radio only", (0, 1)),
    ("Both", (1, 1)),
]


def safe_log1p(values: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(values, a_min=-0.999999, a_max=None))


def find_checkpoint(run_dir: Path) -> Path:
    explicit_checkpoint = run_dir / "checkpoints" / "last.ckpt"
    if explicit_checkpoint.exists():
        return explicit_checkpoint

    checkpoints = list(run_dir.rglob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoint files were found under {run_dir}. "
            "Retrain after the explicit checkpoint-saving patch so "
            f"{explicit_checkpoint} is created."
        )

    best_checkpoints = [path for path in checkpoints if "best" in path.name.lower()]
    candidates = best_checkpoints or checkpoints
    return max(candidates, key=lambda path: path.stat().st_mtime)


@contextlib.contextmanager
def patched_simulation_noise(noise_matrix: np.ndarray):
    original_randn = np.random.randn

    def fixed_randn(*shape):
        if tuple(shape) == tuple(noise_matrix.shape):
            return noise_matrix / 0.01
        return original_randn(*shape)

    np.random.randn = fixed_randn
    try:
        yield
    finally:
        np.random.randn = original_randn


def simulate_history(simulation_params: dict, history_noise: np.ndarray) -> dict:
    with patched_simulation_noise(history_noise):
        return simulate_factual(simulation_params, seq_length=HISTORY_LENGTH, assigned_actions=None)


def to_one_hot_treatments(chemo_application: np.ndarray, radio_application: np.ndarray) -> np.ndarray:
    chemo = chemo_application.astype(int)
    radio = radio_application.astype(int)
    one_hot = np.zeros((chemo.shape[0], chemo.shape[1], 4), dtype=float)
    one_hot[(chemo == 0) & (radio == 0), 0] = 1.0
    one_hot[(chemo == 1) & (radio == 0), 1] = 1.0
    one_hot[(chemo == 0) & (radio == 1), 2] = 1.0
    one_hot[(chemo == 1) & (radio == 1), 3] = 1.0
    return one_hot


def build_model_batch(history: dict, chemo_choice: int, radio_choice: int, scaling_params: dict) -> dict:
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])

    normalized_history = (history["cancer_volume"] - output_mean) / output_std
    current_treatments = to_one_hot_treatments(
        history["chemo_application"],
        history["radio_application"],
    )
    current_treatments[:, -1, :] = 0.0
    if chemo_choice == 0 and radio_choice == 0:
        current_treatments[:, -1, 0] = 1.0
    elif chemo_choice == 1 and radio_choice == 0:
        current_treatments[:, -1, 1] = 1.0
    elif chemo_choice == 0 and radio_choice == 1:
        current_treatments[:, -1, 2] = 1.0
    else:
        current_treatments[:, -1, 3] = 1.0

    prev_treatments = np.concatenate(
        [
            np.zeros((history["cancer_volume"].shape[0], 1, 4), dtype=float),
            current_treatments[:, :-1, :],
        ],
        axis=1,
    )

    batch = {
        "current_treatments": torch.tensor(current_treatments, dtype=torch.double),
        "prev_treatments": torch.tensor(prev_treatments, dtype=torch.double),
        "prev_outputs": torch.tensor(normalized_history[:, :, np.newaxis], dtype=torch.double),
        "static_features": torch.tensor(history["patient_types"][:, np.newaxis], dtype=torch.double),
        "active_entries": torch.ones((history["cancer_volume"].shape[0], HISTORY_LENGTH, 1), dtype=torch.double),
    }
    return batch


def predict_next_step(model: GNet, batch: dict, scaling_params: dict) -> np.ndarray:
    model_inputs = {key: value.to(model.device) for key, value in batch.items()}
    with torch.no_grad():
        normalized_predictions = model(model_inputs)[:, -1, 0].cpu().numpy()

    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])
    return normalized_predictions * output_std + output_mean


def filter_full_history(history: dict, simulation_params: dict):
    full_history_mask = history["sequence_lengths"] >= (HISTORY_LENGTH - 1)
    filtered_history = {
        key: value[full_history_mask] if hasattr(value, "__len__") and len(value) == len(full_history_mask) else value
        for key, value in history.items()
    }
    filtered_params = {
        key: value[full_history_mask] if hasattr(value, "__len__") and len(value) == len(full_history_mask) else value
        for key, value in simulation_params.items()
    }
    return filtered_history, filtered_params, full_history_mask


def simulate_true_next_step(
    history: dict,
    simulation_params: dict,
    next_noise: np.ndarray,
    next_recovery_draw: np.ndarray,
    chemo_choice: int,
    radio_choice: int,
) -> np.ndarray:
    rho = simulation_params["rho"]
    K = simulation_params["K"]
    beta_c = simulation_params["beta_c"]
    alpha = simulation_params["alpha"]
    beta = simulation_params["beta"]

    prev_volume = history["cancer_volume"][:, -1]
    previous_chemo_dose = history["chemo_dosage"][:, -2]

    current_chemo_dose = np.full_like(prev_volume, 5.0 * chemo_choice, dtype=float)
    current_radio_dose = np.full_like(prev_volume, 2.0 * radio_choice, dtype=float)
    current_chemo_total = previous_chemo_dose * np.exp(-np.log(2)) + current_chemo_dose

    next_volume = prev_volume * (
        1
        + rho * np.log(K / (prev_volume + 1e-7) + 1e-7)
        - beta_c * current_chemo_total
        - (alpha * current_radio_dose + beta * current_radio_dose ** 2)
        + next_noise
    )
    next_volume = np.clip(next_volume, 0.0, TUMOUR_DEATH_THRESHOLD)
    recovered = next_recovery_draw < np.exp(-next_volume * TUMOUR_CELL_DENSITY)
    next_volume[recovered] = 0.0
    return next_volume


def rmse(true_values: np.ndarray, predicted_values: np.ndarray) -> float:
    return float(np.sqrt(np.mean((true_values - predicted_values) ** 2)))


def plot_results(true_by_treatment: dict, pred_by_treatment: dict, rmse_by_treatment: dict, output_path: Path, use_log=False):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    rng = np.random.default_rng(0)

    for ax, (treatment_name, _) in zip(axes.flat, TREATMENTS):
        true_values = true_by_treatment[treatment_name]
        pred_values = pred_by_treatment[treatment_name]
        x_values = safe_log1p(true_values) if use_log else true_values
        y_values = safe_log1p(pred_values) if use_log else pred_values

        sample_size = min(5000, true_values.size)
        sample_idx = rng.choice(true_values.size, size=sample_size, replace=False)

        ax.scatter(x_values[sample_idx], y_values[sample_idx], s=8, alpha=0.35)
        upper = max(x_values.max(), y_values.max())
        ax.plot([0.0, upper], [0.0, upper], color="red", linewidth=1.5)
        ax.set_xlim(left=0.0)
        ax.set_ylim(bottom=0.0)
        ax.set_title(f"{treatment_name} - RMSE: {rmse_by_treatment[treatment_name]:.2f}")
        ax.set_xlabel("log1p(True Tumor Volume)" if use_log else "True Tumor Volume")
        ax.set_ylabel("log1p(Predicted Tumor Volume)" if use_log else "Predicted Tumor Volume")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_population_trend(history: dict, output_path: Path):
    display_times = np.arange(0, HISTORY_LENGTH + 1, 5)
    history_indices = np.clip(display_times, 0, HISTORY_LENGTH - 1)

    volumes = history["cancer_volume"][:, history_indices]
    min_vals = np.min(volumes, axis=0)
    q1_vals = np.quantile(volumes, 0.25, axis=0)
    mean_vals = np.mean(volumes, axis=0)
    q3_vals = np.quantile(volumes, 0.75, axis=0)
    max_vals = np.max(volumes, axis=0)

    plt.figure(figsize=(10, 6))
    plt.plot(display_times, min_vals, marker="o", label="Min")
    plt.plot(display_times, q1_vals, marker="o", label="Q1")
    plt.plot(display_times, mean_vals, marker="o", label="Mean")
    plt.plot(display_times, q3_vals, marker="o", label="Q3")
    plt.plot(display_times, max_vals, marker="o", label="Max")
    plt.xlabel("Time")
    plt.ylabel("Tumor Volume")
    plt.title("Tumor Volume Summary Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Could not find Hydra config at {CONFIG_PATH}")

    args = OmegaConf.load(CONFIG_PATH)
    args.dataset.num_patients = {"train": 10000, "val": 1000, "test": NUM_PATIENTS}

    seed_everything(args.exp.seed)

    dataset_collection = hydra.utils.instantiate(args.dataset, _recursive_=True)
    dataset_collection.process_data_multi()
    args.model.dim_outcomes = dataset_collection.train_f.data['outputs'].shape[-1]
    args.model.dim_treatments = dataset_collection.train_f.data['current_treatments'].shape[-1]
    args.model.dim_vitals = dataset_collection.train_f.data['vitals'].shape[-1] if dataset_collection.has_vitals else 0
    args.model.dim_static_features = dataset_collection.train_f.data['static_features'].shape[-1]
    args.model.g_net.comp_sizes = [
        (args.model.dim_outcomes + args.model.dim_vitals) // args.model.g_net.num_comp
    ] * args.model.g_net.num_comp

    ckpt_path = find_checkpoint(RUN_DIR)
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

    scaling_params = dataset_collection.train_f.scaling_params
    simulation_params = generate_params(
        num_patients=NUM_PATIENTS,
        chemo_coeff=args.dataset.chemo_coeff,
        radio_coeff=args.dataset.radio_coeff,
        window_size=args.dataset.window_size,
        lag=args.dataset.lag,
    )

    history_noise = np.random.normal(0.0, 1.0, size=(NUM_PATIENTS, HISTORY_LENGTH)) * 0.01
    next_step_noise = np.random.normal(0.0, 1.0, size=NUM_PATIENTS) * 0.01
    next_step_recovery_draw = np.random.rand(NUM_PATIENTS)
    factual_history = simulate_history(simulation_params, history_noise)
    factual_history, simulation_params, full_history_mask = filter_full_history(factual_history, simulation_params)
    next_step_noise = next_step_noise[full_history_mask]
    next_step_recovery_draw = next_step_recovery_draw[full_history_mask]

    true_by_treatment = {}
    pred_by_treatment = {}
    rmse_by_treatment = {}

    print(f"Using {len(factual_history['cancer_volume'])} individuals with full {HISTORY_LENGTH}-step histories.")

    for treatment_name, (chemo_choice, radio_choice) in TREATMENTS:
        batch = build_model_batch(
            history=factual_history,
            chemo_choice=chemo_choice,
            radio_choice=radio_choice,
            scaling_params=scaling_params,
        )
        predicted_next = predict_next_step(model, batch, scaling_params)
        true_next = simulate_true_next_step(
            history=factual_history,
            simulation_params=simulation_params,
            next_noise=next_step_noise,
            next_recovery_draw=next_step_recovery_draw,
            chemo_choice=chemo_choice,
            radio_choice=radio_choice,
        )

        pred_by_treatment[treatment_name] = predicted_next
        true_by_treatment[treatment_name] = true_next
        rmse_by_treatment[treatment_name] = rmse(true_next, predicted_next)

    print("Treatment       RMSE")
    print("---------------------")
    for treatment_name, _ in TREATMENTS:
        print(f"{treatment_name:<15} {rmse_by_treatment[treatment_name]:.2f}")

    plot_results(true_by_treatment, pred_by_treatment, rmse_by_treatment, SCATTER_PATH, use_log=False)
    plot_results(true_by_treatment, pred_by_treatment, rmse_by_treatment, SCATTER_LOG_PATH, use_log=True)
    plot_population_trend(factual_history, TREND_PATH)
    print(f"\nSaved scatter plot to {SCATTER_PATH}")
    print(f"Saved log1p scatter plot to {SCATTER_LOG_PATH}")
    print(f"Saved trend plot to {TREND_PATH}")


if __name__ == "__main__":
    main()
