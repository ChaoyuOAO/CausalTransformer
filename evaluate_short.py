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
from src.models.ct import CT
from src.models.gnet import GNet


torch.set_default_dtype(torch.double)

OUTPUT_DIR = Path("outputs/short_eval")
FACTUAL_COLOR = "#FF9800"
COUNTERFACTUAL_COLOR = "#2196F3"
TREATMENT_NAMES = ["None", "Chemo", "Radio", "Both"]
TREATMENT_ACTIONS = {
    0: (0, 0),
    1: (1, 0),
    2: (0, 1),
    3: (1, 1),
}
SEQ_LENGTH = 4
NUM_PATIENTS = 2000
ACTION_KEYS = [(a1, a2) for a1 in range(4) for a2 in range(4)]


def clip_nonnegative(values):
    return np.maximum(values, 0.0)


def build_gnet_args():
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


def build_ct_args():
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


def build_msm_args():
    base = OmegaConf.load("config/config.yaml")
    dataset_cfg = OmegaConf.load("config/dataset/cancer_sim.yaml")
    model_cfg = OmegaConf.load("config/backbone/msm.yaml")
    args = OmegaConf.merge(base, dataset_cfg, model_cfg)
    OmegaConf.set_struct(args, False)

    args.dataset.max_seq_length = 4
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


def safe_log1p(values):
    return np.log1p(values)


def safe_rmse(true_vals, pred_vals):
    if len(true_vals) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred_vals - true_vals) ** 2)))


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


def to_one_hot_treatments(action_ids):
    return np.eye(4, dtype=float)[action_ids]


def build_multiclass_action_ids(num_patients, a1, a2):
    action_ids = np.zeros((num_patients, 3), dtype=int)
    action_ids[:, 0] = 0
    action_ids[:, 1] = a1
    action_ids[:, 2] = a2
    return action_ids


def compute_split_metrics(true_map, pred_map, factual_a1, factual_a2):
    true_stack = np.stack([true_map[key] for key in ACTION_KEYS], axis=1)
    pred_stack = np.stack([pred_map[key] for key in ACTION_KEYS], axis=1)
    sq_errors = (pred_stack - true_stack) ** 2

    factual_idx = factual_a1.astype(int) * 4 + factual_a2.astype(int)
    factual_mask = np.zeros_like(sq_errors, dtype=bool)
    factual_mask[np.arange(len(factual_idx)), factual_idx] = True

    metrics = {
        "rmse_individual_factual": float(np.sqrt(np.mean(sq_errors[factual_mask]))),
        "rmse_individual_counterfactual": float(np.sqrt(np.mean(sq_errors[~factual_mask]))),
        "rmse_individual_both": float(np.sqrt(np.mean(sq_errors))),
    }

    factual_pair_errors = []
    counterfactual_pair_errors = []
    all_pair_errors = []
    all_pairs = [(a, b) for a in range(len(ACTION_KEYS)) for b in range(a + 1, len(ACTION_KEYS))]
    for i, factual_action in enumerate(factual_idx):
        for a, b in all_pairs:
            contrast_error = ((pred_stack[i, a] - pred_stack[i, b]) - (true_stack[i, a] - true_stack[i, b])) ** 2
            all_pair_errors.append(contrast_error)
            if a == factual_action or b == factual_action:
                factual_pair_errors.append(contrast_error)
            else:
                counterfactual_pair_errors.append(contrast_error)

    metrics["pehe_like_factual"] = float(np.sqrt(np.mean(factual_pair_errors)))
    metrics["pehe_like_counterfactual"] = float(np.sqrt(np.mean(counterfactual_pair_errors)))
    metrics["pehe_like_both"] = float(np.sqrt(np.mean(all_pair_errors)))
    return metrics


def save_scatter_grid(
    model_name,
    true_map,
    pred_map,
    factual_a1,
    factual_a2,
    output_path,
    use_log=False,
    y_label="Predicted Y3",
    title_suffix="",
    subtitle=None,
):
    fig, axes = plt.subplots(4, 4, figsize=(20, 20))
    for a1 in range(4):
        for a2 in range(4):
            ax = axes[a1][a2]
            true_vals = true_map[(a1, a2)]
            pred_vals = pred_map[(a1, a2)]
            x_vals = safe_log1p(true_vals) if use_log else true_vals
            y_vals = safe_log1p(pred_vals) if use_log else pred_vals
            factual_mask = (factual_a1 == a1) & (factual_a2 == a2)
            rmse_cf = safe_rmse(true_vals[~factual_mask], pred_vals[~factual_mask])
            rmse_fac = safe_rmse(true_vals[factual_mask], pred_vals[factual_mask])

            ax.scatter(
                x_vals[~factual_mask],
                y_vals[~factual_mask],
                alpha=0.3,
                s=8,
                color=COUNTERFACTUAL_COLOR,
                label="Counterfactual",
            )
            ax.scatter(
                x_vals[factual_mask],
                y_vals[factual_mask],
                alpha=0.7,
                s=12,
                color=FACTUAL_COLOR,
                label="Factual",
            )

            lim = [0.0, max(x_vals.max(), y_vals.max())]
            ax.plot(lim, lim, "r--", linewidth=1)
            ax.set_xlim(left=0.0)
            ax.set_ylim(bottom=0.0)
            title = (
                f"A1={TREATMENT_NAMES[a1]}, A2={TREATMENT_NAMES[a2]}"
                f"\nRMSE(cf)={rmse_cf:.3f}, RMSE(fac)={rmse_fac:.3f}"
            )
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("log1p(True Y3)" if use_log else "True Y3", fontsize=8)
            ax.set_ylabel(f"log1p({y_label})" if use_log else y_label, fontsize=8)
            if a1 == 0 and a2 == 0:
                ax.legend(fontsize=7, loc="upper left")

    suptitle = f"{model_name}: True vs {y_label} by Treatment Combination (A1 x A2)"
    if title_suffix:
        suptitle += f" {title_suffix}"
    if subtitle:
        suptitle += f"\n{subtitle}"
    plt.suptitle(suptitle, fontsize=14, y=1.02)
    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_cohort_scatter(model_name, true_map, pred_map, factual_a1, factual_a2, output_path, title_suffix="", use_log=False):
    fig, axes = plt.subplots(4, 4, figsize=(20, 20))
    cmap = plt.get_cmap("tab20", len(ACTION_KEYS))
    combo_to_color = {key: cmap(idx) for idx, key in enumerate(ACTION_KEYS)}
    combo_to_label = {
        key: f"A1={TREATMENT_NAMES[key[0]]}, A2={TREATMENT_NAMES[key[1]]}"
        for key in ACTION_KEYS
    }

    for cohort_key, ax in zip(ACTION_KEYS, axes.flat):
        cohort_mask = (factual_a1 == cohort_key[0]) & (factual_a2 == cohort_key[1])
        cohort_size = int(cohort_mask.sum())
        ax.set_title(
            f"A1={TREATMENT_NAMES[cohort_key[0]]}, A2={TREATMENT_NAMES[cohort_key[1]]} (n={cohort_size})",
            fontsize=9,
        )
        ax.set_xlabel("log1p(True Y)" if use_log else "True Y", fontsize=8)
        ax.set_ylabel("log1p(Predicted Y)" if use_log else "Predicted Y", fontsize=8)

        if cohort_size == 0:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue

        lo = np.inf
        hi = -np.inf
        for action_key in ACTION_KEYS:
            true_vals = true_map[action_key][cohort_mask]
            pred_vals = pred_map[action_key][cohort_mask]
            x_vals = safe_log1p(true_vals) if use_log else true_vals
            y_vals = safe_log1p(pred_vals) if use_log else pred_vals
            lo = min(lo, float(np.min(x_vals)), float(np.min(y_vals)))
            hi = max(hi, float(np.max(x_vals)), float(np.max(y_vals)))
            is_factual = action_key == cohort_key
            ax.scatter(
                x_vals,
                y_vals,
                alpha=0.9 if is_factual else 0.25,
                s=18 if is_factual else 8,
                color=combo_to_color[action_key],
                label=combo_to_label[action_key] if cohort_key == ACTION_KEYS[0] else None,
            )

        margin = 0.05 * (hi - lo) if hi > lo else 0.05
        lo, hi = lo - margin, hi + margin
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        if cohort_key == ACTION_KEYS[0]:
            ax.legend(fontsize=7, loc="upper left", ncol=2)

    suptitle = f"{model_name}: Cohort-wise True vs Predicted Y3 by Factual Treatment"
    if use_log:
        suptitle += " (log1p scale)"
    if title_suffix:
        suptitle += f" {title_suffix}"
    plt.suptitle(suptitle, fontsize=14, y=1.02)
    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def abduct_predictions(true_map, pred_map, factual_a1, factual_a2):
    true_stack = np.stack([true_map[key] for key in ACTION_KEYS], axis=1)
    pred_stack = np.stack([pred_map[key] for key in ACTION_KEYS], axis=1)
    factual_idx = factual_a1.astype(int) * 4 + factual_a2.astype(int)
    residual = true_stack[np.arange(len(factual_idx)), factual_idx] - pred_stack[np.arange(len(factual_idx)), factual_idx]
    return {key: clip_nonnegative(pred_map[key] + residual) for key in ACTION_KEYS}


def summarize_y_minima(true_map, pred_map):
    true_stack = np.stack([true_map[key] for key in ACTION_KEYS], axis=1)
    pred_stack = np.stack([pred_map[key] for key in ACTION_KEYS], axis=1)
    return {
        "min_true_y": float(np.min(true_stack)),
        "min_pred_y": float(np.min(pred_stack)),
    }


def run_gnet_with_raw_prev_outputs(model, action_ids, prev_outputs_raw, patient_types, scaling_params):
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])
    patient_type_mean = float(scaling_params["input_means"][1])
    patient_type_std = float(scaling_params["inputs_stds"][1])

    current_treatments = torch.tensor(to_one_hot_treatments(action_ids), dtype=torch.double)
    prev_treatments = torch.zeros_like(current_treatments)
    prev_treatments[:, 1:, :] = current_treatments[:, :-1, :]
    prev_outputs = torch.tensor((prev_outputs_raw - output_mean) / output_std, dtype=torch.double).unsqueeze(-1)
    static_features = torch.tensor(
        ((patient_types - patient_type_mean) / patient_type_std).reshape(-1, 1),
        dtype=torch.double,
    )
    batch = {
        "current_treatments": current_treatments,
        "prev_treatments": prev_treatments,
        "prev_outputs": prev_outputs,
        "static_features": static_features,
        "active_entries": torch.ones((prev_outputs_raw.shape[0], 3, 1), dtype=torch.double),
    }
    with torch.no_grad():
        outputs = model(batch)[:, :, 0].cpu().numpy()
    return clip_nonnegative(outputs * output_std + output_mean)


def rollout_predict_y3_gnet(model, y0, y1, patient_types, a1, a2, scaling_params):
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])
    patient_type_mean = float(scaling_params["input_means"][1])
    patient_type_std = float(scaling_params["inputs_stds"][1])

    num_patients = y0.shape[0]
    action_ids = build_multiclass_action_ids(num_patients, a1, a2)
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
    batch = {
        "current_treatments": current_treatments,
        "prev_treatments": prev_treatments,
        "prev_outputs": prev_outputs,
        "static_features": static_features,
        "active_entries": torch.ones((num_patients, 3, 1), dtype=torch.double),
    }

    with torch.no_grad():
        outputs = model(batch)[:, :, 0]
    prev_outputs[:, 2, 0] = outputs[:, 1]
    batch["prev_outputs"] = prev_outputs
    with torch.no_grad():
        outputs = model(batch)[:, :, 0]
    return clip_nonnegative(outputs[:, 2].cpu().numpy() * output_std + output_mean)


def rollout_predict_y3_ct(model, y0, y1, patient_types, a1, a2, scaling_params):
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])
    patient_type_mean = float(scaling_params["input_means"][1])
    patient_type_std = float(scaling_params["inputs_stds"][1])

    num_patients = y0.shape[0]
    action_ids = build_multiclass_action_ids(num_patients, a1, a2)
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
    batch = {
        "current_treatments": current_treatments,
        "prev_treatments": prev_treatments,
        "prev_outputs": prev_outputs,
        "static_features": static_features,
        "active_entries": torch.ones((num_patients, 3, 1), dtype=torch.double),
    }

    with torch.no_grad():
        _, outcome_pred, _ = model(batch)
    prev_outputs[:, 2, 0] = outcome_pred[:, 1, 0]
    batch["prev_outputs"] = prev_outputs
    with torch.no_grad():
        _, outcome_pred, _ = model(batch)
    return clip_nonnegative(outcome_pred[:, 2, 0].cpu().numpy() * output_std + output_mean)


def predict_y3_msm(msm_regressor, scaling_params, y0, y1, patient_types, a1, a2):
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
    dataset.subset_name = "short_eval"
    dataset.data = {
        "prev_treatments": prev_treatments,
        "current_treatments": current_treatments,
        "prev_outputs": prev_outputs,
        "static_features": static_features,
        "active_entries": active_entries,
    }

    inputs = msm_regressor.get_inputs(dataset, projection_horizon=1, tau=1)
    predicted_y3_scaled = msm_regressor.msm_regressor[1].predict(inputs).reshape(-1)
    return clip_nonnegative(predicted_y3_scaled * output_std + output_mean)


def evaluate_gnet_split(model, args, num_patients, split_seed, scaling_params):
    np.random.seed(split_seed)
    simulation_params = generate_params(
        num_patients=num_patients,
        chemo_coeff=args.dataset.chemo_coeff,
        radio_coeff=args.dataset.radio_coeff,
        window_size=args.dataset.window_size,
        lag=args.dataset.lag,
    )
    fixed_noise = 0.01 * np.random.randn(num_patients, SEQ_LENGTH)

    factual_sim = simulate_with_fixed_noise(
        simulation_params,
        seq_length=SEQ_LENGTH,
        assigned_actions=None,
        noise_array=fixed_noise,
    )
    factual_a1 = decode_action_ids(factual_sim["chemo_application"][:, 1], factual_sim["radio_application"][:, 1])
    factual_a2 = decode_action_ids(factual_sim["chemo_application"][:, 2], factual_sim["radio_application"][:, 2])

    y0 = factual_sim["cancer_volume"][:, 0]
    y1 = factual_sim["cancer_volume"][:, 1]
    patient_types = simulation_params["patient_types"]
    true_y3 = {}
    predicted_y3 = {}

    for a1 in range(4):
        for a2 in range(4):
            assigned_actions = build_assigned_actions(num_patients, SEQ_LENGTH, a1, a2)
            sim = simulate_with_fixed_noise(
                simulation_params,
                seq_length=SEQ_LENGTH,
                assigned_actions=assigned_actions,
                noise_array=fixed_noise,
            )
            true_y3[(a1, a2)] = sim["cancer_volume"][:, 3]
            predicted_y3[(a1, a2)] = rollout_predict_y3_gnet(
                model, y0, y1, patient_types, a1, a2, scaling_params
            )

    return {
        "true_Y3": true_y3,
        "predicted_Y3": predicted_y3,
        "factual_A1": factual_a1,
        "factual_A2": factual_a2,
        "summary_metrics": compute_split_metrics(true_y3, predicted_y3, factual_a1, factual_a2),
    }


def evaluate_ct_split(model, args, num_patients, split_seed, scaling_params):
    np.random.seed(split_seed)
    simulation_params = generate_params(
        num_patients=num_patients,
        chemo_coeff=args.dataset.chemo_coeff,
        radio_coeff=args.dataset.radio_coeff,
        window_size=args.dataset.window_size,
        lag=args.dataset.lag,
    )
    fixed_noise = 0.01 * np.random.randn(num_patients, SEQ_LENGTH)

    factual_sim = simulate_with_fixed_noise(
        simulation_params,
        seq_length=SEQ_LENGTH,
        assigned_actions=None,
        noise_array=fixed_noise,
    )
    factual_a1 = decode_action_ids(factual_sim["chemo_application"][:, 1], factual_sim["radio_application"][:, 1])
    factual_a2 = decode_action_ids(factual_sim["chemo_application"][:, 2], factual_sim["radio_application"][:, 2])

    y0 = factual_sim["cancer_volume"][:, 0]
    y1 = factual_sim["cancer_volume"][:, 1]
    patient_types = simulation_params["patient_types"]
    true_y3 = {}
    predicted_y3 = {}

    for a1 in range(4):
        for a2 in range(4):
            assigned_actions = build_assigned_actions(num_patients, SEQ_LENGTH, a1, a2)
            sim = simulate_with_fixed_noise(
                simulation_params,
                seq_length=SEQ_LENGTH,
                assigned_actions=assigned_actions,
                noise_array=fixed_noise,
            )
            true_y3[(a1, a2)] = sim["cancer_volume"][:, 3]
            predicted_y3[(a1, a2)] = rollout_predict_y3_ct(
                model, y0, y1, patient_types, a1, a2, scaling_params
            )

    return {
        "true_Y3": true_y3,
        "predicted_Y3": predicted_y3,
        "factual_A1": factual_a1,
        "factual_A2": factual_a2,
        "summary_metrics": compute_split_metrics(true_y3, predicted_y3, factual_a1, factual_a2),
    }


def evaluate_msm_split(msm_regressor, args, num_patients, split_seed, scaling_params):
    np.random.seed(split_seed)
    simulation_params = generate_params(
        num_patients=num_patients,
        chemo_coeff=args.dataset.chemo_coeff,
        radio_coeff=args.dataset.radio_coeff,
        window_size=args.dataset.window_size,
        lag=args.dataset.lag,
    )
    fixed_noise = 0.01 * np.random.randn(num_patients, SEQ_LENGTH)

    factual_sim = simulate_with_fixed_noise(
        simulation_params,
        seq_length=SEQ_LENGTH,
        assigned_actions=None,
        noise_array=fixed_noise,
    )
    factual_a1 = decode_action_ids(factual_sim["chemo_application"][:, 1], factual_sim["radio_application"][:, 1])
    factual_a2 = decode_action_ids(factual_sim["chemo_application"][:, 2], factual_sim["radio_application"][:, 2])

    y0 = factual_sim["cancer_volume"][:, 0]
    y1 = factual_sim["cancer_volume"][:, 1]
    patient_types = simulation_params["patient_types"]
    true_y3 = {}
    predicted_y3 = {}

    for a1 in range(4):
        for a2 in range(4):
            assigned_actions = build_assigned_actions(num_patients, SEQ_LENGTH, a1, a2)
            sim = simulate_with_fixed_noise(
                simulation_params,
                seq_length=SEQ_LENGTH,
                assigned_actions=assigned_actions,
                noise_array=fixed_noise,
            )
            true_y3[(a1, a2)] = sim["cancer_volume"][:, 3]
            predicted_y3[(a1, a2)] = predict_y3_msm(
                msm_regressor, scaling_params, y0, y1, patient_types, a1, a2
            )

    return {
        "true_Y3": true_y3,
        "predicted_Y3": predicted_y3,
        "factual_A1": factual_a1,
        "factual_A2": factual_a2,
        "summary_metrics": compute_split_metrics(true_y3, predicted_y3, factual_a1, factual_a2),
    }


def print_combined_table(split_name, results):
    print(f"\n{split_name} results")
    print("Model   Variant   RMSE_fact  RMSE_cf  RMSE_both  PEHE_fact  PEHE_cf  PEHE_both  MinTrueY  MinPredY")
    print("-----------------------------------------------------------------------------------------------------")
    for model_name in ["gnet", "ct", "msm"]:
        for variant in ["original", "abducted"]:
            metrics = results[model_name][split_name][variant]
            print(
                f"{model_name:<8}"
                f"{variant:<11}"
                f"{metrics['rmse_individual_factual']:>10.4f}"
                f"{metrics['rmse_individual_counterfactual']:>9.4f}"
                f"{metrics['rmse_individual_both']:>11.4f}"
                f"{metrics['pehe_like_factual']:>11.4f}"
                f"{metrics['pehe_like_counterfactual']:>9.4f}"
                f"{metrics['pehe_like_both']:>11.4f}"
                f"{metrics['min_true_y']:>10.4f}"
                f"{metrics['min_pred_y']:>10.4f}"
            )
def load_gnet():
    args = build_gnet_args()
    dataset_collection = SyntheticCancerDatasetCollection(**OmegaConf.to_container(args.dataset, resolve=True))
    dataset_collection.process_data_multi()
    ckpt_path = Path("outputs/gnet_short/best_ckpt_path.txt").read_text().strip()
    model = GNet(
        args,
        dataset_collection,
        autoregressive=True,
        has_vitals=False,
        projection_horizon=2,
    ).double()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, args, dataset_collection


def load_ct():
    args = build_ct_args()
    dataset_collection = SyntheticCancerDatasetCollection(**OmegaConf.to_container(args.dataset, resolve=True))
    dataset_collection.process_data_multi()
    args.model.dim_outcomes = dataset_collection.train_f.data["outputs"].shape[-1]
    args.model.dim_treatments = dataset_collection.train_f.data["current_treatments"].shape[-1]
    args.model.dim_vitals = dataset_collection.train_f.data["vitals"].shape[-1] if dataset_collection.has_vitals else 0
    args.model.dim_static_features = dataset_collection.train_f.data["static_features"].shape[-1]
    ckpt_path = Path("outputs/ct_short/best_ckpt_path.txt").read_text().strip()
    model = CT(
        args,
        dataset_collection,
        autoregressive=True,
        has_vitals=False,
        projection_horizon=2,
    ).double()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, args, dataset_collection


def load_msm():
    args = build_msm_args()
    dataset_collection = SyntheticCancerDatasetCollection(**OmegaConf.to_container(args.dataset, resolve=True))
    dataset_collection.process_data_multi()
    model_path = Path("outputs/msm_short/model_path.txt").read_text().strip()
    with open(model_path, "rb") as f:
        saved = pickle.load(f)
    return saved["msm_regressor"], args, dataset_collection


def main():
    seed_everything(10)

    gnet_model, gnet_args, gnet_data = load_gnet()
    gnet_scaling = gnet_data.train_f.scaling_params
    gnet_train = evaluate_gnet_split(
        gnet_model, gnet_args, gnet_args.dataset.num_patients["train"], gnet_args.dataset.seed, gnet_scaling
    )
    gnet_test = evaluate_gnet_split(
        gnet_model, gnet_args, NUM_PATIENTS, gnet_args.dataset.seed + 999, gnet_scaling
    )
    ct_model, ct_args, ct_data = load_ct()
    ct_scaling = ct_data.train_f.scaling_params
    ct_train = evaluate_ct_split(
        ct_model, ct_args, ct_args.dataset.num_patients["train"], ct_args.dataset.seed, ct_scaling
    )
    ct_test = evaluate_ct_split(
        ct_model, ct_args, NUM_PATIENTS, ct_args.dataset.seed + 999, ct_scaling
    )

    msm_model, msm_args, msm_data = load_msm()
    msm_scaling = msm_data.train_f.scaling_params
    msm_train = evaluate_msm_split(
        msm_model, msm_args, msm_args.dataset.num_patients["train"], msm_args.dataset.seed, msm_scaling
    )
    msm_test = evaluate_msm_split(
        msm_model, msm_args, NUM_PATIENTS, msm_args.dataset.seed + 999, msm_scaling
    )

    results = {
        "gnet": {"train": gnet_train, "test": gnet_test},
        "ct": {"train": ct_train, "test": ct_test},
        "msm": {"train": msm_train, "test": msm_test},
    }

    for model_name in ["gnet", "ct", "msm"]:
        for split_name in ["train", "test"]:
            split_results = results[model_name][split_name]
            split_results["abducted_Y3"] = abduct_predictions(
                split_results["true_Y3"],
                split_results["predicted_Y3"],
                split_results["factual_A1"],
                split_results["factual_A2"],
            )
            split_results["original"] = split_results["summary_metrics"]
            split_results["original"].update(
                summarize_y_minima(split_results["true_Y3"], split_results["predicted_Y3"])
            )
            split_results["abducted"] = compute_split_metrics(
                split_results["true_Y3"],
                split_results["abducted_Y3"],
                split_results["factual_A1"],
                split_results["factual_A2"],
            )
            split_results["abducted"].update(
                summarize_y_minima(split_results["true_Y3"], split_results["abducted_Y3"])
            )

    print_combined_table("train", results)
    print_combined_table("test", results)

    for model_name in ["gnet", "ct", "msm"]:
        test_results = results[model_name]["test"]
        save_scatter_grid(
            model_name.upper(),
            test_results["true_Y3"],
            test_results["predicted_Y3"],
            test_results["factual_A1"],
            test_results["factual_A2"],
            OUTPUT_DIR / f"scatter_{model_name}.png",
            use_log=False,
        )
        save_scatter_grid(
            model_name.upper(),
            test_results["true_Y3"],
            test_results["predicted_Y3"],
            test_results["factual_A1"],
            test_results["factual_A2"],
            OUTPUT_DIR / f"scatter_{model_name}_log1p.png",
            use_log=True,
        )
        save_scatter_grid(
            model_name.upper(),
            test_results["true_Y3"],
            test_results["abducted_Y3"],
            test_results["factual_A1"],
            test_results["factual_A2"],
            OUTPUT_DIR / f"scatter_{model_name}_abducted.png",
            use_log=False,
            y_label="Abducted Predicted Y3",
            subtitle="Factual-arm points lie exactly on the y=x diagonal by construction.",
        )
        save_scatter_grid(
            model_name.upper(),
            test_results["true_Y3"],
            test_results["abducted_Y3"],
            test_results["factual_A1"],
            test_results["factual_A2"],
            OUTPUT_DIR / f"scatter_{model_name}_abducted_log1p.png",
            use_log=True,
            y_label="Abducted Predicted Y3",
            subtitle="Factual-arm points lie exactly on the y=x diagonal by construction.",
        )
        save_cohort_scatter(
            model_name.upper(),
            test_results["true_Y3"],
            test_results["predicted_Y3"],
            test_results["factual_A1"],
            test_results["factual_A2"],
            OUTPUT_DIR / f"scatter_{model_name}_cohort.png",
        )
        save_cohort_scatter(
            model_name.upper(),
            test_results["true_Y3"],
            test_results["predicted_Y3"],
            test_results["factual_A1"],
            test_results["factual_A2"],
            OUTPUT_DIR / f"scatter_{model_name}_cohort_log1p.png",
            use_log=True,
        )

    plt.figure(figsize=(6, 4))
    model_names = ["gnet", "ct", "msm"]
    rmse_values = [
        results["gnet"]["test"]["summary_metrics"]["rmse_individual_counterfactual"],
        results["ct"]["test"]["summary_metrics"]["rmse_individual_counterfactual"],
        results["msm"]["test"]["summary_metrics"]["rmse_individual_counterfactual"],
    ]
    plt.bar([name.upper() for name in model_names], rmse_values, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    plt.ylabel("RMSE Individual Counterfactual")
    plt.title("Short-Horizon Counterfactual RMSE Comparison")
    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_DIR / "rmse_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved combined evaluation outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
