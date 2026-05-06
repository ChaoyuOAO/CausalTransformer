import sys
sys.path.insert(0, '.')

import argparse
import pickle
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything

from src.data.simple_sim.dataset import SimpleDGPDatasetCollection
from src.data.simple_sim.dgp import compute_counterfactuals
from src.models.ct import CT
from src.models.gnet import GNet


torch.set_default_dtype(torch.double)

NUM_PATIENTS = 1000
MEANINGFUL_ACTIONS = [0, 1]
TREATMENT_NAMES = {0: "0", 1: "1"}
FACTUAL_COLOR = "#FF9800"
COUNTERFACTUAL_COLOR = "#2196F3"
ACTION_KEYS = [(a0, a1) for a0 in range(2) for a1 in range(2)]


def safe_rmse(true_vals, pred_vals):
    if len(true_vals) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred_vals - true_vals) ** 2)))


def build_gnet_args():
    base = OmegaConf.load("config/config.yaml")
    model_cfg = OmegaConf.load("config/backbone/gnet.yaml")
    args = OmegaConf.merge(base, model_cfg)
    OmegaConf.set_struct(args, False)
    args.exp.seed = 10
    args.exp.gpus = 0
    args.dataset.max_seq_length = 4
    args.dataset.projection_horizon = 2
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


def build_ct_args():
    base = OmegaConf.load("config/config.yaml")
    model_cfg = OmegaConf.load("config/backbone/ct.yaml")
    args = OmegaConf.merge(base, model_cfg)
    OmegaConf.set_struct(args, False)
    args.exp.seed = 10
    args.exp.gpus = 0
    args.exp.weights_ema = True
    args.exp.alpha = 0.01
    args.exp.beta = 0.99
    args.exp.balancing = "domain_confusion"
    args.exp.update_alpha = False
    args.dataset.max_seq_length = 4
    args.dataset.projection_horizon = 2
    args.dataset.treatment_mode = "multilabel"
    args.model.multi.max_seq_length = 6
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
    args.model.dim_treatments = 1
    args.model.dim_vitals = 0
    args.model.dim_static_features = 1
    args.model.dim_outcomes = 1
    return args


def build_msm_args():
    base = OmegaConf.load("config/config.yaml")
    model_cfg = OmegaConf.load("config/backbone/msm.yaml")
    args = OmegaConf.merge(base, model_cfg)
    OmegaConf.set_struct(args, False)
    args.exp.seed = 10
    args.exp.gpus = 0
    args.dataset.max_seq_length = 4
    args.dataset.projection_horizon = 1
    args.dataset.treatment_mode = "multilabel"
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


def output_dir_for_variant(variant):
    return Path(f"outputs/simple_eval{variant_suffix(variant)}")


def load_gnet_model(dataset_collection, variant):
    args = build_gnet_args()
    ckpt_path = Path(f"outputs/gnet_simple{variant_suffix(variant)}/best_ckpt_path.txt").read_text().strip()
    model = GNet(args, dataset_collection, autoregressive=True, has_vitals=False, projection_horizon=2).double()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def load_ct_model(dataset_collection, variant):
    args = build_ct_args()
    ckpt_path = Path(f"outputs/ct_simple{variant_suffix(variant)}/best_ckpt_path.txt").read_text().strip()
    model = CT(args, dataset_collection, autoregressive=True, has_vitals=False, projection_horizon=2).double()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def load_msm_model(variant):
    model_path = Path(f"outputs/msm_simple{variant_suffix(variant)}/model_path.txt").read_text().strip()
    with open(model_path, "rb") as f:
        saved = pickle.load(f)
    return saved["msm_regressor"]


def to_binary_treatments(action_ids):
    return action_ids[..., np.newaxis].astype(float)


def build_action_ids(num_patients, a0, a1):
    action_ids = np.zeros((num_patients, 3), dtype=int)
    action_ids[:, 1] = a0
    action_ids[:, 2] = a1
    return action_ids


def run_gnet_with_raw_prev_outputs(model, action_ids, prev_outputs_raw, output_mean, output_std):
    num_patients = prev_outputs_raw.shape[0]
    current_treatments = torch.tensor(to_binary_treatments(action_ids), dtype=torch.double)
    prev_treatments = torch.zeros_like(current_treatments)
    prev_treatments[:, 1:, :] = current_treatments[:, :-1, :]
    prev_outputs = torch.tensor((prev_outputs_raw - output_mean) / output_std, dtype=torch.double).unsqueeze(-1)
    static_features = torch.zeros((num_patients, 1), dtype=torch.double)
    batch = {
        "current_treatments": current_treatments,
        "prev_treatments": prev_treatments,
        "prev_outputs": prev_outputs,
        "static_features": static_features,
        "active_entries": torch.ones((num_patients, 3, 1), dtype=torch.double),
    }
    with torch.no_grad():
        outputs = model(batch)[:, :, 0].cpu().numpy()
    return outputs * output_std + output_mean


def rollout_predict_y3_gnet(model, x0_obs, x1_obs, patient_types, a0, a1, scaling_params):
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])
    num_patients = x0_obs.shape[0]
    action_ids = np.zeros((num_patients, 3), dtype=int)
    action_ids[:, 1] = a0
    action_ids[:, 2] = a1
    current_treatments = torch.tensor(to_binary_treatments(action_ids), dtype=torch.double)
    prev_treatments = torch.zeros_like(current_treatments)
    prev_treatments[:, 1:, :] = current_treatments[:, :-1, :]
    prev_outputs = torch.zeros((num_patients, 3, 1), dtype=torch.double)
    prev_outputs[:, 0, 0] = torch.tensor((x0_obs - output_mean) / output_std, dtype=torch.double)
    prev_outputs[:, 1, 0] = torch.tensor((x1_obs - output_mean) / output_std, dtype=torch.double)
    static_features = torch.zeros((num_patients, 1), dtype=torch.double)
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
    return outputs[:, 2].cpu().numpy() * output_std + output_mean


def rollout_predict_y3_ct(model, x0_obs, x1_obs, patient_types, a0, a1, scaling_params):
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])
    num_patients = x0_obs.shape[0]
    action_ids = np.zeros((num_patients, 3), dtype=int)
    action_ids[:, 1] = a0
    action_ids[:, 2] = a1
    current_treatments = torch.tensor(to_binary_treatments(action_ids), dtype=torch.double)
    prev_treatments = torch.zeros_like(current_treatments)
    prev_treatments[:, 1:, :] = current_treatments[:, :-1, :]
    prev_outputs = torch.zeros((num_patients, 3, 1), dtype=torch.double)
    prev_outputs[:, 0, 0] = torch.tensor((x0_obs - output_mean) / output_std, dtype=torch.double)
    prev_outputs[:, 1, 0] = torch.tensor((x1_obs - output_mean) / output_std, dtype=torch.double)
    static_features = torch.zeros((num_patients, 1), dtype=torch.double)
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
    return outcome_pred[:, 2, 0].cpu().numpy() * output_std + output_mean


def rollout_predict_y3_msm(msm_regressor, x0_obs, x1_obs, patient_types, a0, a1, scaling_params):
    output_mean = float(scaling_params["output_means"])
    output_std = float(scaling_params["output_stds"])

    num_patients = x0_obs.shape[0]
    static_features = np.zeros((num_patients, 1), dtype=float)

    step1 = SimpleNamespace()
    step1.data = {
        "prev_treatments": np.zeros((num_patients, 2, 1), dtype=float),
        "current_treatments": np.zeros((num_patients, 2, 1), dtype=float),
        "prev_outputs": np.zeros((num_patients, 2, 1), dtype=float),
        "static_features": static_features,
        "active_entries": np.ones((num_patients, 2, 1), dtype=float),
    }
    step1.data["current_treatments"][:, 1, 0] = float(a0)
    step1.data["prev_outputs"][:, 0, 0] = (x0_obs - output_mean) / output_std
    step1.data["prev_outputs"][:, 1, 0] = (x1_obs - output_mean) / output_std
    l1_pred_scaled = msm_regressor.msm_regressor[0].predict(msm_regressor.get_inputs(step1, projection_horizon=0, tau=0)).reshape(-1)

    step2 = SimpleNamespace()
    step2.data = {
        "prev_treatments": np.zeros((num_patients, 3, 1), dtype=float),
        "current_treatments": np.zeros((num_patients, 3, 1), dtype=float),
        "prev_outputs": np.zeros((num_patients, 3, 1), dtype=float),
        "static_features": static_features,
        "active_entries": np.ones((num_patients, 3, 1), dtype=float),
    }
    step2.data["current_treatments"][:, 1, 0] = float(a0)
    step2.data["current_treatments"][:, 2, 0] = float(a1)
    step2.data["prev_treatments"][:, 2, 0] = float(a0)
    step2.data["prev_outputs"][:, 0, 0] = (x0_obs - output_mean) / output_std
    step2.data["prev_outputs"][:, 1, 0] = (x1_obs - output_mean) / output_std
    step2.data["prev_outputs"][:, 2, 0] = l1_pred_scaled
    y_pred_scaled = msm_regressor.msm_regressor[0].predict(msm_regressor.get_inputs(step2, projection_horizon=0, tau=0)).reshape(-1)
    return y_pred_scaled * output_std + output_mean


def compute_split_metrics(true_map, pred_map, factual_a0, factual_a1):
    keys = sorted(true_map)
    true_stack = np.stack([true_map[key] for key in keys], axis=1)
    pred_stack = np.stack([pred_map[key] for key in keys], axis=1)
    sq_errors = (pred_stack - true_stack) ** 2

    factual_idx = factual_a0.astype(int) * 2 + factual_a1.astype(int)
    factual_mask = np.zeros_like(sq_errors, dtype=bool)
    factual_mask[np.arange(len(factual_idx)), factual_idx] = True

    factual_pair_errors = []
    counterfactual_pair_errors = []
    all_pair_errors = []
    all_pairs = [(a, b) for a in range(len(keys)) for b in range(a + 1, len(keys))]
    for i, factual_action in enumerate(factual_idx):
        for a, b in all_pairs:
            contrast_error = ((pred_stack[i, a] - pred_stack[i, b]) - (true_stack[i, a] - true_stack[i, b])) ** 2
            all_pair_errors.append(contrast_error)
            if a == factual_action or b == factual_action:
                factual_pair_errors.append(contrast_error)
            else:
                counterfactual_pair_errors.append(contrast_error)

    return {
        "rmse_factual": float(np.sqrt(np.mean(sq_errors[factual_mask]))),
        "rmse_counterfactual": float(np.sqrt(np.mean(sq_errors[~factual_mask]))),
        "rmse_both": float(np.sqrt(np.mean(sq_errors))),
        "pehe_factual": float(np.sqrt(np.mean(factual_pair_errors))),
        "pehe_counterfactual": float(np.sqrt(np.mean(counterfactual_pair_errors))),
        "pehe_both": float(np.sqrt(np.mean(all_pair_errors))),
    }


def save_scatter(model_name, true_map, pred_map, factual_a0, factual_a1, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, (a0, a1) in zip(axes.flat, ACTION_KEYS):
        true_vals = true_map[(a0, a1)]
        pred_vals = pred_map[(a0, a1)]
        factual_mask = (factual_a0 == a0) & (factual_a1 == a1)
        rmse_cf = safe_rmse(true_vals[~factual_mask], pred_vals[~factual_mask])
        rmse_fac = safe_rmse(true_vals[factual_mask], pred_vals[factual_mask])
        ax.scatter(
            true_vals[~factual_mask],
            pred_vals[~factual_mask],
            alpha=0.3,
            s=8,
            color=COUNTERFACTUAL_COLOR,
            label="Counterfactual",
        )
        ax.scatter(
            true_vals[factual_mask],
            pred_vals[factual_mask],
            alpha=0.7,
            s=12,
            color=FACTUAL_COLOR,
            label="Factual",
        )
        lo = min(true_vals.min(), pred_vals.min())
        hi = max(true_vals.max(), pred_vals.max())
        margin = 0.05 * (hi - lo)
        lo, hi = lo - margin, hi + margin
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(
            f"A0={TREATMENT_NAMES[a0]}, A1={TREATMENT_NAMES[a1]}"
            f"\nRMSE(cf)={rmse_cf:.3f}, RMSE(fac)={rmse_fac:.3f}"
        )
        ax.set_xlabel("True Y")
        ax.set_ylabel("Predicted Y")
        if a0 == 0 and a1 == 0:
            ax.legend(loc="upper left", fontsize=8)
    plt.suptitle(f"{model_name}: True vs Predicted Y")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def abduct_predictions(true_map, pred_map, factual_a0, factual_a1):
    true_stack = np.stack([true_map[key] for key in ACTION_KEYS], axis=1)
    pred_stack = np.stack([pred_map[key] for key in ACTION_KEYS], axis=1)
    factual_idx = factual_a0.astype(int) * 2 + factual_a1.astype(int)
    residual = true_stack[np.arange(len(factual_idx)), factual_idx] - pred_stack[np.arange(len(factual_idx)), factual_idx]
    return {key: pred_map[key] + residual for key in ACTION_KEYS}


def save_abducted_scatter(model_name, true_map, pred_map, factual_a0, factual_a1, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, (a0, a1) in zip(axes.flat, ACTION_KEYS):
        true_vals = true_map[(a0, a1)]
        pred_vals = pred_map[(a0, a1)]
        factual_mask = (factual_a0 == a0) & (factual_a1 == a1)
        rmse_cf = safe_rmse(true_vals[~factual_mask], pred_vals[~factual_mask])
        rmse_fac = safe_rmse(true_vals[factual_mask], pred_vals[factual_mask])

        ax.scatter(
            true_vals[~factual_mask],
            pred_vals[~factual_mask],
            alpha=0.3,
            s=8,
            color=COUNTERFACTUAL_COLOR,
            label="Counterfactual",
        )
        ax.scatter(
            true_vals[factual_mask],
            pred_vals[factual_mask],
            alpha=0.7,
            s=12,
            color=FACTUAL_COLOR,
            label="Factual",
        )
        lo = min(true_vals.min(), pred_vals.min())
        hi = max(true_vals.max(), pred_vals.max())
        margin = 0.05 * (hi - lo) if hi > lo else 0.05
        lo, hi = lo - margin, hi + margin
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(
            f"A0={TREATMENT_NAMES[a0]}, A1={TREATMENT_NAMES[a1]}"
            f"\nRMSE(cf)={rmse_cf:.3f}, RMSE(fac)={rmse_fac:.3f}"
        )
        ax.set_xlabel("True Y")
        ax.set_ylabel("Abducted Predicted Y")
        if a0 == 0 and a1 == 0:
            ax.legend(loc="upper left", fontsize=8)

    plt.suptitle(
        f"{model_name}: True vs Abducted Predicted Y\n"
        "Factual-arm points lie exactly on the y=x diagonal by construction."
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_cohort_scatter(model_name, true_map, pred_map, factual_a0, factual_a1, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    combo_colors = [plt.get_cmap("tab10")(idx) for idx in range(len(ACTION_KEYS))]
    combo_to_color = {key: combo_colors[idx] for idx, key in enumerate(ACTION_KEYS)}
    combo_to_label = {
        key: f"A0={TREATMENT_NAMES[key[0]]}, A1={TREATMENT_NAMES[key[1]]}"
        for key in ACTION_KEYS
    }

    for ax, cohort_key in zip(axes.flat, ACTION_KEYS):
        cohort_mask = (factual_a0 == cohort_key[0]) & (factual_a1 == cohort_key[1])
        cohort_size = int(cohort_mask.sum())
        ax.set_title(
            f"A0={TREATMENT_NAMES[cohort_key[0]]}, A1={TREATMENT_NAMES[cohort_key[1]]} (n={cohort_size})"
        )
        ax.set_xlabel("True Y")
        ax.set_ylabel("Predicted Y")

        if cohort_size == 0:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue

        lo = np.inf
        hi = -np.inf
        for action_key in ACTION_KEYS:
            true_vals = true_map[action_key][cohort_mask]
            pred_vals = pred_map[action_key][cohort_mask]
            x_vals = true_vals
            y_vals = pred_vals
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
            ax.legend(loc="upper left", fontsize=8)

    plt.suptitle(f"{model_name}: Cohort-wise True vs Predicted Y")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_true_map(dataset, variant):
    cf = compute_counterfactuals(
        dataset.data["X0"],
        dataset.data["E1"],
        dataset.data["EY"],
        variant=variant,
        **dataset.params,
    )
    return {
        (a0, a1): cf["Y_cf"][:, a0, a1]
        for a0 in MEANINGFUL_ACTIONS
        for a1 in MEANINGFUL_ACTIONS
    }


def build_predictions(models, x0_obs, x1_obs, patient_types, scaling_params):
    predictions = {"gnet": {}, "ct": {}, "msm": {}}
    for a0 in MEANINGFUL_ACTIONS:
        for a1 in MEANINGFUL_ACTIONS:
            predictions["gnet"][(a0, a1)] = rollout_predict_y3_gnet(
                models["gnet"], x0_obs, x1_obs, patient_types, a0, a1, scaling_params
            )
            predictions["ct"][(a0, a1)] = rollout_predict_y3_ct(
                models["ct"], x0_obs, x1_obs, patient_types, a0, a1, scaling_params
            )
            predictions["msm"][(a0, a1)] = rollout_predict_y3_msm(
                models["msm"], x0_obs, x1_obs, patient_types, a0, a1, scaling_params
            )
    return predictions


def evaluate_dataset_split(dataset, variant, scaling_params, models):
    factual_a0 = dataset.data["A0"].astype(int)
    factual_a1 = dataset.data["A1"].astype(int)
    x0_obs = dataset.data["X0"]
    x1_obs = dataset.data["X1"]
    patient_types = np.zeros(len(factual_a0), dtype=float)

    true_map = build_true_map(dataset, variant)
    predictions = build_predictions(models, x0_obs, x1_obs, patient_types, scaling_params)

    results = {}
    for model_name, pred_map in predictions.items():
        pred_abd_map = abduct_predictions(true_map, pred_map, factual_a0, factual_a1)
        results[model_name] = {
            "original": compute_split_metrics(true_map, pred_map, factual_a0, factual_a1),
            "abducted": compute_split_metrics(true_map, pred_abd_map, factual_a0, factual_a1),
            "pred_map": pred_map,
            "pred_abd_map": pred_abd_map,
        }

    return {
        "true_map": true_map,
        "factual_a0": factual_a0,
        "factual_a1": factual_a1,
        "results": results,
    }


def print_combined_table(split_name, split_results):
    print(f"\n{split_name} results")
    print("Model   Variant   RMSE_fact  RMSE_cf  RMSE_both  PEHE_fact  PEHE_cf  PEHE_both")
    print("--------------------------------------------------------------------------------")
    for model_name in ["gnet", "ct", "msm"]:
        for variant in ["original", "abducted"]:
            m = split_results["results"][model_name][variant]
            print(
                f"{model_name:<8}"
                f"{variant:<11}"
                f"{m['rmse_factual']:>10.4f}"
                f"{m['rmse_counterfactual']:>9.4f}"
                f"{m['rmse_both']:>11.4f}"
                f"{m['pehe_factual']:>11.4f}"
                f"{m['pehe_counterfactual']:>9.4f}"
                f"{m['pehe_both']:>11.4f}"
            )
def main():
    cli_args = parse_args()
    seed_everything(10)
    np.random.seed(999)
    output_dir = output_dir_for_variant(cli_args.variant)
    dataset_collection = SimpleDGPDatasetCollection(
        num_patients={"train": 5000, "val": 500, "test": NUM_PATIENTS},
        seed=10,
        variant=cli_args.variant,
        treatment_mode="multilabel",
    )
    dataset_collection.process_data_multi()
    scaling_params = dataset_collection.train_f.scaling_params

    gnet_model = load_gnet_model(dataset_collection, cli_args.variant)
    ct_model = load_ct_model(dataset_collection, cli_args.variant)
    msm_model = load_msm_model(cli_args.variant)
    models = {"gnet": gnet_model, "ct": ct_model, "msm": msm_model}

    train_split = evaluate_dataset_split(dataset_collection.train_f, cli_args.variant, scaling_params, models)
    test_split = evaluate_dataset_split(dataset_collection.test_cf_one_step, cli_args.variant, scaling_params, models)

    output_dir.mkdir(parents=True, exist_ok=True)
    print_combined_table("train", train_split)
    print_combined_table("test", test_split)

    for model_name in ["gnet", "ct", "msm"]:
        model_test = test_split["results"][model_name]
        save_scatter(
            model_name.upper(),
            test_split["true_map"],
            model_test["pred_map"],
            test_split["factual_a0"],
            test_split["factual_a1"],
            output_dir / f"scatter_{model_name}.png",
        )
        save_abducted_scatter(
            model_name.upper(),
            test_split["true_map"],
            model_test["pred_abd_map"],
            test_split["factual_a0"],
            test_split["factual_a1"],
            output_dir / f"scatter_{model_name}_abducted.png",
        )
        save_cohort_scatter(
            model_name.upper(),
            test_split["true_map"],
            model_test["pred_map"],
            test_split["factual_a0"],
            test_split["factual_a1"],
            output_dir / f"scatter_{model_name}_cohort.png",
        )
    plt.figure(figsize=(6, 4))
    names = ["gnet", "ct", "msm"]
    vals = [
        test_split["results"]["gnet"]["original"]["rmse_counterfactual"],
        test_split["results"]["ct"]["original"]["rmse_counterfactual"],
        test_split["results"]["msm"]["original"]["rmse_counterfactual"],
    ]
    plt.bar([name.upper() for name in names], vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    plt.ylabel("RMSE Counterfactual")
    plt.title("Counterfactual RMSE Comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "rmse_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
