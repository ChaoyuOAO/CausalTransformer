import logging
from copy import deepcopy

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from src.data.dataset_collection import SyntheticDatasetCollection
from src.data.simple_sim.dgp import ORIGINAL_SIMPLE_VARIANT, simulate_simple_factual


logger = logging.getLogger(__name__)


def get_scaling_params(sim):
    real_idx = ["trajectory", "treatment_application"]
    means = {}
    stds = {}
    seq_lengths = sim["sequence_lengths"]
    for key in real_idx:
        active_values = []
        for i in range(seq_lengths.shape[0]):
            end = int(seq_lengths[i])
            active_values += list(sim[key][i, :end])
        means[key] = float(np.mean(active_values))
        stds[key] = float(np.std(active_values))
        if stds[key] == 0.0:
            stds[key] = 1.0

    means["static_features"] = float(np.mean(sim["static_features_raw"]))
    stds["static_features"] = float(np.std(sim["static_features_raw"]))
    if stds["static_features"] == 0.0:
        stds["static_features"] = 1.0

    return pd.Series(means), pd.Series(stds)


class SimpleDGPDataset(Dataset):
    def __init__(
        self,
        num_patients,
        subset_name,
        variant=ORIGINAL_SIMPLE_VARIANT,
        seed=None,
        treatment_mode="multilabel",
        **dgp_kwargs,
    ):
        self.subset_name = subset_name
        self.treatment_mode = treatment_mode
        self.processed = False
        self.processed_sequential = False
        self.processed_autoregressive = False
        self.exploded = False
        self.norm_const = 1.0

        self.variant = variant
        factual = simulate_simple_factual(num_patients, variant=variant, seed=seed, **dgp_kwargs)
        self.params = dict(dgp_kwargs)
        self.data = self._to_model_style(factual)

    @staticmethod
    def _to_model_style(factual):
        N = factual["X0"].shape[0]
        trajectory = np.stack([factual["X0"], factual["X0"], factual["X1"], factual["Y"]], axis=1)
        treatment_application = np.zeros((N, 4), dtype=float)
        treatment_application[:, 1] = factual["A0"]
        treatment_application[:, 2] = factual["A1"]
        sequence_lengths = np.full(N, 3, dtype=float)
        static_features_raw = np.zeros(N, dtype=float)

        return {
            "trajectory": trajectory,
            "treatment_application": treatment_application,
            "sequence_lengths": sequence_lengths,
            "static_features_raw": static_features_raw,
            "variant": factual["variant"],
            "X0": factual["X0"],
            "A0": factual["A0"],
            "X1": factual["X1"],
            "A1": factual["A1"],
            "Y": factual["Y"],
            "E1": factual["E1"],
            "EY": factual["EY"],
        }

    def __getitem__(self, index):
        result = {k: v[index] for k, v in self.data.items() if hasattr(v, "__len__") and len(v) == len(self)}
        if hasattr(self, "encoder_r"):
            if "original_index" in self.data:
                result.update({"encoder_r": self.encoder_r[int(result["original_index"])]})
            else:
                result.update({"encoder_r": self.encoder_r[index]})
        return result

    def __len__(self):
        if "current_covariates" in self.data:
            return self.data["current_covariates"].shape[0]
        return self.data["trajectory"].shape[0]

    def get_scaling_params(self):
        return get_scaling_params(self.data)

    def process_data(self, scaling_params):
        if self.processed:
            return self.data

        logger.info(f"Processing {self.subset_name} simple dataset before training")

        mean, std = scaling_params
        horizon = 1
        offset = 1

        mean["treatment_application"] = 0
        std["treatment_application"] = 1

        input_means = mean[["trajectory", "static_features", "treatment_application"]].values.flatten()
        input_stds = std[["trajectory", "static_features", "treatment_application"]].values.flatten()

        trajectory = (self.data["trajectory"] - mean["trajectory"]) / std["trajectory"]
        static_features = (self.data["static_features_raw"] - mean["static_features"]) / std["static_features"]
        static_features = np.stack([static_features for _ in range(trajectory.shape[1])], axis=1)

        treatment_application = self.data["treatment_application"]
        sequence_lengths = self.data["sequence_lengths"]

        treatments = treatment_application[:, :-offset, np.newaxis]
        self.data["prev_treatments"] = treatments[:, :-1, :]
        self.data["current_treatments"] = treatments

        current_covariates = np.concatenate(
            [trajectory[:, :-offset, np.newaxis], static_features[:, :-offset, np.newaxis]],
            axis=-1,
        )
        outputs = trajectory[:, horizon:, np.newaxis]

        output_means = mean[["trajectory"]].values.flatten()[0]
        output_stds = std[["trajectory"]].values.flatten()[0]

        active_entries = np.zeros(outputs.shape)
        for i in range(sequence_lengths.shape[0]):
            sequence_length = int(sequence_lengths[i])
            active_entries[i, :sequence_length, :] = 1

        self.data["current_covariates"] = current_covariates
        self.data["outputs"] = outputs
        self.data["active_entries"] = active_entries
        self.data["unscaled_outputs"] = outputs * std["trajectory"] + mean["trajectory"]
        self.scaling_params = {
            "input_means": input_means,
            "inputs_stds": input_stds,
            "output_means": output_means,
            "output_stds": output_stds,
        }

        self.data["prev_outputs"] = current_covariates[:, :, :1]
        self.data["static_features"] = current_covariates[:, 0, 1:]
        zero_init_treatment = np.zeros((current_covariates.shape[0], 1, self.data["prev_treatments"].shape[-1]))
        self.data["prev_treatments"] = np.concatenate([zero_init_treatment, self.data["prev_treatments"]], axis=1)

        self.processed = True
        return self.data

    def explode_trajectories(self, projection_horizon):
        assert self.processed

        outputs = self.data["outputs"]
        prev_outputs = self.data["prev_outputs"]
        sequence_lengths = self.data["sequence_lengths"]
        active_entries = self.data["active_entries"]
        current_treatments = self.data["current_treatments"]
        previous_treatments = self.data["prev_treatments"]
        static_features = self.data["static_features"]
        if "stabilized_weights" in self.data:
            stabilized_weights = self.data["stabilized_weights"]

        num_patients, max_seq_length, _ = outputs.shape
        num_seq2seq_rows = num_patients * max_seq_length

        seq2seq_previous_treatments = np.zeros((num_seq2seq_rows, max_seq_length, previous_treatments.shape[-1]))
        seq2seq_current_treatments = np.zeros((num_seq2seq_rows, max_seq_length, current_treatments.shape[-1]))
        seq2seq_static_features = np.zeros((num_seq2seq_rows, static_features.shape[-1]))
        seq2seq_outputs = np.zeros((num_seq2seq_rows, max_seq_length, outputs.shape[-1]))
        seq2seq_prev_outputs = np.zeros((num_seq2seq_rows, max_seq_length, prev_outputs.shape[-1]))
        seq2seq_active_entries = np.zeros((num_seq2seq_rows, max_seq_length, active_entries.shape[-1]))
        seq2seq_sequence_lengths = np.zeros(num_seq2seq_rows)
        if "stabilized_weights" in self.data:
            seq2seq_stabilized_weights = np.zeros((num_seq2seq_rows, max_seq_length))

        total_seq2seq_rows = 0
        for i in range(num_patients):
            sequence_length = int(sequence_lengths[i])
            for t in range(projection_horizon, sequence_length):
                seq2seq_active_entries[total_seq2seq_rows, :(t + 1), :] = active_entries[i, :(t + 1), :]
                if "stabilized_weights" in self.data:
                    seq2seq_stabilized_weights[total_seq2seq_rows, :(t + 1)] = stabilized_weights[i, :(t + 1)]
                seq2seq_previous_treatments[total_seq2seq_rows, :(t + 1), :] = previous_treatments[i, :(t + 1), :]
                seq2seq_current_treatments[total_seq2seq_rows, :(t + 1), :] = current_treatments[i, :(t + 1), :]
                seq2seq_outputs[total_seq2seq_rows, :(t + 1), :] = outputs[i, :(t + 1), :]
                seq2seq_prev_outputs[total_seq2seq_rows, :(t + 1), :] = prev_outputs[i, :(t + 1), :]
                seq2seq_sequence_lengths[total_seq2seq_rows] = t + 1
                seq2seq_static_features[total_seq2seq_rows] = static_features[i]
                total_seq2seq_rows += 1

        new_data = {
            "prev_treatments": seq2seq_previous_treatments[:total_seq2seq_rows],
            "current_treatments": seq2seq_current_treatments[:total_seq2seq_rows],
            "static_features": seq2seq_static_features[:total_seq2seq_rows],
            "prev_outputs": seq2seq_prev_outputs[:total_seq2seq_rows],
            "outputs": seq2seq_outputs[:total_seq2seq_rows],
            "unscaled_outputs": (
                seq2seq_outputs[:total_seq2seq_rows] * self.scaling_params["output_stds"]
                + self.scaling_params["output_means"]
            ),
            "sequence_lengths": seq2seq_sequence_lengths[:total_seq2seq_rows],
            "active_entries": seq2seq_active_entries[:total_seq2seq_rows],
        }
        if "stabilized_weights" in self.data:
            new_data["stabilized_weights"] = seq2seq_stabilized_weights[:total_seq2seq_rows]

        self.data = new_data
        self.exploded = True


class SimpleDGPDatasetCollection(SyntheticDatasetCollection):
    def __init__(
        self,
        num_patients,
        seed=10,
        variant=ORIGINAL_SIMPLE_VARIANT,
        treatment_mode="multilabel",
        projection_horizon=2,
        **kwargs,
    ):
        super().__init__()
        self.seed = seed
        self.variant = variant
        self.projection_horizon = projection_horizon
        self.autoregressive = True
        self.has_vitals = False
        self.dgp_kwargs = kwargs
        self.treatment_mode = treatment_mode

        self.train_f = SimpleDGPDataset(
            num_patients["train"], "train",
            variant=variant, seed=seed, treatment_mode=treatment_mode, **kwargs
        )
        self.val_f = SimpleDGPDataset(
            num_patients["val"], "val",
            variant=variant, seed=seed + 1, treatment_mode=treatment_mode, **kwargs
        )
        self.test_cf_one_step = SimpleDGPDataset(
            num_patients["test"], "test",
            variant=variant, seed=seed + 999, treatment_mode=treatment_mode, **kwargs
        )
        self.test_cf_treatment_seq = SimpleDGPDataset(
            num_patients["test"], "test",
            variant=variant, seed=seed + 1000, treatment_mode=treatment_mode, **kwargs
        )
        self.train_scaling_params = self.train_f.get_scaling_params()

    def process_data_multi(self):
        self.train_f.process_data(self.train_scaling_params)
        self.val_f.process_data(self.train_scaling_params)
        self.test_cf_one_step.process_data(self.train_scaling_params)
        self.test_cf_treatment_seq.process_data(self.train_scaling_params)
        self.processed_data_multi = True
