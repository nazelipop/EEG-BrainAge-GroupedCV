# Auto-generated from models/nlp/cnn1d/CNN1D.ipynb by tools/nb_to_run.py
import os, matplotlib
matplotlib.use("Agg")



# ----- cell -----
import os
import math
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

import warnings
warnings.filterwarnings("ignore")

# ----- cell -----

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- cell -----
# Reproducibilidad
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ----- cell -----
#Ale



# ----- cell -----

GENERAL_PATH = r"C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV\preprocessing\nlp"
METADATA_PATH = r"C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV\preprocessing\nlp\final_filtered_by_age_metadata.csv"

df = pd.read_csv(METADATA_PATH)

# ----- cell -----
def load_sequence_dataset(metadata_path, sequences_root=""):
    """
    Loads the sequence dataset metadata and splits it by folds.

    Unlike the image pipeline, this function does NOT load the .npy
    sequences into memory because they have variable lengths.
    """

    metadata = pd.read_csv(metadata_path)

    required_columns = [
        "subject_id", "subject", "sequence_path", "age", "num_segments", "fold"
    ]
    missing = [c for c in required_columns if c not in metadata.columns]
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {missing}")

    sequence_paths = [
        str(Path(sequences_root) / p) for p in metadata["sequence_path"]
    ]

    ages = torch.tensor(metadata["age"].values, dtype=torch.float32)
    folds = torch.tensor(metadata["fold"].values, dtype=torch.long)

    dataset = {}
    unique_folds = torch.unique(folds)

    for fold in unique_folds:
        fold = int(fold)

        train_mask = folds != fold
        test_mask = folds == fold

        train_mask_np = train_mask.numpy()
        test_mask_np = test_mask.numpy()

        dataset[fold] = {
            "sequence_paths_train": [
                sequence_paths[i] for i in torch.where(train_mask)[0].tolist()
            ],
            "sequence_paths_test": [
                sequence_paths[i] for i in torch.where(test_mask)[0].tolist()
            ],
            "y_train": ages[train_mask],
            "y_test": ages[test_mask],
            "num_segments_train": metadata.loc[train_mask_np, "num_segments"].reset_index(drop=True),
            "num_segments_test": metadata.loc[test_mask_np, "num_segments"].reset_index(drop=True),
            "Patient_train": metadata.loc[train_mask_np, "subject_id"].reset_index(drop=True),
            "Patient_test": metadata.loc[test_mask_np, "subject_id"].reset_index(drop=True),
            "SubjectID_train": metadata.loc[train_mask_np, "subject"].reset_index(drop=True),
            "SubjectID_test": metadata.loc[test_mask_np, "subject"].reset_index(drop=True),
            "train_idx": torch.where(train_mask)[0],
            "test_idx": torch.where(test_mask)[0],
        }

    print("Sequence dataset loaded successfully.")
    print(f"Samples : {len(metadata)}")
    print(f"Folds   : {len(unique_folds)}")

    return dataset, metadata

# ----- cell -----
dataset, metadata = load_sequence_dataset(
    METADATA_PATH,
    GENERAL_PATH
)

# ----- cell -----


# ----- cell -----
def audit_sequences(metadata, sequences_root=""):
    """
    Scans every .npy file referenced by metadata["sequence_path"] and
    reports whether it exists, and how many NaN/Inf values it contains.
    """
    records = []

    for _, row in metadata.iterrows():
        path = str(Path(sequences_root) / row["sequence_path"])

        if not os.path.exists(path):
            records.append({
                "subject_id": row["subject_id"],
                "path": path,
                "exists": False,
                "n_nan": None,
                "n_inf": None,
                "pct_bad": None,
            })
            continue

        seq = np.load(path)
        n_nan = int(np.isnan(seq).sum())
        n_inf = int(np.isinf(seq).sum())
        total = seq.size

        records.append({
            "subject_id": row["subject_id"],
            "path": path,
            "exists": True,
            "n_nan": n_nan,
            "n_inf": n_inf,
            "pct_bad": 100.0 * (n_nan + n_inf) / total if total else 0.0,
        })

    return pd.DataFrame(records)


audit_df = audit_sequences(metadata, GENERAL_PATH)

n_missing = (~audit_df["exists"]).sum()
n_with_nan = (audit_df["n_nan"].fillna(0) > 0).sum()
n_with_inf = (audit_df["n_inf"].fillna(0) > 0).sum()

print(f"Missing files          : {n_missing}")
print(f"Files with NaN values  : {n_with_nan}")
print(f"Files with Inf values  : {n_with_inf}")

if n_with_nan or n_with_inf:
    print("\nWorst offenders (top 10 by % of corrupted values):")
    display(
        audit_df.sort_values("pct_bad", ascending=False).head(10)
        [["subject_id", "n_nan", "n_inf", "pct_bad"]]
    )

audit_df.to_csv("sequence_nan_audit.csv", index=False)

# ----- cell -----
def sanitize_sequence(seq, feature_mean=None):
    """
    Replaces NaN/Inf values inside a single (n_segments, n_features)
    sequence array.

    Strategy
    --------
    1. Linear interpolation along the segment axis (axis=0).
    2. Any value that still can't be interpolated (leading/trailing gaps,
       or a fully-NaN column) is filled with `feature_mean` if provided,
       otherwise 0.0.

    Returns
    -------
    cleaned : np.ndarray, same shape as `seq`
    n_bad   : int, number of values that were repaired
    """

    seq = np.asarray(seq, dtype=np.float32)
    bad = ~np.isfinite(seq)

    if not bad.any():
        return seq, 0

    n_bad = int(bad.sum())

    seq = seq.copy()
    seq[bad] = np.nan

    seq_df = pd.DataFrame(seq)
    seq_df = seq_df.interpolate(method="linear", axis=0, limit_direction="both")

    if feature_mean is not None:
        seq_df = seq_df.fillna(pd.Series(np.asarray(feature_mean)))

    seq_df = seq_df.fillna(0.0)

    return seq_df.to_numpy(dtype=np.float32), n_bad

# ----- cell -----
def compute_feature_stats(sequence_paths):
    """
    Computes per-feature mean/std across every segment in the given
    sequence files, ignoring NaN/Inf values so that the normalization
    statistics themselves are not corrupted by failed spectral fits.
    Must only ever be called on the TRAIN split of a fold to avoid
    leakage.
    """

    sums = None
    sums_sq = None
    counts = None

    for path in sequence_paths:
        seq = np.asarray(np.load(path), dtype=np.float64)
        seq[~np.isfinite(seq)] = np.nan

        if sums is None:
            n_features = seq.shape[1]
            sums = np.zeros(n_features)
            sums_sq = np.zeros(n_features)
            counts = np.zeros(n_features)

        valid = ~np.isnan(seq)
        seq_filled = np.where(valid, seq, 0.0)

        sums += seq_filled.sum(axis=0)
        sums_sq += (seq_filled ** 2).sum(axis=0)
        counts += valid.sum(axis=0)

    counts = np.maximum(counts, 1)
    mean = sums / counts
    var = np.maximum(sums_sq / counts - mean ** 2, 0.0)
    std = np.sqrt(var)

    # Guard against divide-by-zero for constant / degenerate features
    std[std < 1e-6] = 1.0

    return (
        torch.tensor(mean, dtype=torch.float32),
        torch.tensor(std, dtype=torch.float32),
    )

# ----- cell -----
print("Torch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ----- cell -----
class CNN1DRegressor(nn.Module):

    def __init__(
        self,
        input_dim=276,
        channels=(128, 256, 256),
        kernel_size=5,
        dropout=0.2
    ):
        super().__init__()

        conv_layers = []
        in_channels = input_dim

        for out_channels in channels:
            conv_layers += [
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2
                ),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_channels = out_channels

        self.conv = nn.Sequential(*conv_layers)

        self.regressor = nn.Sequential(
            nn.Linear(in_channels, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x, padding_mask=None):
        # x: (batch, seq_len, features)

        if padding_mask is not None:
            valid = (~padding_mask).unsqueeze(-1).float()
            x = x * valid

        x = x.transpose(1, 2)          # (batch, features, seq_len)
        x = self.conv(x)               # (batch, channels, seq_len)
        x = x.transpose(1, 2)          # (batch, seq_len, channels)

        if padding_mask is None:
            pooled = x.mean(dim=1)
        else:
            valid = (~padding_mask).unsqueeze(-1)
            pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)

        return self.regressor(pooled)


def create_baseline_cnn1d(input_dim=276):
    return CNN1DRegressor(
        input_dim=input_dim,
        channels=(128, 256, 256),
        kernel_size=5,
        dropout=0.2
    )

# ----- cell -----
class EEGSequenceDataset(Dataset):

    def __init__(self, sequence_paths, ages, feature_mean=None, feature_std=None):
        self.sequence_paths = list(sequence_paths)

        if isinstance(ages, torch.Tensor):
            self.ages = ages.float()
        else:
            self.ages = torch.tensor(ages, dtype=torch.float32)

        # Fold-level normalization statistics (fit on TRAIN split only).
        self.feature_mean = feature_mean
        self.feature_std = feature_std

        # Bookkeeping so we can report how much repair actually happened.
        self.n_files_sanitized = 0
        self.n_values_sanitized = 0

    def __len__(self):
        return len(self.sequence_paths)

    def __getitem__(self, idx):
        sequence = np.load(self.sequence_paths[idx])

        mean_np = (
            self.feature_mean.numpy() if self.feature_mean is not None else None
        )
        sequence, n_bad = sanitize_sequence(sequence, feature_mean=mean_np)

        if n_bad > 0:
            self.n_files_sanitized += 1
            self.n_values_sanitized += n_bad

        sequence = torch.tensor(sequence, dtype=torch.float32)

        if self.feature_mean is not None and self.feature_std is not None:
            sequence = (sequence - self.feature_mean) / self.feature_std

        age = self.ages[idx]

        return sequence, age

# ----- cell -----
def collate_sequences(batch):
    sequences = []
    ages = []

    for sequence, age in batch:
        sequences.append(sequence)
        ages.append(age)

    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)

    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0.0)

    max_length = padded_sequences.size(1)
    padding_mask = (
        torch.arange(max_length).expand(len(lengths), max_length) >= lengths.unsqueeze(1)
    )

    ages = torch.stack(ages)

    return padded_sequences, ages.unsqueeze(1), padding_mask

# ----- cell -----
def train_fold_cnn1d(fold_data, epochs=100, batch_size=16, verbose=True):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit normalization stats on the TRAIN split only (NaN-safe, see
    # compute_feature_stats). Re-used for both train and test datasets
    # of this fold to avoid train/test leakage across folds.
    feature_mean, feature_std = compute_feature_stats(fold_data["sequence_paths_train"])

    train_dataset = EEGSequenceDataset(
        fold_data["sequence_paths_train"],
        fold_data["y_train"],
        feature_mean=feature_mean,
        feature_std=feature_std
    )

    test_dataset = EEGSequenceDataset(
        fold_data["sequence_paths_test"],
        fold_data["y_test"],
        feature_mean=feature_mean,
        feature_std=feature_std
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_sequences
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_sequences
    )

    model = create_baseline_cnn1d().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    train_start = time.perf_counter()
    model.train()

    skipped_batches = 0

    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0

        for sequences, ages, padding_mask in train_loader:
            sequences = sequences.to(device)
            ages = ages.to(device)
            padding_mask = padding_mask.to(device)

            # Safety net: sanitize_sequence() + normalization should
            # already guarantee finite values here. If this still fires,
            # it means a whole feature column was NaN for every training
            # subject (so compute_feature_stats had nothing to fall back
            # on) -- skip the batch instead of poisoning the model with
            # a NaN loss / NaN gradients.
            if not torch.isfinite(sequences).all():
                skipped_batches += 1
                continue

            optimizer.zero_grad()
            predictions = model(sequences, padding_mask)
            loss = criterion(predictions, ages)

            if not torch.isfinite(loss):
                skipped_batches += 1
                optimizer.zero_grad()
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        if verbose and (epoch + 1) % 10 == 0:
            avg_loss = epoch_loss / n_batches if n_batches else float("nan")
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = time.perf_counter() - train_start

    if skipped_batches > 0:
        print(f"Warning: skipped {skipped_batches} non-finite batch(es) during training.")

    if train_dataset.n_files_sanitized > 0:
        print(
            f"Sanitized {train_dataset.n_values_sanitized} value(s) across "
            f"{train_dataset.n_files_sanitized} train file(s)."
        )
    if test_dataset.n_files_sanitized > 0:
        print(
            f"Sanitized {test_dataset.n_values_sanitized} value(s) across "
            f"{test_dataset.n_files_sanitized} test file(s)."
        )

    ###############################################

    model.eval()
    inference_start = time.perf_counter()

    predictions = []
    y_true = []

    with torch.no_grad():
        for sequences, ages, padding_mask in test_loader:
            sequences = sequences.to(device)
            padding_mask = padding_mask.to(device)

            pred = model(sequences, padding_mask)

            predictions.extend(pred.cpu().numpy().flatten())
            y_true.extend(ages.numpy().flatten())

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    inference_time = time.perf_counter() - inference_start

    predictions = np.asarray(predictions)
    y_true = np.asarray(y_true)

    # Final safety net on the metrics themselves: drop any residual
    # non-finite predictions rather than letting them poison MAE/RMSE/R2.
    finite_mask = np.isfinite(predictions) & np.isfinite(y_true)
    n_dropped = int((~finite_mask).sum())
    if n_dropped > 0:
        print(f"Warning: dropping {n_dropped} non-finite prediction(s) from fold metrics.")
        predictions = predictions[finite_mask]
        y_true = y_true[finite_mask]

    mae = mean_absolute_error(y_true, predictions)
    rmse = np.sqrt(mean_squared_error(y_true, predictions))
    r2 = r2_score(y_true, predictions)
    r, _ = pearsonr(y_true, predictions)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "PearsonR": r,
        "TrainingTime": training_time,
        "InferenceTime": inference_time,
        "InferenceTimePerSample": inference_time / len(y_true),
        "NumSamples": len(y_true),
        "y_true": y_true,
        "y_pred": predictions,
        "pred_min": predictions.min(),
        "pred_max": predictions.max(),
        "pred_mean": predictions.mean(),
        "age_min": y_true.min(),
        "age_max": y_true.max(),
        "age_mean": y_true.mean(),
        "Patient": fold_data["Patient_test"],
        "SubjectID": fold_data["SubjectID_test"],
    }

# ----- cell -----
def run_cross_validation_cnn1d(
    dataset,
    epochs=100,
    batch_size=32,
    output_dir=None,
    save_files=True
):

    results = []
    all_predictions = []

    folds = sorted(dataset.keys())

    print(f"Running {len(folds)} folds")

    for fold in folds:
        print("\n" + "=" * 50)
        print(f"Fold {fold}")
        print("=" * 50)

        metrics = train_fold_cnn1d(
            fold_data=dataset[fold],
            epochs=epochs,
            batch_size=batch_size
        )

        results.append({
            "Fold": fold,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
            "PearsonR": metrics["PearsonR"],
            "TrainingTime": metrics["TrainingTime"],
            "InferenceTime": metrics["InferenceTime"],
            "InferenceTimePerSample": metrics["InferenceTimePerSample"],
            "NumSamples": metrics["NumSamples"],
            "PredMin": metrics["pred_min"],
            "PredMax": metrics["pred_max"],
            "PredMean": metrics["pred_mean"],
            "BAG": np.mean(metrics["y_pred"] - metrics["y_true"]),
        })

        pred_df = pd.DataFrame({
            "Patient": metrics["Patient"],
            "SubjectID": metrics["SubjectID"],
            "Fold": fold,
            "TrueAge": metrics["y_true"],
            "PredictedAge": metrics["y_pred"],
            "BAG": metrics["y_pred"] - metrics["y_true"],
        })

        all_predictions.append(pred_df)

        mae_v, rmse_v, r2_v = metrics["MAE"], metrics["RMSE"], metrics["R2"]
        print(f"MAE={mae_v:.4f} | RMSE={rmse_v:.4f} | R2={r2_v:.4f}")

    results_df = pd.DataFrame(results)
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    if save_files:
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            results_path = os.path.join(output_dir, "cnn1d_results.csv")
            predictions_path = os.path.join(output_dir, "cnn1d_predictions.csv")
        else:
            results_path = "cnn1d_results.csv"
            predictions_path = "cnn1d_predictions.csv"

        results_df.to_csv(results_path, index=False)
        predictions_df.to_csv(predictions_path, index=False)

    print("\n")
    print("=" * 50)
    print("FINAL RESULTS")
    print("=" * 50)

    metric_cols = ["MAE", "RMSE", "R2", "PearsonR", "BAG", "TrainingTime", "InferenceTime", "InferenceTimePerSample"]

    for metric in metric_cols:
        mean = results_df[metric].mean()
        std = results_df[metric].std()
        print(f"{metric}: {mean:.4f} \u00b1 {std:.4f}")

    return results_df, predictions_df

# ----- cell -----
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ----- cell -----
def run_cnn1d_permutations(dataset, n_runs=20, epochs=100, batch_size=32):

    output_dir = "permutation_results"
    os.makedirs(output_dir, exist_ok=True)

    all_runs = []
    prediction_table = None

    for seed in range(n_runs):
        print("\n" + "=" * 60)
        print(f"RUN {seed + 1}/{n_runs}")
        print("=" * 60)

        set_seed(seed)

        results_df, predictions_df = run_cross_validation_cnn1d(
            dataset=dataset,
            epochs=epochs,
            batch_size=batch_size,
            save_files=False
        )

        if prediction_table is None:
            prediction_table = predictions_df[["Patient", "SubjectID", "TrueAge"]].copy()

        prediction_table[f"Trial{seed+1}"] = predictions_df["PredictedAge"].values

        run_metrics = {
            "Run": seed,
            "MAE": results_df["MAE"].mean(),
            "RMSE": results_df["RMSE"].mean(),
            "R2": results_df["R2"].mean(),
            "PearsonR": results_df["PearsonR"].mean(),
            "BAG": predictions_df["BAG"].mean(),
            "TrainingTime": results_df["TrainingTime"].sum(),
            "InferenceTime": results_df["InferenceTime"].sum(),
            "InferenceTimePerSample": (
                results_df["InferenceTime"].sum() / results_df["NumSamples"].sum()
            ),
        }

        all_runs.append(run_metrics)

    all_runs_df = pd.DataFrame(all_runs)
    all_runs_df.to_csv(os.path.join(output_dir, "cnn1d_10_runs.csv"), index=False)

    trial_cols = [c for c in prediction_table.columns if c.startswith("Trial")]

    prediction_table["PredictedAgeMean"] = prediction_table[trial_cols].mean(axis=1)
    prediction_table["PredictedAgeStd"] = prediction_table[trial_cols].std(axis=1)
    prediction_table["BAG"] = prediction_table["PredictedAgeMean"] - prediction_table["TrueAge"]

    prediction_table.to_csv(os.path.join(output_dir, "cnn1d_prediction_statistics.csv"), index=False)

    all_predictions_df = prediction_table.melt(
        id_vars=["Patient", "SubjectID", "TrueAge"],
        value_vars=trial_cols,
        var_name="Trial",
        value_name="PredictedAge",
    )

    all_predictions_df.to_csv(os.path.join(output_dir, "cnn1d_all_predictions.csv"), index=False)

    print("\n")
    print("=" * 60)
    print(f"{n_runs}-RUN SUMMARY")
    print("=" * 60)

    summary_metrics = ["MAE", "RMSE", "R2", "PearsonR", "BAG", "TrainingTime", "InferenceTime", "InferenceTimePerSample"]

    for metric in summary_metrics:
        mean = all_runs_df[metric].mean()
        std = all_runs_df[metric].std()
        print(f"{metric}: {mean:.4f} \u00b1 {std:.4f}")

    summary_df = pd.DataFrame({
        "Metric": summary_metrics,
        "Mean": [all_runs_df[m].mean() for m in summary_metrics],
        "Std": [all_runs_df[m].std() for m in summary_metrics],
    })

    summary_df.to_csv(os.path.join(output_dir, "cnn1d_summary.csv"), index=False)

    return all_runs_df, summary_df, prediction_table, all_predictions_df

# ----- cell -----
all_runs_df, summary_df, prediction_table, all_predictions_df = run_cnn1d_permutations(
    dataset=dataset,
    n_runs=int(os.environ.get("N_RUNS", 10)),
    epochs=int(os.environ.get("EPOCHS", 100)),
    batch_size=32
)

# ----- cell -----
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.__file__)
print(hasattr(torch, "_utils"))
print(dir(torch)[:20])

# ----- cell -----
def predictions_to_wide(df):
    """
    Converts predictions from long to wide format.

    Input
    -----
    Patient | SubjectID | TrueAge | Trial | PredictedAge

    Output
    ------
    Patient | SubjectID | TrueAge |
    Trial1 | Trial2 | ... |
    MeanPrediction |
    PredictionStd |
    BAG
    """

    wide = (
        df.pivot(index=["Patient", "SubjectID", "TrueAge"], columns="Trial", values="PredictedAge")
        .reset_index()
    )

    wide.columns.name = None

    trial_cols = sorted(
        [c for c in wide.columns if str(c).startswith("Trial")],
        key=lambda x: int(str(x).replace("Trial", ""))
    )

    wide["MeanPrediction"] = wide[trial_cols].mean(axis=1)
    wide["PredictionStd"] = wide[trial_cols].std(axis=1)
    wide["BAG"] = wide["MeanPrediction"] - wide["TrueAge"]

    return wide

# ----- cell -----
#df = pd.read_csv("permutation_results/cnn1d_all_predictions.csv")
#wide_df = predictions_to_wide(df)
#wide_df.to_csv("permutation_results/cnn1d_all_predictions_wide.csv", index=False)