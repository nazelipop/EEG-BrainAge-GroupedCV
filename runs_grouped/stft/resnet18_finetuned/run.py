# Auto-generated from models/images/stft/resnet18_finetuned/Baseline.ipynb by tools/nb_to_run.py
import os, matplotlib
matplotlib.use("Agg")



# ----- cell -----
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- cell -----
import sys
#!{sys.executable} -m pip uninstall -y numpy
#!{sys.executable} -m pip install numpy==1.23.5

# ----- cell -----
import sys
#!{sys.executable} -m pip install tensorflow==2.10.1

# ----- cell -----
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
import optuna
import warnings
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from scipy.stats import pearsonr
import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)
import time

# ----- cell -----
warnings.filterwarnings("ignore")

# Reproducibilidad
np.random.seed(42)
torch.manual_seed(42)

# ----- cell -----
GENERAL_PATH = r"C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV\preprocessing\images\stft\representation"
METADATA_PATH = r"C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV\preprocessing\images\stft\final_filtered_by_age_metadata.csv"

df = pd.read_csv(METADATA_PATH)

# ----- cell -----
from pathlib import Path

import pandas as pd

from PIL import Image

import torch

from torchvision import transforms


def load_image_dataset(
    metadata_path,
    images_root,
    image_size=(224, 224),
):
    """
    Loads the EEG image dataset and returns it split by folds.

    Grayscale EEG representations are converted to 3-channel tensors
    by replicating the single intensity channel across three channels.

    This preserves the original image information while ensuring
    compatibility with CNN and ImageNet-pretrained architectures.

    Parameters
    ----------
    metadata_path : str
        Path to metadata.csv.

    images_root : str
        Root directory containing the images.

    image_size : tuple
        Image size used during training.

    Returns
    -------
    dataset : dict

        dataset[fold]["X_train"]
        dataset[fold]["y_train"]
        dataset[fold]["X_test"]
        dataset[fold]["y_test"]

        dataset[fold]["Patient_train"]
        dataset[fold]["Patient_test"]

        dataset[fold]["SubjectID_train"]
        dataset[fold]["SubjectID_test"]

        dataset[fold]["train_idx"]
        dataset[fold]["test_idx"]

    metadata : pandas.DataFrame
    """

    metadata = pd.read_csv(metadata_path)

    required_columns = [
        "subject_id",     # Unique recording
        "subject",        # Patient ID
        "image_path",
        "age",
        "fold",
    ]

    missing = [
        c
        for c in required_columns
        if c not in metadata.columns
    ]

    if missing:
        raise ValueError(
            f"metadata.csv is missing columns: {missing}"
        )

    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
    ])

    images = []
    ages = []
    folds = []

    print(
        f"Loading {len(metadata)} images..."
    )

    for _, row in metadata.iterrows():

        img_path = (
            Path(images_root)
            / row["image_path"]
        )

        # ---------------------------------
        # Load as grayscale EEG image
        # ---------------------------------

        image = (
            Image.open(img_path)
            .convert("L")
        )

        image = transform(image)

        # image shape:
        # [1, H, W]

        # ---------------------------------
        # Convert 1 channel -> 3 channels
        # ---------------------------------

        image = image.repeat(3, 1, 1)

        # image shape:
        # [3, H, W]

        images.append(image)
        ages.append(row["age"])
        folds.append(row["fold"])

    X = torch.stack(images)

    y = torch.tensor(
        ages,
        dtype=torch.float32,
    )

    folds = torch.tensor(
        folds,
        dtype=torch.long,
    )

    dataset = {}

    unique_folds = torch.unique(
        folds
    )

    for fold in unique_folds:

        fold = int(fold)

        train_mask = folds != fold
        test_mask = folds == fold

        dataset[fold] = {

            "X_train":
                X[train_mask],

            "y_train":
                y[train_mask],

            "X_test":
                X[test_mask],

            "y_test":
                y[test_mask],

            # ------------------------
            # Metadata
            # ------------------------

            # Unique recording ID
            "Patient_train":
                metadata.loc[
                    train_mask.numpy(),
                    "subject_id"
                ].reset_index(drop=True),

            "Patient_test":
                metadata.loc[
                    test_mask.numpy(),
                    "subject_id"
                ].reset_index(drop=True),

            # Patient identifier
            "SubjectID_train":
                metadata.loc[
                    train_mask.numpy(),
                    "subject"
                ].reset_index(drop=True),

            "SubjectID_test":
                metadata.loc[
                    test_mask.numpy(),
                    "subject"
                ].reset_index(drop=True),

            # ------------------------

            "train_idx":
                torch.where(train_mask)[0],

            "test_idx":
                torch.where(test_mask)[0],
        }

    print("Dataset loaded successfully.")
    print(f"Samples: {len(X)}")
    print(f"Image tensor shape: {X.shape}")
    print(f"Channels: {X.shape[1]}")
    print(f"Folds: {len(unique_folds)}")

    return dataset, metadata

# ----- cell -----
dataset, metadata = load_image_dataset(
    METADATA_PATH,
    GENERAL_PATH
)

# ----- cell -----


# ----- cell -----
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from scipy.stats import pearsonr


# ----- cell -----
import torch

print("Torch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ----- cell -----
import torch.nn as nn
from torchvision.models import (
    resnet18,
    ResNet18_Weights
)


def create_resnet18():

    # Load pretrained model
    model = resnet18(
        weights=ResNet18_Weights.DEFAULT
    )

    # ======================================
    # Freeze entire backbone
    # ======================================

    for param in model.parameters():
        param.requires_grad = False

    # ======================================
    # Unfreeze only the last residual block
    # ======================================

    for param in model.layer4.parameters():
        param.requires_grad = True

    # ======================================
    # Replace classifier with regression head
    # ======================================

    model.fc = nn.Sequential(

        nn.Linear(model.fc.in_features, 128),

        nn.ReLU(),

        nn.Dropout(0.3),

        nn.Linear(128, 64),

        nn.ReLU(),

        nn.Dropout(0.2),

        nn.Linear(64, 1)

    )

    # Make sure regression head is trainable
    for param in model.fc.parameters():
        param.requires_grad = True

    return model

# ----- cell -----
import time
import numpy as np

import torch
import torch.nn as nn

from scipy.stats import pearsonr

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from torch.utils.data import (
    TensorDataset,
    DataLoader
)


def train_fold(
    fold_data,
    epochs=100,
    batch_size=32
):

    # =====================================
    # Device
    # =====================================

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    # =====================================
    # Data
    # =====================================

    X_train = fold_data["X_train"]
    y_train = fold_data["y_train"]

    X_test = fold_data["X_test"].to(device)
    y_test = fold_data["y_test"].numpy()

    # =====================================
    # DataLoader
    # =====================================

    train_dataset = TensorDataset(
        X_train,
        y_train.unsqueeze(1)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # =====================================
    # Model
    # =====================================

    model = create_resnet18().to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    # =====================================
    # Training
    # =====================================

    train_start = time.perf_counter()

    model.train()

    for epoch in range(epochs):

        epoch_loss = 0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            predictions = model(X_batch)

            loss = criterion(
                predictions,
                y_batch
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Loss: {epoch_loss/len(train_loader):.4f}"
            )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = (
        time.perf_counter()
        - train_start
    )

    # =====================================
    # Evaluation
    # =====================================

    model.eval()

    inference_start = time.perf_counter()

    with torch.no_grad():

        predictions = model(X_test)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    inference_time = (
        time.perf_counter()
        - inference_start
    )

    predictions = (
        predictions
        .cpu()
        .numpy()
        .flatten()
    )

    # =====================================
    # Metrics
    # =====================================

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    r, _ = pearsonr(
        y_test,
        predictions
    )


    # Return
    return {

        "MAE": mae,

        "RMSE": rmse,

        "R2": r2,

        "PearsonR": r,

        "TrainingTime": training_time,

        "InferenceTime": inference_time,

        "InferenceTimePerSample":
            inference_time / len(y_test),

        "NumSamples": len(y_test),

        "y_true": y_test,

        "y_pred": predictions,

        "pred_min": predictions.min(),

        "pred_max": predictions.max(),

        "pred_mean": predictions.mean(),

        "age_min": y_test.min(),

        "age_max": y_test.max(),

        "age_mean": y_test.mean(),

        # -----------------------------
        # Metadata
        # -----------------------------

        "Patient":
            fold_data["Patient_test"],

        "SubjectID":
            fold_data["SubjectID_test"]

    }

# ----- cell -----
import os
import numpy as np
import pandas as pd


def run_cross_validation(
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

        metrics = train_fold(
            fold_data=dataset[fold],
            epochs=epochs,
            batch_size=batch_size
        )

        # =====================
        # Metrics Table
        # =====================

        results.append({

            "Fold": fold,

            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
            "PearsonR": metrics["PearsonR"],

            "TrainingTime": metrics["TrainingTime"],
            "InferenceTime": metrics["InferenceTime"],
            "InferenceTimePerSample":
                metrics["InferenceTimePerSample"],

            "NumSamples": metrics["NumSamples"],

            "PredMin": metrics["pred_min"],
            "PredMax": metrics["pred_max"],
            "PredMean": metrics["pred_mean"],

            "BAG":
                np.mean(
                    metrics["y_pred"]
                    -
                    metrics["y_true"]
                )

        })

        # =====================
        # Prediction Table
        # =====================

        pred_df = pd.DataFrame({

            "Patient":
                metrics["Patient"],

            "SubjectID":
                metrics["SubjectID"],

            "Fold":
                fold,

            "TrueAge":
                metrics["y_true"],

            "PredictedAge":
                metrics["y_pred"],

            "BAG":
                metrics["y_pred"]
                -
                metrics["y_true"]

        })

        all_predictions.append(
            pred_df
        )

        print(
            f"MAE={metrics['MAE']:.4f} | "
            f"RMSE={metrics['RMSE']:.4f} | "
            f"R2={metrics['R2']:.4f}"
        )

    # =====================
    # Create DataFrames
    # =====================

    results_df = pd.DataFrame(
        results
    )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    # =====================
    # Save Results
    # =====================

    if save_files:

        if output_dir is not None:

            os.makedirs(
                output_dir,
                exist_ok=True
            )

            results_path = os.path.join(
                output_dir,
                "baseline_resnet_results.csv"
            )

            predictions_path = os.path.join(
                output_dir,
                "baseline_resnet_predictions.csv"
            )

        else:

            results_path = "baseline_resnet_results.csv"
            predictions_path = "baseline_resnet_predictions.csv"

        results_df.to_csv(
            results_path,
            index=False
        )

        predictions_df.to_csv(
            predictions_path,
            index=False
        )

    # =====================
    # Summary
    # =====================

    print("\n")
    print("=" * 50)
    print("FINAL RESULTS")
    print("=" * 50)

    metric_cols = [

        "MAE",
        "RMSE",
        "R2",
        "PearsonR",
        "BAG",

        "TrainingTime",
        "InferenceTime",
        "InferenceTimePerSample"

    ]

    for metric in metric_cols:

        mean = results_df[
            metric
        ].mean()

        std = results_df[
            metric
        ].std()

        print(
            f"{metric}: "
            f"{mean:.4f} ± {std:.4f}"
        )

    return (
        results_df,
        predictions_df
    )

# ----- cell -----
import random
import numpy as np
import torch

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
import os
import numpy as np
import pandas as pd


def run_baseline_permutations(
    dataset,
    n_runs=20,
    epochs=100,
    batch_size=32
):

    output_dir = "permutation_results"
    os.makedirs(output_dir, exist_ok=True)

    all_runs = []
    prediction_table = None

    for seed in range(n_runs):

        print("\n" + "=" * 60)
        print(f"RUN {seed + 1}/{n_runs}")
        print("=" * 60)

        set_seed(seed)

        results_df, predictions_df = run_cross_validation(
            dataset=dataset,
            epochs=epochs,
            batch_size=batch_size,
            save_files=False
        )

        # Build prediction table
        if prediction_table is None:

            prediction_table = predictions_df[
                [
                    "Patient",
                    "SubjectID",
                    "TrueAge"
                ]
            ].copy()

        prediction_table[f"Trial{seed+1}"] = (
            predictions_df["PredictedAge"].values
        )

        # Metrics for this run
        run_metrics = {

            "Run": seed,

            "MAE":
                results_df["MAE"].mean(),

            "RMSE":
                results_df["RMSE"].mean(),

            "R2":
                results_df["R2"].mean(),

            "PearsonR":
                results_df["PearsonR"].mean(),

            "BAG":
                predictions_df["BAG"].mean(),

            "TrainingTime":
                results_df["TrainingTime"].sum(),

            "InferenceTime":
                results_df["InferenceTime"].sum(),

            "InferenceTimePerSample":
                (
                    results_df["InferenceTime"].sum()
                    /
                    results_df["NumSamples"].sum()
                )

        }

        all_runs.append(run_metrics)

    # Metrics across runs
    all_runs_df = pd.DataFrame(all_runs)

    all_runs_df.to_csv(
        os.path.join(
            output_dir,
            "baseline_resnet_10_runs.csv"
        ),
        index=False
    )

    # Prediction statistics
    trial_cols = [

        c for c in prediction_table.columns
        if c.startswith("Trial")

    ]

    prediction_table["PredictedAgeMean"] = (
        prediction_table[trial_cols]
        .mean(axis=1)
    )

    prediction_table["PredictedAgeStd"] = (
        prediction_table[trial_cols]
        .std(axis=1)
    )

    prediction_table["BAG"] = (
        prediction_table["PredictedAgeMean"]
        -
        prediction_table["TrueAge"]
    )

    prediction_table.to_csv(
        os.path.join(
            output_dir,
            "prediction_statistics.csv"
        ),
        index=False
    )

    # =====================================
    # Long-format predictions
    # =====================================

    all_predictions_df = prediction_table.melt(

        id_vars=[

            "Patient",
            "SubjectID",
            "TrueAge"

        ],

        value_vars=trial_cols,

        var_name="Trial",

        value_name="PredictedAge"

    )

    all_predictions_df.to_csv(

        os.path.join(
            output_dir,
            "all_predictions.csv"
        ),

        index=False

    )

    # =====================================
    # Summary
    # =====================================

    print("\n")
    print("=" * 60)
    print(f"{n_runs}-RUN SUMMARY")
    print("=" * 60)

    summary_metrics = [

        "MAE",
        "RMSE",
        "R2",
        "PearsonR",
        "BAG",

        "TrainingTime",
        "InferenceTime",
        "InferenceTimePerSample"

    ]

    for metric in summary_metrics:

        mean = all_runs_df[metric].mean()
        std = all_runs_df[metric].std()

        print(
            f"{metric}: "
            f"{mean:.4f} ± {std:.4f}"
        )

    summary_df = pd.DataFrame({

        "Metric": summary_metrics,

        "Mean": [

            all_runs_df["MAE"].mean(),
            all_runs_df["RMSE"].mean(),
            all_runs_df["R2"].mean(),
            all_runs_df["PearsonR"].mean(),
            all_runs_df["BAG"].mean(),

            all_runs_df["TrainingTime"].mean(),
            all_runs_df["InferenceTime"].mean(),
            all_runs_df["InferenceTimePerSample"].mean()

        ],

        "Std": [

            all_runs_df["MAE"].std(),
            all_runs_df["RMSE"].std(),
            all_runs_df["R2"].std(),
            all_runs_df["PearsonR"].std(),
            all_runs_df["BAG"].std(),

            all_runs_df["TrainingTime"].std(),
            all_runs_df["InferenceTime"].std(),
            all_runs_df["InferenceTimePerSample"].std()

        ]

    })

    summary_df.to_csv(

        os.path.join(
            output_dir,
            "baseline_cnn_summary.csv"
        ),

        index=False

    )

    return (

        all_runs_df,
        summary_df,
        prediction_table,
        all_predictions_df

    )

# ----- cell -----
all_runs_df, summary_df, prediction_table, all_predictions_df = run_baseline_permutations(
    dataset=dataset,
    n_runs=int(os.environ.get("N_RUNS", 10)),
    epochs=int(os.environ.get("EPOCHS", 100)),
    batch_size=32
)

# ----- cell -----
import pandas as pd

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

    # Convert from long to wide format
    wide = (
        df.pivot(
            index=["Patient", "SubjectID", "TrueAge"],
            columns="Trial",
            values="PredictedAge"
        )
        .reset_index()
    )

    # Remove pivot column name
    wide.columns.name = None

    # Sort trial columns numerically
    trial_cols = sorted(
        [c for c in wide.columns if str(c).startswith("Trial")],
        key=lambda x: int(str(x).replace("Trial", ""))
    )

    # Mean prediction
    wide["MeanPrediction"] = (
        wide[trial_cols]
        .mean(axis=1)
    )

    # Standard deviation across trials
    wide["PredictionStd"] = (
        wide[trial_cols]
        .std(axis=1)
    )

    # Brain Age Gap
    wide["BAG"] = (
        wide["MeanPrediction"]
        - wide["TrueAge"]
    )

    return wide

# ----- cell -----
#df = pd.read_csv("permutation_results\\all_predictions.csv")

#wide_df = predictions_to_wide(df)

#wide_df.to_csv(
#    "permutation_results\\all_predictions_wide.csv",
#    index=False
#)