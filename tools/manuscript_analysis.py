"""All analyses reported in the BSPC manuscript, computed from saved out-of-fold predictions.

All 15 configurations are evaluated on the same subject-grouped five-fold partition
(the tabular GroupKFold assignment). Tabular predictions are those of the original
repository; image and sequence predictions are the grouped-CV reruns in runs_grouped/.
The original record-grouped image/sequence predictions (models/) are used only for the
leakage comparison.

Outputs (runs_grouped/analysis/):
  metrics_all.csv        seed-level metrics (mean, SD over seeds, SD over folds), slopes
  subject_tests.csv      subject-level dMAE vs training-fold mean, bootstrap CI, Wilcoxon, Holm, fold-level t
  leakage_effect.csv     record-grouped vs subject-grouped MAE for the 11 image/sequence configurations
  oof_predictions_long.csv  all predictions with fold labels (input for the figures)
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon, t as tdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs_grouped", "analysis")
os.makedirs(OUT, exist_ok=True)

folds = pd.read_csv(os.path.join(ROOT, "preprocessing/tabular/final_filtered_by_age_log_groupkfold.csv"),
                    usecols=["Patient", "Age", "fold"])
old_folds = pd.read_csv(os.path.join(ROOT, "preprocessing/nlp/final_filtered_by_age_metadata.csv"))
old_folds = old_folds.drop(columns="fold").rename(columns={"subject_id": "Patient", "age": "Age", "fold_recording_level_old": "fold"})[["Patient", "Age", "fold"]]

CONFIGS = [  # key, family, label, grouped path, original (record-grouped) path
    ("RF", "Tabular", "Random forest", "models/tabular/Random_Forest/permutation_results/all_predictions.csv", None),
    ("XGB", "Tabular", "XGBoost", "models/tabular/XGBoost/permutation_results/all_predictions.csv", None),
    ("TabMLP", "Tabular", "MLP", "models/tabular/MLP/permutation_results/all_predictions.csv", None),
    ("LR", "Tabular", "Linear regression", "models/tabular/Linear_Regression/permutation_results/all_predictions.csv", None),
    ("MelCNN", "Mel", "CNN", "runs_grouped/mel/manual_cnn/permutation_results/all_predictions.csv", "models/images/mel/manual_cnn/permutation_results/all_predictions.csv"),
    ("MelRNfr", "Mel", "ResNet18 frozen", "runs_grouped/mel/resnet18_frozen/permutation_results/all_predictions.csv", "models/images/mel/resnet18_frozen/permutation_results/all_predictions.csv"),
    ("MelRNft", "Mel", "ResNet18 fine-tuned", "runs_grouped/mel/resnet18_finetuned/permutation_results/all_predictions.csv", "models/images/mel/resnet18_finetuned/permutation_results/all_predictions.csv"),
    ("STFTCNN", "STFT", "CNN", "runs_grouped/stft/manual_cnn/permutation_results/all_predictions.csv", "models/images/stft/manual_cnn/permutation_results/all_predictions.csv"),
    ("STFTRNfr", "STFT", "ResNet18 frozen", "runs_grouped/stft/resnet18_frozen/permutation_results/all_predictions.csv", "models/images/stft/resnet18_frozen/permutation_results/all_predictions.csv"),
    ("STFTRNft", "STFT", "ResNet18 fine-tuned", "runs_grouped/stft/resnet18_finetuned/permutation_results/all_predictions.csv", "models/images/stft/resnet18_finetuned/permutation_results/all_predictions.csv"),
    ("LSTM", "Sequence", "LSTM", "runs_grouped/nlp/lstm/permutation_results/lstm_all_predictions.csv", "models/nlp/lstm/permutation_results/lstm_all_predictions.csv"),
    ("GRU", "Sequence", "GRU", "runs_grouped/nlp/gru/permutation_results/gru_all_predictions.csv", "models/nlp/gru/permutation_results/gru_all_predictions.csv"),
    ("SeqMLP", "Sequence", "Sequence MLP", "runs_grouped/nlp/mlp/permutation_results/mlp_all_predictions.csv", "models/nlp/mlp/permutation_results/mlp_all_predictions.csv"),
    ("CNN1D", "Sequence", "CNN1D", "runs_grouped/nlp/cnn1d/permutation_results/cnn1d_all_predictions.csv", "models/nlp/cnn1d/permutation_results/cnn1d_all_predictions.csv"),
    ("Transformer", "Sequence", "Transformer", "runs_grouped/nlp/transformer/permutation_results/all_predictions.csv", "models/nlp/transformer/permutation_results/all_predictions.csv"),
]


def load(path, fold_table):
    d = pd.read_csv(os.path.join(ROOT, path))
    d["run"] = d["Run"] if "Run" in d.columns else d["Trial"].str.replace("Trial", "").astype(int)
    d = d.drop(columns=[c for c in ("Fold",) if c in d.columns]).merge(fold_table, on="Patient", how="left")
    assert d["fold"].notna().all() and np.allclose(d["TrueAge"], d["Age"])
    d["subject"] = d["Patient"].str[:8]
    return d


def metrics(y, p):
    e = p - y
    return dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)),
                R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                r=pearsonr(y, p)[0] if np.std(p) > 0 else np.nan, MSE_signed=e.mean())


def baseline(fold_table):
    b = fold_table.copy()
    b["pb"] = np.nan
    for f in b["fold"].unique():
        b.loc[b["fold"] == f, "pb"] = b.loc[b["fold"] != f, "Age"].mean()
    b["ae_b"] = (b["pb"] - b["Age"]).abs()
    b["subject"] = b["Patient"].str[:8]
    return b


def seed_summary(d):
    runs, fsd = [], []
    for _, g in d.groupby("run"):
        fm = pd.DataFrame([metrics(h.TrueAge.values, h.PredictedAge.values) for _, h in g.groupby("fold")])
        runs.append(fm.mean()); fsd.append(fm.std(ddof=1))
    rm = pd.DataFrame(runs); fs = pd.DataFrame(fsd).mean()
    ens = d.groupby("Patient").agg(p=("PredictedAge", "mean"), y=("TrueAge", "first"))
    slope = np.polyfit(ens.y, ens.p - ens.y, 1)[0]
    out = {"runs": d["run"].nunique()}
    for k in ("MAE", "RMSE", "R2", "r", "MSE_signed"):
        out[k] = rm[k].mean(); out[k + "_seedSD"] = rm[k].std(ddof=1) if len(rm) > 1 else np.nan
    out["MAE_foldSD"] = fs["MAE"]; out["slope"] = slope
    return out


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, idx in enumerate(o):
        run = max(run, (m - i) * p[idx]); adj[idx] = min(1, run)
    return adj


base = baseline(folds)
base_old = baseline(old_folds)
rows, tests, leak, longs = [], [], [], []
for key, fam, label, gpath, opath in CONFIGS:
    d = load(gpath, folds)
    longs.append(d.assign(config=key, family=fam, model=label)[["config", "family", "model", "Patient", "subject", "fold", "run", "TrueAge", "PredictedAge"]])
    s = seed_summary(d); s.update(config=key, family=fam, model=label); rows.append(s)
    # subject-level comparison with the training-fold mean
    a = d.assign(ae=(d.PredictedAge - d.TrueAge).abs()).groupby("Patient").ae.mean().reset_index().merge(base, on="Patient")
    sub = a.groupby("subject")[["ae", "ae_b"]].mean(); diff = sub.ae - sub.ae_b
    rng = np.random.default_rng(0)
    bs = [diff.values[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
    fd = a.groupby("fold").apply(lambda h: h.ae.mean() - h.ae_b.mean())
    tstat = fd.mean() / np.sqrt((1 / len(fd) + 1 / 4) * fd.var(ddof=1))
    tests.append(dict(config=key, family=fam, model=label, n_subjects=len(sub), dMAE=diff.mean(),
                      ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                      wilcoxon_p=wilcoxon(sub.ae, sub.ae_b).pvalue, fold_p=2 * tdist.sf(abs(tstat), len(fd) - 1),
                      seeds_better=int(sum((g.assign(ae=(g.PredictedAge - g.TrueAge).abs()).groupby("fold").ae.mean().mean()
                                            < base.groupby("fold").ae_b.mean().mean()) for _, g in d.groupby("run")))))
    if opath:
        o = load(opath, old_folds)
        so = seed_summary(o)
        leak.append(dict(config=key, family=fam, model=label, runs_record=so["runs"], MAE_record=so["MAE"],
                         MAE_record_seedSD=so["MAE_seedSD"], MAE_subject=s["MAE"], MAE_subject_seedSD=s["MAE_seedSD"],
                         change=s["MAE"] - so["MAE"]))

T = pd.DataFrame(tests); T["holm_p"] = holm(T.wilcoxon_p)
M = pd.DataFrame(rows)
bm = pd.DataFrame([metrics(h.Age.values, h.pb.values) for _, h in base.groupby("fold")]).mean()
bmo = pd.DataFrame([metrics(h.Age.values, h.pb.values) for _, h in base_old.groupby("fold")]).mean()
M = pd.concat([M, pd.DataFrame([dict(config="Baseline", family="Reference", model="Training-fold mean", runs=1,
                                     MAE=bm.MAE, RMSE=bm.RMSE, R2=bm.R2, MSE_signed=bm.MSE_signed,
                                     MAE_foldSD=pd.DataFrame([metrics(h.Age.values, h.pb.values) for _, h in base.groupby("fold")]).MAE.std(ddof=1),
                                     slope=np.polyfit(base.Age, base.pb - base.Age, 1)[0])])])
M.to_csv(os.path.join(OUT, "metrics_all.csv"), index=False)
T.to_csv(os.path.join(OUT, "subject_tests.csv"), index=False)
L = pd.DataFrame(leak); L.to_csv(os.path.join(OUT, "leakage_effect.csv"), index=False)
pd.concat(longs).to_csv(os.path.join(OUT, "oof_predictions_long.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(M.round(3).to_string(index=False)); print(); print(T.round(4).to_string(index=False)); print(); print(L.round(3).to_string(index=False))
print("\nrecord-grouped baseline MAE", round(bmo.MAE, 3), "RMSE", round(bmo.RMSE, 3))
print("age mean/sd", folds.Age.mean().round(2), folds.Age.std().round(2))
