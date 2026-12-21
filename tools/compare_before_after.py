"""Before/after table: original recording-level folds (models/) vs subject-grouped folds (runs_grouped/)."""
import glob, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = [("Mel", "images/mel", m) for m in ("manual_cnn", "resnet18_finetuned", "resnet18_frozen")] + \
          [("STFT", "images/stft", m) for m in ("manual_cnn", "resnet18_finetuned", "resnet18_frozen")] + \
          [("Sequence", "nlp", m) for m in ("lstm", "gru", "mlp", "cnn1d", "transformer")]

def runs(d):
    f = glob.glob(os.path.join(d, "permutation_results", "*10_runs.csv"))
    return pd.read_csv(f[0]) if f else None

def trivial(meta):
    m = pd.read_csv(meta); y = m["age"].values; e = []
    for f in sorted(m["fold"].unique()):
        tr, te = m["fold"] != f, m["fold"] == f
        e.append(np.abs(y[te] - y[tr].mean()).mean())
    return np.mean(e)

rows = []
for fam, sub, model in CONFIGS:
    base = "nlp" if sub == "nlp" else sub
    for label, d in (("original (recording folds)", os.path.join(ROOT, "models", sub, model)),
                     ("grouped (subject folds)", os.path.join(ROOT, "runs_grouped", sub.split("/")[-1], model))):
        r = runs(d)
        row = {"family": fam, "model": model, "folds": label, "n_runs": 0 if r is None else len(r)}
        if r is not None:
            for k in ("MAE", "RMSE", "R2", "PearsonR"):
                row[k] = f"{r[k].mean():.3f} ± {r[k].std():.3f}"
        rows.append(row)
out = pd.DataFrame(rows)
meta = os.path.join(ROOT, "preprocessing", "nlp", "final_filtered_by_age_metadata.csv")
out.attrs["trivial"] = trivial(meta)
p = os.path.join(ROOT, "runs_grouped", "before_after_grouped_cv.csv")
out.to_csv(p, index=False)
with open(p, "a", encoding="utf-8") as fh:
    fh.write(f"# Trivial predictor (training-fold mean age, subject-grouped folds): MAE = {trivial(meta):.3f}\n")
pd.set_option("display.width", 200)
print(out.to_string(index=False)); print("trivial MAE", round(trivial(meta), 3))
