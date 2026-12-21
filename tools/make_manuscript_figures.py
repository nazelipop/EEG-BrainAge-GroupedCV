"""Figures 2 and 3 of the manuscript from runs_grouped/analysis/oof_predictions_long.csv."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, "runs_grouped", "analysis", "oof_predictions_long.csv"), dtype={"subject": str})
out = sys.argv[1]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
BLUE, GREY, INK = "#257de0", "#8c8c8c", "#191919"
rec = d[d.config == "RF"].groupby("Patient").agg(age=("TrueAge", "first"), fold=("fold", "first")).reset_index()
assert len(rec) == 625
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.hist(rec.age, bins=np.arange(19.5, 51.5, 1), color=BLUE, edgecolor="white", linewidth=0.5)
ax.set_xlabel("Chronological age (years)"); ax.set_ylabel("Number of recordings"); ax.set_xlim(19, 51)
ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True); fig.tight_layout()
for e in ("pdf", "png"): fig.savefig(f"{out}/fig2_age_distribution.{e}", dpi=600)
panels = [("RF", "Random forest"), ("XGB", "XGBoost"), ("MelRNft", "Mel ResNet18 fine-tuned"),
          ("MelCNN", "Mel CNN"), ("LSTM", "LSTM"), ("BASE", "Training-fold mean")]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True, sharey=True)
for ax, (key, title) in zip(axes.ravel(), panels):
    if key == "BASE":
        a = rec.assign(pred=rec.fold.map({f: rec.loc[rec.fold != f, "age"].mean() for f in rec.fold.unique()}).values); col = GREY
    else:
        a = d[d.config == key].groupby("Patient").PredictedAge.mean().rename("pred").reset_index().merge(rec, on="Patient"); col = BLUE
    err = a.pred - a.age; slope, icpt = np.polyfit(a.age, err, 1)
    ax.axhline(0, color="#bfbfbf", linewidth=0.6, zorder=0)
    ax.scatter(a.age, err, s=6, color=col, alpha=0.45, linewidths=0)
    xs = np.array([20, 50]); ax.plot(xs, icpt + slope * xs, color=INK, linewidth=1.2)
    ax.set_title(title, fontsize=8, color=INK); ax.set_xticks([20, 30, 40, 50])
    ax.text(0.97, 0.95, "slope %s%.2f" % ("−" if slope < 0 else "", abs(slope)), transform=ax.transAxes, ha="right", va="top", fontsize=7)
    print(f"{title}: slope={slope:.3f} meanerr={err.mean():.3f}")
for ax in axes[:, 0]: ax.set_ylabel("Signed error (years)")
fig.supxlabel("Chronological age (years)", fontsize=8); fig.tight_layout(w_pad=0.6)
for e in ("pdf", "png"): fig.savefig(f"{out}/fig3_signed_error_vs_age.{e}", dpi=600)
