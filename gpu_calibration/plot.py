"""Plot the empirical distributions of GPU training noise."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
PROFILE = OUT
records = pd.read_csv(PROFILE / "noise_library.csv")
assert len(records) == 600 and records.groupby(["action", "epoch"]).task.nunique().eq(30).all()
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 11, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.65), layout="constrained")
ink = "#263c44"
specs = [("T", 1, "(a) Epoch duration", "Noise in duration (s)"),
         ("dem", 1000, "(b) GPU energy demand", "Noise in energy demand (kJ)"),
         ("epsilon", 1, "(c) Time-weighted error", r"Noise in $T J(r+1)$ (s)")]
for ax, (metric, unit, title, xlabel) in zip(axes.flat, specs):
    err = (records[metric] - records["pred_" + metric]) / unit
    np.testing.assert_allclose(err, records["res_" + metric] / unit, atol=1e-10)
    # Equal-width bins cover every observation, including the largest residuals.
    bins = np.linspace(err.min(), err.max(), 43)
    ax.hist(err, bins=bins, density=True, color="#8fb1b6", edgecolor="white", linewidth=.3,
            label="Empirical noise (600 epochs)")
    mean, sd = err.mean(), err.std()
    x = np.linspace(bins[0], bins[-1], 500)
    gaussian = np.exp(-.5*((x-mean)/sd)**2)/(sd*np.sqrt(2*np.pi))
    ax.plot(x, gaussian, "--", color=ink, lw=1.3, label="Normal reference (same mean and standard deviation)")
    ax.set(xlabel=xlabel, ylabel="Density")
    ax.set_title(title, loc="left", fontsize=12)
    ax.yaxis.set_major_locator(MaxNLocator(4))

for ax in axes.flat:
    ax.tick_params(direction="out", labelsize=9)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=10)
dest = RESULTS / "build"
dest.mkdir(exist_ok=True)
fig.savefig(dest / "training_noise_distributions.pdf")
plt.close(fig)
