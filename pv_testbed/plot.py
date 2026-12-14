"""Plot paired PV and grid power readings from OpenCEM inverter 2 in local time."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

os.environ.setdefault("MPLCONFIGDIR", "/tmp/opencem-pv-grid-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    out = Path(__file__).resolve().parents[1] / "build"
    out.mkdir(exist_ok=True)
    data = pd.read_csv(Path(__file__).with_name("inverter2_2025-09-05.csv"), parse_dates=["time_local"])
    start = pd.Timestamp("2025-09-05", tz="Asia/Shanghai")
    end = start + pd.Timedelta(days=1)
    power = data[["pv_output_w", "grid_input_w"]].to_numpy(dtype=float)
    gap_indices = np.flatnonzero(np.diff(data.read_ts) > 15*60) + 1
    segments = np.split(np.arange(len(data)), gap_indices)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10, "axes.labelsize": 12, "axes.titlesize": 15,
        "axes.labelweight": "bold", "axes.titleweight": "bold",
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.linewidth": 0.8, "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    fig.subplots_adjust(left=0.105, right=0.975, top=0.855, bottom=0.22)
    for field, label, color, width in [
        ("pv_output_w", "PV output", "#E69F00", 1.15),
        ("grid_input_w", "Grid input", "#0072B2", 1.10),
    ]:
        for n, ids in enumerate(segments):
            # Missing readings break the corresponding line.
            ax.plot(data.iloc[ids].time_local, data.iloc[ids][field], color=color,
                    linewidth=width, label=label if n == 0 else "_nolegend_", zorder=3)
    ax.set_title("PV Output and Grid Power Input", pad=10)
    ax.set_ylabel("Power (W)")
    ax.set_xlabel("Time (UTC+8)", labelpad=8)
    ax.set_xlim(start, end)
    hours = list(range(0, 25, 3))
    ax.set_xticks([start + pd.Timedelta(hours=h) for h in hours])
    ax.set_xticklabels([f"{h:02d}:00" for h in hours])
    top = max(3500, float(np.ceil(np.nanmax(power)/500)*500))
    ax.set_ylim(-60, top+80)
    ax.set_yticks(np.arange(0, top+1, 500))
    ax.grid(True, color="#D6D6D6", linewidth=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#666666")
    ax.legend(loc="upper left", bbox_to_anchor=(0.015, 0.99),
              fontsize=10, handlelength=2.6, labelspacing=0.5)
    fig.savefig(out / "pv_and_grid_power.pdf", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    main()
