from pathlib import Path
import hashlib
import json
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tars-figure-mpl-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "tars-figure-font-cache"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source_data"
OUTPUT = ROOT / "figures"
POLICIES = ["LYA", "B32", "B128", "B512", "STA", "INC", "DEC"]
LABELS = {p: p for p in POLICIES}
MARKERS = dict(zip(POLICIES, ["o", "s", "^", "D", "v", "P", "X"]))
FIGSIZE = (6.5, 5.8)
FONT_NAME = "Times New Roman"
if FONT_NAME not in {font.name for font in matplotlib.font_manager.fontManager.ttflist}:
    FONT_NAME = "STIXGeneral"
plt.rcParams.update({
    "font.family": "serif", "font.serif": [FONT_NAME],
    "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300,
    "hatch.linewidth": .5,
})


def bar_panel(fig, summary):
    ax=fig.add_axes([.700,.640,.280,.262])
    y=np.arange(7)
    bars=ax.barh(y,summary.mean_TARS_W,height=.60,
                 color=["#333333"]+["#c8c8c8"]*6,edgecolor="#444444",linewidth=.5,zorder=3)
    ax.errorbar(summary.mean_TARS_W,y,
                xerr=np.array([summary.mean_TARS_W-summary.TARS_ci_low_W,summary.TARS_ci_high_W-summary.mean_TARS_W]),
                fmt="none",ecolor="black",elinewidth=.7,capsize=2,zorder=4)
    for b,r in zip(bars,summary.itertuples()):
        if r.violations:
            b.set_hatch("///")
    ax.set(xlim=(0,620),ylim=(6.65,-.65),yticks=y,yticklabels=[LABELS[p] for p in POLICIES],xticks=[0,200,400,600])
    ax.tick_params(axis="y",length=0,pad=5)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean time-averaged renewable\nshortfall, TARS (W)",labelpad=4)
    fig.text(.645,.963,"(b) Mean renewable shortfall",fontsize=10)
    fig.legend(handles=[Patch(facecolor="#c8c8c8",edgecolor="#444444",hatch="///",label="DWAE > 0.24")],
               loc="lower left",bbox_to_anchor=(.665,.505),frameon=False,borderaxespad=0,
               handlelength=1.4,handletextpad=.5)


def scatter_panel(fig,daily,summary):
    ax=fig.add_axes([.700,.160,.280,.285])
    for policy in POLICIES:
        d=daily.loc[daily.policy.eq(policy)]
        # Plot one point per day.
        ax.scatter(d.DWAE,d.TARS_W,marker=MARKERS[policy],s=7,
                   color="#777777" if policy=="LYA" else "#b0b0b0",alpha=.30,linewidths=0,zorder=2)
    offsets={"LYA":(-13,-15),"B32":(-17,9),"B128":(-37,-1),"B512":(-28,11),
             "STA":(7,-3),"INC":(-35,1),"DEC":(-16,-15)}
    for policy,r in summary.iterrows():
        ax.scatter(r.mean_DWAE,r.mean_TARS_W,marker=MARKERS[policy],s=32,
                   facecolor="#222222" if policy=="LYA" else "white",edgecolor="#222222",linewidth=.8,zorder=4)
        ax.annotate(LABELS[policy],(r.mean_DWAE,r.mean_TARS_W),xytext=offsets[policy],textcoords="offset points",fontsize=9,zorder=5,
                    bbox={"facecolor":"white","edgecolor":"none","pad":.35} if policy=="STA" else None)
    ax.axvline(.24,color="#666666",ls="--",lw=.7,zorder=1)
    xlow=min(.224,float(daily.DWAE.min())-.001)
    xhigh=max(.25,float(daily.DWAE.max())+.001)
    ax.set(xlim=(xlow,xhigh),ylim=(-15,max(650,float(daily.TARS_W.max())+15)),xticks=[.225,.235,.245],yticks=[0,200,400,600])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xlabel("Duration-weighted average\nerror, DWAE",labelpad=4)
    ax.set_ylabel("Time-averaged renewable\nshortfall, TARS (W)",labelpad=5)
    fig.text(.645,.482,"(c) DWAE–TARS comparison",fontsize=10)


