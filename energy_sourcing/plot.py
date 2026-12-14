"""Plot electricity cost and carbon emissions alongside the field setup and measured GPU demand."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, Circle, Ellipse, FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image

out = Path(__file__).resolve().parent
policies = ["Grid", "Market", "Market+DR (PV)", "Market+DR (firm)", "LYA"]
field = pd.read_csv(out/"totals.csv").set_index("policy").loc[policies]
sim = pd.read_csv(out/"simulator_runs.csv.gz").groupby("policy").mean(numeric_only=True).loc[policies]
assert len(field)==len(sim)==5 and field.tasks.eq(180).all() and field.epochs.eq(720).all()
power = pd.read_csv(out/"lya_task1_gpu_power.csv")
epochs = pd.read_csv(out/"lya_task1_epochs.csv")
end = epochs.seconds.cumsum().to_numpy()/60
assert power.elapsed_s.is_monotonic_increasing and abs(end[-1]*60-power.elapsed_s.iloc[-1])<1
assert epochs.epoch.tolist()==[1,2,3,4]
# Use the same scaled OpenCEM replay as the field ledger.
sys.path.insert(0, str(out.parent / "pv"))
from opencem_pv import PVDatabase

protocol = json.loads((out / "protocol.json").read_text())
origin = pd.Timestamp(protocol["start"])
scale = protocol["PV100_scale"]
start_s = (origin - origin.normalize()).total_seconds()
duration_s = epochs.seconds.sum()
with PVDatabase() as db:
    day = db.load_day(origin.date().isoformat(), scale=scale, max_gap_s=None)
    grid = day.sample(step_s=1)
    points = grid.loc[grid.second_of_day.between(start_s, start_s + duration_s)]
    pv_s = np.r_[points.second_of_day.to_numpy() - start_s, duration_s]
    pv_w = np.r_[points.pv_power_w, day.power_at(start_s + duration_s)]
    assert np.isfinite(pv_w).all() and (pv_w > 0).all()
    pv_energy_wh = day.energy(start_s, duration_s) / 3600
    assert np.isclose(np.trapz(pv_w, pv_s)/3600, pv_energy_wh, rtol=1e-4)
blue, ink = "#365c6a", "#273f49"
plt.rcParams.update({"font.family":"serif", "font.serif":["STIXGeneral"],"mathtext.fontset":"stix",
                     "font.size":10,"pdf.fonttype":42,"axes.linewidth":.65,"axes.spines.top":False,
                     "axes.spines.right":False,"hatch.linewidth":.65})
fig = plt.figure(figsize=(8.8, 4.1))
left, right = .016, .505
top_title, lower_title = .955, .483

def heading(x, y, text):
    fig.text(x, y, text, fontsize=11.6, va="baseline")

heading(left, top_title, "(a) Field system and GPU energy use")
lya = field.loc["LYA"]
demand = lya.gpu_demand_kWh
pv = lya.matched_green_kWh
assert 0 <= pv <= demand and demand > 0

# A single coordinate system keeps the equipment, wiring and dispatch diagram aligned.
site = fig.add_axes([left, .055, .473, .86])
site.set(xlim=(0, 300), ylim=(254, 0), aspect="equal")
site.set_axis_off()

def site_photo(filename, crop, x, y, width, layer):
    height = width * (crop[3] - crop[1]) / (crop[2] - crop[0])
    with Image.open(out / filename) as photo:
        scale_px = photo.width / 640
        clipped = photo.crop(tuple(round(v * scale_px) for v in crop))
        site.imshow(clipped, extent=(x, x+width, y+height, y), aspect="equal",
                    interpolation="lanczos", zorder=layer)

    def locate(px, py):
        return (x + width * (px-crop[0]) / (crop[2]-crop[0]),
                y + height * (py-crop[1]) / (crop[3]-crop[1]))
    return locate

def outline(points, closed=True, color=ink, layer=4):
    points = list(points)
    if closed:
        points.append(points[0])
    x, y = zip(*points)
    for lw, c in [(2.0, "white"), (.78, color)]:
        site.plot(x, y, color=c, linewidth=lw, zorder=layer,
                  solid_joinstyle="round", solid_capstyle="round")

roof = site_photo("opencem-campus.jpg", (0, 142, 640, 335), 0, 0, 300, 0)
solar = "#496542"
outline([roof(106,236),roof(142,223),roof(273,272),roof(238,292)], color=solar)
outline([roof(149,194),roof(195,194),roof(195,226),roof(149,226)])
outline([roof(195,201), (119,13), (195,13)], closed=False)
equipment = site_photo("field-inverter.jpg", (190,72,640,326), 195, 5, 98, 5)
outline([equipment(190,72),equipment(640,72),equipment(640,326),
         equipment(190,326)], layer=6)
outline([equipment(330,112),equipment(450,100),equipment(449,305),
         equipment(328,290)], layer=7)
outline([equipment(516,121),equipment(636,115),equipment(636,254),
         equipment(516,249)], layer=7)
site.text(*equipment(389,246), "Inverter", ha="center", va="center",
          fontsize=7.6, color=ink, zorder=8,
          bbox=dict(facecolor="white", edgecolor="none", pad=.65))

# Both source labels describe shares of the GPU ledger only.
outline([roof(179,268), (65,69), (65,75)], closed=False, color=solar, layer=8)
outline([equipment(582,252), (251,66), (251,75)], closed=False, layer=8)
for x, label, color in [
    (65, f"On-site PV   {pv:.2f} kWh ({pv/demand:.0%})", solar),
    (251, f"Grid   {demand-pv:.2f} kWh ({1-pv/demand:.0%})", ink),
]:
    site.text(x, 79, label, fontsize=8.2, ha="center", va="center",
              color=color, zorder=9, bbox=dict(facecolor="white", edgecolor=color,
                                               boxstyle="square,pad=.27", linewidth=.55))

# Compact line symbols identify equipment without repeating a box around each label.
def icon(kind, x, y, color=ink):
    def line(xs, ys, **kwargs):
        site.plot(np.asarray(xs)+x, np.asarray(ys)+y, color=color, lw=.95,
                  solid_capstyle="round", **kwargs)

    def frame(dx, dy, w, h):
        site.add_patch(Rectangle((x+dx,y+dy),w,h,fc="white",ec=color,lw=.9))

    if kind == "solar":
        line([-9, -6, 9, 6, -9], [4, -5, -5, 4, 4])
        for offset in (-4, 1):
            line([offset, offset + 3], [4, -5])
        line([-7.5, 7.5], [-.5, -.5])
        line([0, 0], [4, 7])
        line([-4, 4], [7, 7])
    elif kind == "inverter":
        frame(-7,-6,14,12)
        t = np.linspace(-1,1,36)
        line(5*t, 2.2*np.sin(np.pi*t))
    elif kind == "cooling":
        site.add_patch(Circle((x,y),6.8,fill=False,ec=color,lw=.85))
        for angle in (0, 120, 240):
            radians = np.deg2rad(angle)
            blade = Ellipse((x+2.7*np.cos(radians),y+2.7*np.sin(radians)),
                            5.6,2.5,angle=angle+24,fc=color,ec="none")
            site.add_patch(blade)
        site.add_patch(Circle((x,y),1.3,fc="white",ec=color,lw=.7))
    elif kind == "control":
        for dx, level in [(-4.8,-2.3),(0,2),(4.8,-.7)]:
            line([dx,dx],[-5.8,5.8])
            line([dx-1.6,dx+1.6],[level,level], marker=None)
    elif kind == "gpu":
        frame(-4.6,-4.6,9.2,9.2)
        for v in (-3,0,3):
            for side in (-1,1):
                line([v,v],[side*4.7,side*6.7])
                line([side*4.7,side*6.7],[v,v])

def wire(xs, ys, color=ink):
    site.plot(xs,ys,color=color,lw=.8,solid_capstyle="butt",zorder=3)

def arrow(start,end,style="-|>", control=False, color=ink):
    site.annotate("",xy=end,xytext=start,arrowprops=dict(
        arrowstyle=style, color=blue if control else color, lw=.85,
        linestyle=(0,(3,2)) if control else "-", mutation_scale=7,
        shrinkA=0,shrinkB=0))

# Power enters the inverter and branches to the two site loads.
wire([251,251,105],[87,99,99])
arrow((105,99),(105,111))
wire([65,65,18,18],[87,99,99,112],color=solar)
icon("solar",18,119,solar)
site.text(32,119,"Solar input",va="center",fontsize=9.4,color=solar)
arrow((78,119),(97,119),color=solar)
icon("inverter",105,119)
site.text(117,119,"Hybrid inverter",va="center",fontsize=9.6,color=ink)
wire([183,219,219],[119,119,132])
arrow((219,132),(219,142))
wire([136,136],[127,157])
arrow((136,157),(81,157))
icon("cooling",10,157)
site.text(23,157,"Site cooling",va="center",fontsize=9.4,color=ink)

# The small square is the control input to the GPU, alongside the power input.
site.add_patch(Rectangle((15,178),40,40,facecolor="white",edgecolor=blue,lw=.75))
icon("control",35,188,blue)
site.text(35,201,"LYA",ha="center",va="center",fontsize=8.5,color=blue)
site.text(35,211,"scheduler",ha="center",va="center",fontsize=7.9,color=blue)
arrow((55,198),(145,198),control=True)
site.text(100,194,"Batch size per epoch",ha="center",va="bottom",fontsize=7.9,color=blue)

# Lower-right GPU card in the original field-system layout.
site.add_patch(FancyBboxPatch((146,143),152,105,boxstyle="round,pad=0,rounding_size=3",
                              facecolor="#f2f6f6",edgecolor="#a1b2b6",lw=.7,zorder=0))
icon("gpu",159,157,blue)
site.text(172,154,"GPU training",va="center",fontsize=10.4,color=ink)
site.text(172,166,f"{demand:.2f} kWh across 180 tasks",va="center",fontsize=8.1,color=ink)
trace = site.inset_axes([174/300, (254-220)/254, 116/300, 37/254])
trace.set_facecolor("none")
trace.set_yscale("log")
floor = .14
trace.fill_between(pv_s/60, floor, pv_w/1000, color="#dfe8d8", linewidth=0)
trace.plot(pv_s/60, pv_w/1000, color="#6c835b", linewidth=.75)
trace.plot(power.elapsed_s/60, power.nvml_power_w/1000, color=blue, linewidth=.9)
trace.set(xlim=(0,end[-1]), ylim=(floor,7.6), xticks=[0,10,20])
trace.set_yticks([.2,1,5], ["0.2","1","5"])
trace.minorticks_off()
trace.set_ylabel("Power (kW)",fontsize=7.6,labelpad=1)
trace.set_xlabel("Time (min)",fontsize=7.8,labelpad=.2)
trace.annotate("Job 1", xy=(1, 0), xycoords="axes fraction",
               xytext=(0, -11), textcoords="offset points", ha="right", va="top",
               fontsize=7.5, fontstyle="italic", color=ink)
trace.tick_params(labelsize=7.2,length=2,pad=1.3)
for x, name, color in [(174,"On-site PV", "#648054"),(238,"GPU", blue)]:
    site.plot([x,x+7],[176,176],color=color,lw=1.3)
    site.text(x+9,176,name,va="center",fontsize=7.8,color=ink)
labels = ["Grid", "Market", "Market+DR\n(PV)", "Market+DR\n(firm)", "Co-location\n(LYA)"]
pos = np.arange(len(labels))
panels = [
    ("(b) Electricity cost", "CNY per 180 tasks", 18, [0, 4, 8, 12, 16],
     field.cost_CNY, sim.cost_cny, top_title, .572),
    ("(c) Carbon emissions", r"kg CO$_2$ per 180 tasks", 14, [0, 3, 6, 9, 12],
     field.market_based_kg_CO2, sim.carbon_kg, lower_title, .162),
]
for i, (title, unit, top, ticks, obs, mean, title_y, baseline) in enumerate(panels):
    heading(right, title_y, title)
    ax = fig.add_axes([.554, baseline, .431, title_y-.041-baseline])
    ax.set(xlim=(-.46, 4.52), ylim=(0, top), yticks=ticks)
    ax.grid(axis="y", color=".89", linewidth=.5)
    ax.set_axisbelow(True)
    ax.set_ylabel(unit, fontsize=9.2, labelpad=2)
    ax.set_xticks(pos, labels, fontsize=8.6, linespacing=.98)
    ax.tick_params(axis="x", labelbottom=(i == 1), length=0, pad=3)
    ax.tick_params(axis="y", length=2.5, pad=2, labelsize=8.2)
    if i == 1:
        ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.bar(pos-.148, obs, width=.25, color=blue, edgecolor=ink, linewidth=.55)
    ax.bar(pos+.148, mean, width=.25, color="white", edgecolor=ink, hatch="////", linewidth=.65)
    for dx, val, align in [(-.042, obs.iloc[-1], "right"), (.042, mean.iloc[-1], "left")]:
        ax.text(4+dx, val+.24, f"{val:.2f}", ha=align, fontsize=8.6, color=ink)

legend = [Patch(facecolor=blue, edgecolor=ink, label="GPU field experiment"),
          Patch(facecolor="white", edgecolor=ink, hatch="////", label="Simulator mean")]
fig.legend(handles=legend, loc="center", bbox_to_anchor=(.7695, .041), ncol=2,
           frameon=False, fontsize=9.1, handlelength=1.45, columnspacing=1.6)
target = out.parent / "build"
target.mkdir(exist_ok=True)
fig.savefig(target / "electricity_cost_and_carbon.pdf", dpi=320)
plt.close(fig)
