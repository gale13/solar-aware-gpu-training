"""Compute daily policy outcomes and paired weekly bootstrap intervals."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "protocol.json").read_text())
DATES = SPEC["dates"]
CONFIG = SPEC["unique_configurations"]
TABLES = HERE / "tables"


def weekly_bootstrap(daily, seed):
    weeks = pd.to_datetime(DATES).isocalendar()
    labels = weeks.year.astype(str) + "-" + weeks.week.astype(str)
    keys, index = np.unique(labels, return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(keys), np.full(len(keys), 1/len(keys)), size=2000)
    draws = counts[:, index]
    weights = draws / draws.sum(axis=1, keepdims=True)
    return (weights @ daily[:, :, :3].reshape(len(DATES), -1)).reshape(2000, len(CONFIG), 3)


def compare_and_save(name, rows, keys):
    output = HERE.parent / "build/tables"
    output.mkdir(parents=True, exist_ok=True)
    actual = pd.DataFrame(rows)
    actual["pv"] = 100
    archived = pd.read_csv(TABLES / (name + ".csv"), float_precision="round_trip")
    actual = actual[archived.columns]
    actual.to_csv(output / (name + ".csv"), index=False)
    def indexed(frame):
        frame = frame.copy()
        if "V" in keys:
            frame["V"] = frame.V.map(lambda v: f"{v:.10g}")
        return frame.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(indexed(actual), indexed(archived), check_dtype=False, atol=2e-8, rtol=1e-10)


def main():
    values, energy = [], []
    for date in DATES:
        with np.load(HERE / "days" / (date + ".npz")) as saved:
            values.append(saved["values"])
            energy.append(float(saved["raw_kWh"]) * SPEC["alpha"])
    values = np.stack(values)
    daily = values.mean(axis=2)
    means = daily.mean(axis=0)
    daily_max = values[:, :, :, 1].max(axis=2)
    max_dwae = daily_max.max(axis=0)
    violations = (values[:, :, :, 1] > np.array([c[3] for c in CONFIG])[None, :, None] + 1e-12).sum(axis=(0,2))
    max_hours = values[:, :, :, 3].max(axis=(0,2))
    def ci(x):
        return np.quantile(x,[.025,.975],axis=0)
    def gain(x,y):
        return 100*(1-x/y)
    boot = weekly_bootstrap(daily, 20261123)
    algorithms, points, tiles = [], [], []
    for i, (policy, *_) in enumerate(CONFIG[:7]):
        lo, hi = ci(boot[:, i, 0])
        algorithms.append(dict(policy=policy,mean_TARS_W=means[i,0],TARS_ci_low_W=lo,TARS_ci_high_W=hi,
            mean_DWAE=means[i,1],mean_Q_s=means[i,2],mean_hours=means[i,3],violations=violations[i],max_DWAE=max_dwae[i]))
        for j,date in enumerate(DATES):
            points.append(dict(policy=policy,date=date,TARS_W=daily[j,i,0],DWAE=daily[j,i,1],max_DWAE=daily_max[j,i]))
    for j,date in enumerate(DATES):
        best, policy = min((daily[j,i,0],CONFIG[i][0]) for i in range(1,7) if daily_max[j,i]<=.24)
        delta = best-daily[j,0,0]
        tiles.append(dict(date=date,grid_row=j//12+1,grid_column=j%12+1,PV_generation_kWh=energy[j],
            best_feasible_baseline=policy,LYA_advantage_W=delta,outcome="win" if delta>1e-10 else "loss" if delta< -1e-10 else "tie"))
    i = min((i for i in range(1,7) if violations[i]==0),key=lambda i: means[i,0])
    lo,hi = ci(gain(boot[:,0,0],boot[:,i,0]))
    overall = [dict(baseline=CONFIG[i][0],TARS_W=means[0,0],best_TARS_W=means[i,0],gain_percent=gain(means[0,0],means[i,0]),gain_ci_low=lo,gain_ci_high=hi)]
    compare_and_save("algorithms",algorithms,["policy"])
    compare_and_save("daily_scatter",points,["policy","date"])
    compare_and_save("daily_tiles",tiles,["date"])
    compare_and_save("shortfall_reduction",overall,["baseline"])
    boot = weekly_bootstrap(daily,2026112305)
    def idx(family,v,s):
        return next(i for i,(policy,f,x,sigma) in enumerate(CONFIG) if policy=="LYA" and f==family and np.isclose(x,v,rtol=1e-10,atol=0) and sigma==s)
    sensitivity, weights = [], []
    for s in [.23,.235,.24]:
        for v in [1e-6,1e-5,1e-4,3e-4,1e-3,3e-3,.01,.1,1,10,100]:
            i = idx("Exponential",v,s)
            tl,th=ci(boot[:,i,0]); ql,qh=ci(boot[:,i,2])
            sensitivity.append(dict(sigma_e=s,V=v,mean_TARS_W=means[i,0],TARS_ci_low=tl,TARS_ci_high=th,mean_Q_s=means[i,2],Q_ci_low=ql,Q_ci_high=qh,
                mean_DWAE=means[i,1],violations=violations[i],max_DWAE=max_dwae[i],max_hours=max_hours[i]))
    for family in ["Linear","Exponential","Inverse-power","Random-monotone"]:
        for v in sorted({v for _,f,v,s in CONFIG if f=="Fixed" and s==.235}):
            i = idx(family,v,.235)
            for comp in ["Fixed","Increasing"]:
                k = idx(comp,v,.235)
                lo,hi = ci(gain(boot[:,i,0],boot[:,k,0]))
                weights.append(dict(comparator=comp,decay_family=family,V=v,gain_percent=gain(means[i,0],means[k,0]),
                    gain_ci_low_percent=lo,gain_ci_high_percent=hi,decreasing_TARS_W=means[i,0],comparator_TARS_W=means[k,0],
                    decreasing_DWAE=means[i,1],comparator_DWAE=means[k,1],decreasing_violations=violations[i],comparator_violations=violations[k]))
    compare_and_save("lyapunov_parameter",sensitivity,["sigma_e","V"])
    compare_and_save("phase_weights",weights,["comparator","decay_family","V"])
    print("All six scheduling tables agree with the seed-level outcomes.")


if __name__=="__main__":
    main()
