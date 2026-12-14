"""Check source records, the five field ledgers, held-out scores and daily figure tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from training_intensity.summarize import main as summarize

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--by-batch", action="store_true", help="Print held-out R² and RMSE for each batch size.")
args = parser.parse_args()
field = ROOT / "energy_sourcing"
pairs = None
intervals = 0
for row in pd.read_csv(field/"totals.csv").itertuples():
    folder = field/"raw"/f"gpu{row.gpu}"
    epochs = pd.read_json(folder/"epochs.jsonl", lines=True, precise_float=True)
    assert list(zip(epochs.task, epochs.epoch)) == [(t,e) for t in range(1,181) for e in range(1,5)]
    hashes = epochs[["seed","initial_weights_sha256","order_sha256"]]
    if pairs is None:
        pairs = hashes
    else:
        pd.testing.assert_frame_equal(pairs,hashes)
    columns = ["seconds","demand_j","green_kwh","cost_cny","carbon_kg"]
    meter = pd.read_csv(folder/"power.csv.gz", usecols=["calendar_s",*columns], float_precision="round_trip")
    end = epochs.epoch_end_s.iloc[-1]
    ends = np.flatnonzero(np.isclose(meter.calendar_s,end,rtol=0,atol=1e-7))
    assert len(ends) and np.all(np.diff(meter.calendar_s)>=0)
    cutoff = ends[0]+1
    intervals += cutoff-1
    totals = np.array([row.hours*3600,row.gpu_demand_kWh*3.6e6,row.matched_green_kWh,row.cost_CNY,row.market_based_kg_CO2])
    for recorded in [epochs[columns],meter.iloc[:cutoff][columns]]:
        np.testing.assert_allclose(recorded.sum(axis=0),totals,rtol=3e-9,atol=1e-8)
    print(row.policy, "720 epochs verified")
print(f"{intervals:,} physical metering intervals verified.")
test = pd.read_csv(ROOT/"gpu_calibration/heldout/predictions.csv")
scores = pd.read_csv(ROOT/"gpu_calibration/heldout/metrics.csv").query("split=='test'").set_index("metric")
assert test.seed.nunique() == 6
expected_keys = pd.MultiIndex.from_product(
    [sorted(test.seed.unique()), [32, 64, 128, 256, 512], range(1, 5)],
    names=["seed", "action", "epoch"],
)
assert test.set_index(expected_keys.names).sort_index().index.equals(expected_keys)

def heldout_scores(group, metric):
    error = group[metric] - group["pred_" + metric]
    ss = ((group[metric] - group[metric].mean()) ** 2).sum()
    return 1 - (error ** 2).sum() / ss, np.sqrt((error ** 2).mean())

for metric, unit in [("T","s"),("dem","J"),("epsilon","s")]:
    expected = scores.loc[metric, ["r2", "rmse"]].to_numpy(dtype=float)
    np.testing.assert_allclose(heldout_scores(test, metric), expected, atol=1e-9)
    if args.by_batch:
        for action, group in test.groupby("action"):
            r2, rmse = heldout_scores(group, metric)
            print(f"{metric}  batch={action:3d}  R²={r2:.6f}  RMSE={rmse:.6f} {unit}")
print("Held-out records and pooled scores verified.")
summarize()
