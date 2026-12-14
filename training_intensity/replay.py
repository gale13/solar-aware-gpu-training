"""Re-evaluate every configuration and seed for one date or the entire panel."""
import argparse
import json
from pathlib import Path
import numpy as np
import runtime as rt

ROOT = Path(__file__).resolve().parent
spec = json.loads((ROOT / "protocol.json").read_text())

def replay(day):
    pv = rt.set_day(day, max_gap_s=None)
    donors = [np.random.default_rng(seed).integers(0,30,120,dtype=np.uint8) for seed in spec["seeds"]]
    with np.load(ROOT/"days"/f"{day}.npz") as obs:
        np.testing.assert_allclose(pv.energy(0,86400)/3.6e6, obs["raw_kWh"], rtol=1e-12)
        expected = obs["values"]
    values = np.empty_like(expected)
    z = np.zeros(24)
    for i,(policy,family,v,sigma) in enumerate(spec["unique_configurations"]):
        weights = np.array(spec["weights"][family],dtype=float)
        for j,noise in enumerate(donors):
            rt.LIB.run(30,rt.POLICIES.index(policy),v,weights,sigma,spec["alpha"],0.,noise,z,None)
            if rt.LIB.pv_invalid() or z[17]!=30 or not 0 < z[0] <= 86400:
                raise ValueError(f"Incomplete replay: {day}, configuration {i}, seed {j}")
            values[i,j] = [z[3]/z[0],z[4]/z[0],z[5]/120,z[0]/3600,z[6],z[1]/3.6e6,z[3]/3.6e6]
    np.testing.assert_allclose(values,expected,rtol=2e-9,atol=1e-8)
    return day

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--date", choices=spec["dates"])
    args.add_argument("--workers", type=int, default=4)
    cfg = args.parse_args()
    days = [cfg.date] if cfg.date else spec["dates"]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        for day in pool.map(replay,days):
            print(day,flush=True)
