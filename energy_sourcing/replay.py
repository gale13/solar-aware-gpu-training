"""Replay the 1,024 paired noise seeds for the five electricity sourcing policies."""
import ctypes
from datetime import datetime
from pathlib import Path
import json
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"training_intensity"),str(HERE/"native"),str(HERE/"tariff")]
import runtime as rt
from calendar_pv import load_calendar
from energy_costs import EnergyCostLibrary, SHANGHAI

def replay():
    cfg=json.loads((HERE/"protocol.json").read_text())
    src=HERE/"native"
    dst=HERE.parent/"build"
    dst.mkdir(exist_ok=True)
    binary=dst/"march-replay.so"
    flags=["-dynamiclib"] if sys.platform=="darwin" else ["-shared","-fPIC"]
    subprocess.run([shutil.which("clang++") or "g++","-std=c++17","-O3",*flags,
                    str(src/"replay.cpp"),str(src/"controller.cpp"),"-o",str(binary)],check=True)
    lib=ctypes.CDLL(str(binary))
    d,i=ctypes.c_double,ctypes.c_int
    arr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    byte=np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")
    for name,args,result in [
        ("configure",[arr]*7+[i],None),("set_pv",[arr,arr,i],None),
        ("set_observations",[arr,arr,i],None),("set_contract_share",[d],None),
        ("set_ppa_price",[d],None),("set_hourly_prices",[arr,i,d,d],None),
        ("pv_invalid",[],i),("calendar_run",[i,i]+[d]*5+[byte,arr],i)]:
        fn=getattr(lib,name);fn.argtypes=args;fn.restype=result
    w,b,v,meta=np.zeros((3,9,16)),np.zeros((3,16)),np.zeros((3,16)),np.zeros((3,3))
    for index,key in enumerate(["T","dem","epsilon"]):
        model=rt.MODELS[key];width=model["width"]
        w[index,:,:width],b[index,:width],v[index,:width]=model["W"],model["b"],model["v"]
        meta[index]=[width,model["bias"],model["scale"]]
    l0=rt.CONFIG["initial_loss_mean_calibration"]
    spec=np.array([rt.CONFIG["j_mean"],rt.CONFIG["j_sd"],l0/(l0+1e-8),*rt.CONFIG["beta_internal"]])
    lib.configure(spec,w,b,v,meta,rt.BANK,np.zeros(1),1)
    lib.set_contract_share(cfg["share"]);lib.set_ppa_price(cfg["delivered_flat_CNY_per_kWh"])
    cal=load_calendar(cfg["week"][0],len(cfg["week"]))
    prices=EnergyCostLibrary()
    rates=np.array([prices.tariff(datetime.fromisoformat(day).replace(tzinfo=SHANGHAI,hour=h),
                                 critical_peak_day=False)["cny_per_kwh"] for day in cal["days"] for h in range(24)])
    lib.set_hourly_prices(rates,len(rates),cfg["green_premium"],prices.pv_allocated_cost(1))
    ref=cfg["reference_kWh"]["180"];budget=cfg["budget_cny"]["180"];scale=cfg["PV100_scale"]
    expected=pd.read_csv(HERE/"simulator_runs.csv.gz").set_index(["seed","policy"])
    policies=[("Grid",1),("Market",1),("Market+DR (PV)",2),("LYA",3),("Market+DR (firm)",2)]
    metrics=["cost_cny","carbon_kg","hours","demand_kWh","green_kWh","green_paid_cny","DWAE"]
    for label,policy in policies:
        if label.endswith("(firm)"):
            t=np.array([0.,168.*3600]);p=np.full(2,9297./scale)
            lib.set_pv(t,p,2);lib.set_observations(t,p,2)
        else:
            lib.set_pv(cal["knots"],cal["power"],len(cal["knots"]))
            lib.set_observations(cal["obs_t"],cal["obs_p"],len(cal["obs_t"]))
        results=[]
        for seed in range(340000,341024):
            noise=np.random.default_rng(seed).integers(0,30,720,dtype=np.uint8)
            rows=np.empty((180,7))
            count=lib.calendar_run(180,policy,8*3600.,168*3600.,scale,ref,budget,noise,rows)
            assert count==180 and not lib.pv_invalid()
            cost,demand,green,paid,seconds,eps,base=rows[-1]
            if label=="Grid":cost,green,paid=base,0.,0.
            results.append([cost,.6096*(demand-green),seconds/3600,demand,green,paid,eps/seconds])
        saved=expected.xs(label,level="policy").sort_index()[metrics]
        np.testing.assert_allclose(results,saved,rtol=2e-9,atol=1e-8)
        print(label, len(results), "paired runs verified")

if __name__=="__main__":
    replay()
