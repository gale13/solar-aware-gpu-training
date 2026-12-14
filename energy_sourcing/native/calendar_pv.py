"""Join consecutive calendar days via PVDatabase's public interface only."""
from datetime import date,timedelta
from functools import lru_cache
import numpy as np
import runtime as rt
from pv_observations import observation_stream


def dates_after(first,n):
    return [(date.fromisoformat(first)+timedelta(days=k)).isoformat() for k in range(n)]


@lru_cache(maxsize=8)
def day_data(day):
    with rt.PVDatabase() as db:pv=db.load_day(day,max_gap_s=None)
    report=pv.energy_report(0,86400)
    if not report.complete:raise rt.DataGapError(f'{day}: incomplete full calendar day')
    raw=pv.observations().dropna(subset=['pv_power_w'])
    times=raw.read_ts.to_numpy(float)-pv.start_timestamp
    power=raw.pv_power_w.to_numpy(float)
    inside=(times>0)&(times<86400)
    knots=np.r_[0,times[inside],86400.]
    values=np.r_[pv.power_at(0),power[inside],pv.power_at(86400)]
    return pv,knots,values,times,power


def load_calendar(first,n):
    days=dates_after(first,n);pvs=[];xs=[];ys=[];ots=[];ops=[]
    for i,day in enumerate(days):
        pv,k,p,t,op=day_data(day);pvs.append(pv)
        if i:
            assert abs(ys[-1][-1]-p[0])<1e-9,'Adjacent official interpolants disagree at midnight'
            xs.append(k[1:]+i*86400);ys.append(p[1:])
        else:
            xs.append(k);ys.append(p)
            t,op=observation_stream(pv)
        ots.append(t+i*86400);ops.append(op)
    knots=np.ascontiguousarray(np.concatenate(xs));power=np.ascontiguousarray(np.concatenate(ys))
    obs_t=np.ascontiguousarray(np.concatenate(ots));obs_p=np.ascontiguousarray(np.concatenate(ops))
    assert np.all(np.diff(knots)>0) and np.all(np.diff(obs_t)>0) and obs_t[0]<=0
    rt.LIB.set_pv(knots,power,len(knots));rt.LIB.set_observations(obs_t,obs_p,len(obs_t))
    expected=sum(pv.energy(0,86400) for pv in pvs)
    assert abs(rt.LIB.pv_energy(0,n*86400,1)-expected)<1e-4
    return dict(days=days,pvs=pvs,knots=knots,power=power,obs_t=obs_t,obs_p=obs_p)


def energy(calendar,start,duration):
    """Independent reference: explicitly split an epoch at each real midnight."""
    end=start+duration;total=0.
    if start<0 or end>len(calendar['pvs'])*86400:raise ValueError('Outside supplied real calendar')
    while start<end:
        i=int(start//86400);stop=min(end,(i+1)*86400.)
        total+=calendar['pvs'][i].energy(start-i*86400,stop-start)
        start=stop
    return total


def power_at(calendar,times):
    x=np.asarray(times,float);out=np.empty_like(x)
    for i,pv in enumerate(calendar['pvs']):
        mask=(x>=i*86400)&(x<(i+1)*86400)
        out[mask]=pv.power_at(x[mask]-i*86400)
    end=len(calendar['pvs'])*86400
    out[x==end]=calendar['pvs'][-1].power_at(86400)
    assert ((x>=0)&(x<=end)).all()
    return out
