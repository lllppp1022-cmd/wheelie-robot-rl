"""Measure the registered step contact at solver resolution and on a finer grid."""
from dataclasses import fields
from unittest.mock import patch

import mujoco as mj
import numpy as np
import pandas as pd

from ..phase12_5a_terrain import evaluation as historical
from ..phase12_5a_terrain.geometry import Terrain
from .common import TERRAIN, atomic_csv
from .terrain import BASE, audit_row, scene


def integrate(case,layout,factor):
    native_step=mj.mj_step
    force=np.zeros(6)
    measurements=[]
    floor=set()

    def recorded_step(model,data,nstep=1):
        if not floor:
            floor.update(i for i in range(model.ngeom) if model.geom(i).name.startswith("ground"))
        nominal=model.opt.timestep
        try:
            model.opt.timestep=nominal/factor
            for _ in range(nstep*factor):
                native_step(model,data)
                normal,tangent,depth,net=0.,0.,0.,0.
                for contact_id in range(data.ncon):
                    entry=data.contact[contact_id]
                    if entry.efc_address<0 or not any(index in floor for index in entry.geom):
                        continue
                    mj.mj_contactForce(model,data,contact_id,force)
                    normal=max(normal,float(force[0]))
                    net+=max(0.,float(force[0]))
                    tangent=max(tangent,float(np.linalg.norm(force[1:3])))
                    depth=min(depth,float(entry.dist))
                measurements.append((data.time,normal,tangent,depth,net,int(np.max(data.solver_niter))))
        finally:
            model.opt.timestep=nominal

    with patch.object(historical,"build",lambda c,l:scene(c,l,"original")), \
         patch.object(historical,"terrain_row",audit_row), patch.object(mj,"mj_step",recorded_step):
        trace,_,_=historical.simulate(case,layout,"zero_local",duration=20.)
    data=pd.DataFrame(measurements,columns=["time","normal_peak_N","tangent_peak_N","penetration_m","normal_total_N","solver_iterations"])
    step=float(np.median(np.diff(data.time)))
    peak=data.loc[data.normal_peak_N.idxmax()]
    peak_ts=float(peak.time)
    shock=data[data.time.between(peak_ts-.02,peak_ts+.02)]
    key=f"T4_{layout}_{step*1000:.0f}ms"
    data.to_csv(BASE/(key+".csv.gz"),index=False,compression={"method":"gzip","mtime":0})
    return dict(layout=layout,step_s=step,stop=str(trace.failure_reason.iloc[-1]),simulated_s=float(data.time.iloc[-1]),
        peak_t=peak_ts,peak_N=float(peak.normal_peak_N),peak_tangent_N=float(data.tangent_peak_N.max()),
        init_depth_m=float(data.penetration_m.iloc[0]),peak_depth_m=float(data.penetration_m.min()),
        impulse_40ms_Ns=float(step*shock.normal_total_N.sum()),
        impulse_all_Ns=float(step*data.normal_total_N.sum()),solver_iteration_max=int(data.solver_iterations.max()))


def run(skip=True):
    summary=BASE/"contact_impulse_summary.csv"
    if skip and summary.is_file():
        return pd.read_csv(summary)
    old=pd.read_csv(TERRAIN/"frozen_rollout/summary.csv")
    row=old[(old.kind=="T4")&(old.layout=="planar")&(old.split=="development")].iloc[0]
    args={key.name:row[key.name] for key in fields(Terrain)}
    args.update(seed=int(row.seed),direction=int(row.direction))
    case=Terrain(**args)
    records=[]
    for layout in ("planar","3d"):
        for factor in (1,2):
            item=integrate(case,layout,factor)
            records.append(item)
            print(item,flush=True)
    result=pd.DataFrame(records)
    atomic_csv(result,summary)
    return result


if __name__=="__main__":
    run()
