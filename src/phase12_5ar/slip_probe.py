"""Re-evaluate reported slip near 2.00 with a true contact point measurement."""
from dataclasses import fields
from unittest.mock import patch

import numpy as np
import pandas as pd

from ..phase12_5a_terrain import evaluation as original
from ..phase12_5a_terrain.geometry import Terrain
from .common import TERRAIN, atomic_csv
from .terrain import BASE, audit_row, scene


def run():
    old=pd.read_csv(TERRAIN/"feasibility/summary.csv")
    cases_from=old[(old.split=="development") & (old.scenario=="traverse") &
                   (old.layout=="planar") & (old.max_slip>=1.98)]
    root=BASE/"slip_probes"
    root.mkdir(parents=True,exist_ok=True)
    records=[]
    for kind,subset in cases_from.groupby("kind"):
        first=subset.sort_values("max_slip",ascending=False).iloc[0]
        attrs={field.name:first[field.name] for field in fields(Terrain)}
        attrs.update(seed=int(attrs["seed"]),direction=int(attrs["direction"]))
        case=Terrain(**attrs)
        for layout in ("planar","3d"):
            label=f"{kind}_{layout}"
            csv=root/(label+".csv.gz")
            if csv.is_file():
                trace=pd.read_csv(csv)
            else:
                with patch.object(original,"build",lambda c,l:scene(c,l,"original")),                      patch.object(original,"terrain_row",audit_row):
                    trace,_,_=original.simulate(case,layout,"traverse",speed=.20,duration=44.)
                trace.to_csv(csv,index=False,compression={"method":"gzip","mtime":0})
            i=trace.old_slip_peak.idxmax()
            row=trace.loc[i]
            ratio=[row[f"slip_ratio_{side}"] for side in ("fl","fr","rl","rr")]
            velocity=[row[f"slip_m_s_{side}"] for side in ("fl","fr","rl","rr")]
            opposed=any(row[f"rolling_opposed_{side}"] for side in ("fl","fr","rl","rr"))
            protected=any(row[f"floor_limited_{side}"] for side in ("fl","fr","rl","rr"))
            records.append(dict(kind=kind,layout=layout,init_depth_m=trace.contact_depth_m.iloc[0],time_s=row.time,
                           ratio_old=row.old_slip_peak,ratio_at_old_peak=float(np.nanmax(np.abs(ratio))),
                           slip_m_s_at_old_peak=float(np.nanmax(np.abs(velocity))),
                           opposite_centre_and_rolling=opposed,protected_denominator=protected,
                           pitch_deg=row.pitch_deg,normal_force_N=row.contact_force_peak_N,
                           largest_normal_N=trace.contact_force_peak_N.max(),failure=trace.failure_reason.iloc[-1],trace=str(csv)))
    dataset=pd.DataFrame(records)
    atomic_csv(dataset,BASE/"slip_peak_comparison.csv")
    print(f"Re-evaluated {len(dataset)} high historical slip cases",flush=True)


if __name__=="__main__":
    run()
