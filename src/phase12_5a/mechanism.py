"""Segment-level kinematics from recorded, uninterrupted goal programs."""
import numpy as np
import pandas as pd

from .common import DT, OUTPUT
from .control import FULL_KNOTS


def phases(trial, task, label):
    duration=len(trial)*DT
    if task=="D":
        for (a, initial),(b, goal) in zip(FULL_KNOTS,FULL_KNOTS[1:]):
            if a >= duration:
                break
            if initial == goal:
                key="hold_zero" if goal==0 else "hold_nonzero"
            elif initial*goal<0:
                key="reversal"
            else:
                key="acceleration" if abs(initial)<abs(goal) else "braking"
            yield a,b,key
        return
    target=trial.target.to_numpy()
    delta=np.r_[False, abs(np.diff(target))>1e-10]
    boundaries=np.flatnonzero(np.r_[True, delta[:-1]!=delta[1:],True])
    for l,r in zip(boundaries,boundaries[1:]):
        if delta[l]:
            before=target[max(0,l-1)]
            after=target[r-1]
            phase="reversal" if before*after<0 else "acceleration" if abs(after)>abs(before) else "braking"
        elif l>0 and r-l<4:
            phase="step"
        else:
            phase="hold_zero" if target[l]==0 else "hold_nonzero"
        if r>l:
            yield l*DT,r*DT,phase


def summarize():
    rows=[]
    for dataset in ("constant-velocity","reversal","full-task","robustness","spatial"):
        for path in sorted((OUTPUT/dataset/"runs").glob("*.npz")):
            trials=pd.read_csv(path.with_suffix(".csv"),dtype={"domain":str,"training_domain":str})
            with np.load(path) as source:
                columns=source["columns"]
                for row in trials.itertuples():
                    raw=source[f"case_{row.case}"]
                    if not len(raw):
                        continue
                    frame=pd.DataFrame(raw,columns=columns)
                    for start,stop,name in phases(frame,row.task,row.label):
                        segment=frame.iloc[round(start/DT):round(stop/DT)]
                        if segment.empty:
                            continue
                        e=(segment.v-segment.target).to_numpy()
                        signed=np.sign(segment.target.to_numpy())
                        over=np.where(signed==0,abs(segment.v),e*signed)
                        rows.append(dict(dataset=dataset,group=row.group,seed=row.seed,task=row.task,label=row.label,
                                         condition=row.condition,layout=row.layout,case=row.case,phase=name,
                                         start_s=start,planned_end_s=stop,measured_s=len(segment)*DT,
                                         full_segment=len(segment)==round((stop-start)/DT),
                                         rmse=float(np.sqrt(np.mean(e**2))),signed_bias=float(np.mean(e)),
                                         peak_error=float(max(abs(e))),overshoot=float(max(0,max(over))),
                                         wrong_direction_s=float(((segment.v*segment.target)<0).sum()*DT),
                                         strict_fraction=float(segment.strict.mean()),
                                         rear_contact_s=float((segment.rear_load>1.).sum()*DT),
                                         peak_pitch=float(abs(segment.pitch_error).max()),
                                         max_torque=float(segment.torque.max()),
                                         front_traction_N=float(segment.front_traction.mean()),
                                         end_minus_start_x=float(segment.x.iloc[-1]-segment.x.iloc[0]),
                                         energy_positive_J=float(segment.power.clip(lower=0).sum()*DT),
                                         energy_negative_J=float(segment.power.clip(upper=0).sum()*DT)))
    dest=OUTPUT/"mechanism"
    dest.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(dest/"segments.csv",index=False)
    if len(df):
        block=df[df.full_segment].groupby(["dataset","group","condition","phase"])
        block[["rmse","overshoot","wrong_direction_s","peak_pitch","energy_positive_J","energy_negative_J"]].median().to_csv(dest/"summary.csv")
    print(f"{len(df)} actual tracking segments",flush=True)


if __name__=="__main__":
    summarize()
