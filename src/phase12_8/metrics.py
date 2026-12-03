"""Compare causal contact predictions and summarize actual evaluation exposure."""
import numpy as np
import pandas as pd
from ..phase12_5ar.common import atomic_csv
from .core import OUT

def ttc_metrics():
    rows=[]
    for p in sorted((OUT/"contact").glob("step_*.csv.gz")):
        data=pd.read_csv(p)
        for side in ("left","right"):
            event=data.loc[data[side]>=2.,"t"]
            if len(event):
                t=float(event.iloc[0])
                q=data[(data.t<t)&(data.t>=t-.30)&data["valid_"+side]]
                delta=q["ttc_"+side]-(t-q.t)
            else:
                t=np.nan
                delta=pd.Series(dtype=float)
            rows.append(dict(replay=p.name,side=side,first_contact_s=t,paired_samples=len(delta),
                             mae_s=abs(delta).mean(),bias_s=delta.mean()))
    if rows:atomic_csv(pd.DataFrame(rows),OUT/"landing"/"ttc_calibration.csv")
