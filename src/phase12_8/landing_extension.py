"""Evaluate the independent landing extension on the frozen paired conditions."""
from itertools import product
import pandas as pd
from .core import OUT,selected
from .evaluate import trajectory,save_csv

def evaluate():
    p=selected("SL-P5")
    rows=[]
    for v,i in product((-.6,-.2,0.,.2,.6),range(8)):
        rows.append(trajectory("SL-P5",p,128360+i,speed=v,goal=0.,ticks=360,
                   save=f"land_SL-P5_{v}" if i==0 else None)|dict(label="SL-P5"))
    for v,dt in product((-.2,0.,.2),(.002,.001,.0005)):
        rows.append(trajectory("SL-P5",p,128370,speed=v,goal=0.,ticks=360,dt=dt,
                   save=f"step_SL-P5_{v}_{dt}")|dict(label="SL-P5"))
    save_csv("landing_extension",rows)
    asym=[]
    for name,force,i in product(("SL-P3","SL-P4","SL-P5"),(-8.,-4.,4.,8.),range(5)):
        asym.append(trajectory(name,selected(name),128551+i,speed=0.,goal=0.,lateral_force=force,ticks=360,
             save=f"landing_push_{name}_{force}" if i==0 and abs(force)==8 else None))
    save_csv("landing_asymmetric",asym)
