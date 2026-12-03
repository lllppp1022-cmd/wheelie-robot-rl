"""Apply contact scoring to the original terrain logs without changing trajectories."""
from dataclasses import fields

import pandas as pd

from .evaluation import score
from .geometry import OUT, Terrain


def update():
    for category in ("feasibility","frozen_rollout"):
        path=OUT/category/"summary.csv"
        previous=pd.read_csv(path,dtype={"domain":str,"training_domain":str})
        output=[]
        for _,row in previous.iterrows():
            attrs={field.name:row[field.name] for field in fields(Terrain)}
            attrs.update(seed=int(attrs["seed"]),direction=int(attrs["direction"]))
            terrain=Terrain(**attrs)
            trace=pd.read_csv(row.log,dtype={"skill":str,"failure_reason":str})
            actual_domain="true" if str(row.domain).lower()=="true" else row.domain
            result=score(terrain,row.layout,row.scenario,trace,actual_domain)
            entry=row.to_dict()|result
            output.append(entry)
            file=str(row.log).removesuffix(".csv.gz")+".summary.csv"
            pd.DataFrame([entry]).to_csv(file,index=False)
        pd.DataFrame(output).to_csv(path,index=False)
        print(category,len(output),flush=True)


if __name__=="__main__":
    update()
