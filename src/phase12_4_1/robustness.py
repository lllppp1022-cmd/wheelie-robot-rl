"""Execute frozen-policy stress conditions after the nominal gate."""
from dataclasses import asdict, replace

import pandas as pd

from ..experiments import write_json
from ..phase12_4.study import variants
from ..phase12_4.training import ground_cases
from .capture_study import chosen_checkpoint
from .common import MODE, SEEDS, new_path, protocol
from .coordination import setup_job, summ
from .guards import get_guard


def spatial_variants():
    yield "3d_nominal","3d",{}, {},None
    yield "3d_split_friction","3d",{"split_friction":[.68,.99,.68,.99]}, {},None
    yield "3d_roll_yaw","3d",{},{"roll_deg":.10,"yaw_rate":.04},None
    yield "3d_lateral_force","3d",{},{"forces":((.62,.12,0.,3.),)},None


def study(root,out,execute,stage,conditions):
    folder=out/stage
    folder.mkdir(exist_ok=True)
    starts=ground_cases(protocol()["test_seed"]+2301,12,.07)
    write_json(folder/"paired_starts.json",{"seed":protocol()["test_seed"]+2301,"cases":[asdict(s) for s in starts]})
    rule=get_guard(out)
    jobs=[]
    for tag,layout,opts,overrides,force in conditions:
        cases=[replace(s,**overrides) for s in starts]
        for mode in MODE:
            for seed in SEEDS:
                swing=new_path(root,"swingup","U3",mode,seed)
                capture=chosen_checkpoint(root,out,mode,seed)
                jobs.append((folder,"D" if mode=="learned_reference" else "T-D",mode,"true",
                            seed,seed,swing,capture,rule,cases,layout,60.,tag,opts,force))
        jobs.append((folder,"B0","fixed","true",-1,-1,None,None,rule,cases,layout,60.,tag,opts,force))
    data=pd.DataFrame(row for result in execute(setup_job,jobs) for row in result)
    data.to_csv(folder/"episodes.csv",index=False)
    summ(data,["variant","combo","seed","layout"]).to_csv(folder/"summary.csv",index=False)


def run(root,out,execute):
    study(root,out,execute,"robustness",[v for v in variants() if v[1]=="planar"
          and v[0] not in ("delay_000ms","delay_140ms","delay_160ms","deadzone_0.00") and not v[0].startswith("joint")])


def spatial(root,out,execute):
    study(root,out,execute,"spatial",spatial_variants())
