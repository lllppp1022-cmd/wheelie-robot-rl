"""Equal-budget PPO using the frozen upstream continuation environment."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
from functools import lru_cache
from copy import deepcopy

from ..phase12_2.learning import Predictor, LearnedActuator
from ..phase12_3 import environment as env3
from ..phase12_4_2 import training as base
from .common import *


@lru_cache(maxsize=16)
def predictor(path):
    return Predictor(path)


class UncertainActuator(LearnedActuator):
    """External FIFO and output calibration; keep the predictor's own recursive history."""
    def __init__(self,net,delay,gain):
        self.delay,self.gain=delay,gain
        super().__init__(net)

    def reset(self,speed):
        super().reset(speed)
        self.external_fifo=np.zeros((self.delay+1,4))

    def step(self,command,speed,dt):
        self.external_fifo[1:]=self.external_fifo[:-1].copy()
        self.external_fifo[0]=command
        return np.clip(self.gain*super().step(self.external_fifo[-1],speed,dt),-24,24)

    def get_state(self):
        return {**super().get_state(),"external_fifo":self.external_fifo.copy(),"delay":self.delay,"gain":self.gain}


@contextmanager
def backend(path,randomized=False,draws=None):
    with ExitStack() as scope:
        if path:
            scope.enter_context(patch.object(env3,"frozen_network",lambda:predictor(path)))
        if randomized:
            original_geometry=env3.BalanceEnv._match_geometry
            def geometry(env):
                if not getattr(env,'random_training_plant',False):
                    return original_geometry(env)
                from ..phase12_2.dataset import altered_mechanics
                from ..phase12_2.simulation import nominal
                rng=env.np_random
                mech=altered_mechanics(nominal()[0],rng.uniform(.9,1.1),rng.uniform(-.005,.005),rng.uniform(.8,1.))
                mech["ballast"][2]+=rng.uniform(-.005,.005)
                env.mechanical=mech
                original_geometry(env)
                delay,gain=int(rng.integers(3)),rng.uniform(.9,1.1)
                env.robot.actuator=UncertainActuator(predictor(path),delay,gain)
                if draws is not None:
                    draws.append(dict(delay_ticks=delay,gain=gain,mass=mech["chassis_mass"]+mech["ballast_mass"]+4*mech["wheel_mass"],
                                      ballast_x=mech["ballast"][0],ballast_z=mech["ballast"][2],friction=mech["friction"][0]))
            scope.enter_context(patch.object(env3.BalanceEnv,"_match_geometry",geometry))
        yield


def _train_one(job):
    group,seed,budget,n_env=job
    dest=MODELS/group/str(seed)
    if (dest/"run.json").exists():
        if load_config(dest/"run.json")["steps"]!=budget:
            raise ValueError("Existing run differs in budget")
        return
    old_recipe=group in ("F0","F2")
    profile={"F0":"none","F2":"low"}.get(group)
    if not old_recipe:
        profile=load_config(OUT/"feedback_recipe.json")["profile"]
    mode="true" if group=="P3" else "learned_reference"
    path=V2 if group in ("P2","R11") else V1 if mode!="true" else None
    if group in ("P2","R11"):
        tag=load_config(V2.with_name("freeze_manifest.json"))
        if digest(V2)!=tag["sha256"] or not (OUT/"closed_loop/test.csv").exists():
            raise RuntimeError("V2 requires a matching freeze manifest and completed closed-loop validation")
    initial=Path(load_config(OLD/"initialization/learned_reference_selected.json")[str(seed)]["checkpoint"]) if old_recipe else ready(OLD,"learned_reference",seed)
    if os.environ.get("WHEELIE_1243_INITIAL"):
        initial=Path(os.environ["WHEELIE_1243_INITIAL"])
    profile=os.environ.get("WHEELIE_1243_FEEDBACK",profile)
    if dest.exists() and not (dest/"run.json").exists() and any(dest.iterdir()):
        recovered=folder(OUT/"interrupted_runs"/group)
        assert dest.resolve().is_relative_to(MODELS.resolve())
        dest.rename(recovered/f"{seed}_{time.time_ns()}")
    if group=="F0" and seed==42:
        return
    with ExitStack() as scope:
        draws=[]
        randomized=group in ("R01","R11")
        scope.enter_context(backend(path,randomized,draws))
        if randomized:
            class RandomizedContinuation(base.ContinuationEnv):
                def __init__(self,*args,**kwargs):
                    super().__init__(*args,**kwargs)
                    self.e.plant.random_training_plant=True
            scope.enter_context(patch.object(base,"ContinuationEnv",RandomizedContinuation))
        scope.enter_context(patch.object(base,"capture",lambda mode,seed:capture("learned_reference",seed)))
        if not old_recipe:
            # A ground-only course avoids injecting V1 actuator histories into another backend.
            spec={**base.cfg(),"development_seed":12439521}
            scope.enter_context(patch.object(base,"cfg",lambda:spec))
        base.train((dest,mode,group,seed,budget,initial,"inherit",n_env,None,dict(feedback_mode=profile,
                    curriculum="mixed" if old_recipe else "ground",capture_seed=seed)))
        if draws:
            pd.DataFrame(draws).to_csv(dest/"randomization_draws.csv",index=False)


def feedback(args,execute):
    execute(train_one,[(g,s,262144,8) for g in ("F0","F2") for s in SEEDS if not (g=="F0" and s==42) and
                       not (g=="F2" and s==42)])
    rows=[]
    for f,old in (("F0","L1"),("F1","L2"),("F2","L4")):
        for seed in SEEDS:
            path=ROOT/"models/phase12_4_2"/old/str(seed) if f=="F1" or seed==42 else MODELS/f/str(seed)
            run=load_config(path/"run.json")
            val=pd.read_csv(path/"validation.csv")
            rows.append(dict(group=f,seed=seed,initial=run["initial_sha256"],ticks=run["steps"],cap=run["natural_ground_capture_rollouts"]+run["curriculum_capture_rollouts"],
                extra=run["capture_extra_control_steps"],physics=(run["steps"]+run["capture_extra_control_steps"])*10,
                seconds=run["wall_s"],development=val[val.steps>0].success_10.max(),checkpoint=str(path/"best.zip")))
    df=pd.DataFrame(rows)
    df.to_csv(folder(OUT/"feedback_ablation")/"cost.csv",index=False)
    avg=df.groupby("group").development.mean()
    candidates=avg[avg>=avg.max()-.05].index
    choice=df[df.group.isin(candidates)].groupby("group").physics.mean().idxmin()
    write_json(OUT/"feedback_recipe.json",dict(group=choice,profile={"F0":"none","F1":"dense","F2":"low"}[choice],
        rule="least mean physical cost within 5 percentage points of best mean independent development 10-s score"))

def train_one(job):
    from filelock import FileLock
    group,seed,budget,n_env=job
    lock=folder(OUT/"jobs"/"locks")/f"{group}_{seed}.lock"
    with FileLock(lock):
        return _train_one(job)
