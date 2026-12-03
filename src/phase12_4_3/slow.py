"""Separate zero-speed PPO branch and causal encoder/gyro observation audit."""
from collections import deque
from contextlib import ExitStack
from functools import lru_cache
from unittest.mock import patch

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from ..phase12_3.environment import EQ
from ..phase12_4.environment import SwingEnv
from ..phase12_4.plant import Start, g2_observation, snapshot
from ..phase12_4_1 import capture as cp, coordination as co
from ..phase12_4_1.common import predict
from ..phase12_4_1.guards import Latch
from .common import *
from .data import COLUMNS
from .ppo import backend


def feature(front,pitch,rate):
    return np.stack([front,rate,rate*np.sin(pitch),rate*np.cos(pitch)],axis=-1)


def audit_velocity():
    ix=pd.read_csv(DATA/"trajectory_index.csv")
    sets={}
    for split in ("train","validation","test"):
        rows=[]
        for r in ix[ix.split.eq(split)].itertuples():
            with np.load(DATA/"raw"/(r.trajectory_id+".npz")) as z:
                t=pd.DataFrame(z["rows"],columns=COLUMNS)
            t=t[(t.front>0)&(t.rear==0)&(t.gap>.002)]
            if t.empty:continue
            f=feature((t.wheel_0+t.wheel_1)/2,np.radians(t.pitch),t.rate)
            rows.append((f,t.speed.to_numpy(),t[[f"wheel_{i}" for i in range(4)]].mean(axis=1).values*.1))
        sets[split]=[np.concatenate(parts) for parts in zip(*rows)]
    x,y,_=sets["train"]
    beta=np.linalg.lstsq(x,y,rcond=None)[0]
    dest=folder(OUT/"low_speed")
    write_json(dest/"estimator.json",dict(coefficients=beta.tolist(),features=["front axle mean rad/s","gyro","gyro sin(pitch)","gyro cos(pitch)"],
        fit_split="train; front supported, rear airborne",target="base world longitudinal m/s"))
    stats=[]
    for split,(x,y,all_wheels) in sets.items():
        for name,p in (("front_geometry",x@beta),("all_wheels",all_wheels),("front_only",.1*x[:,0])):
            e=p-y
            stats.append(dict(split=split,model=name,rows=len(y),rmse=np.sqrt(np.mean(e**2)),mae=np.mean(abs(e)),bias=e.mean(),p95=np.quantile(abs(e),.95)))
            if split=="test" and name=="front_geometry":
                pd.DataFrame(dict(target=y,estimate=p,all_four=all_wheels)).to_csv(dest/"velocity_test.csv",index=False)
    pd.DataFrame(stats).to_csv(dest/"velocity_audit.csv",index=False)


@lru_cache(maxsize=1)
def coefficients():
    return np.asarray(load_config(OUT/"low_speed/estimator.json")["coefficients"])


def snapshot_pool(mode,path,seed,cohort,n=18,scan=False):
    rng=np.random.default_rng(cohort)
    actor=evaluator(path)
    env=SwingEnv(mode,stage=3,permit_switch=False)
    samples=[]
    for i in range(n):
        start=Start(speed=float(rng.uniform(-.064,.064)))
        obs,_=env.reset(seed=cohort+i,options={"start":start})
        history=deque([g2_observation(env.plant,env.measurement)],maxlen=6)
        latch=Latch(get_guard(PREVIOUS))
        for k in range(env.limit):
            u=predict(actor,obs[None])[0]
            obs,_,end,cut,info=env.step(u)
            history.append(g2_observation(env.plant,env.measurement))
            guard=latch.step(env.plant,env.s)
            if not end and not cut and ((scan and env.s.lifted and 10<np.degrees(env.s.pitch)<47 and k%3==0) or guard):
                s=snapshot(env.plant)
                s.update(observation_history=np.stack(history),sensor_measurement=env.measurement.copy())
                samples.append(dict(trajectory_id=f"{cohort}-{i}",record={"stratum":"swing","tick":k+1,"guard":guard},
                                    state=s))
            if end or cut or guard and not scan:break
    return samples


class LowEnv(cp.CaptureEnv):
    def __init__(self,mode,group,pool=(),**kwargs):
        kwargs.pop("style",None)
        super().__init__(mode,style="H-Compact",**kwargs)
        self.group=group
        self.pool=pool
        if group in ("Z2","Z3"):
            self.observation_space=spaces.Box(-10.,10.,(33,),dtype=np.float32)

    def augmented(self,obs):
        if self.group not in ("Z2","Z3"):return obs
        p=self.plant
        if self.group=="Z3":
            speed=p._orientation()[2]
        else:
            scale=p.protocol["observation"]
            rate=obs[1]*scale["rate_scale"]
            pitch=obs[0]*scale["pitch_scale"]+p.target
            front=obs[2:4].mean()*scale["wheel_scale"]
            speed=float(feature(front,pitch,rate)@coefficients())
        return np.r_[obs,np.float32(np.clip(speed/.5,-10.,10.))].astype(np.float32)

    def attach(self,*args,**kwargs):
        return self.augmented(super().attach(*args,**kwargs))

    def reset(self,*,seed=None,options=None):
        if options is None and self.pool:
            if not hasattr(self,"draw_rng"):
                self.draw_rng=np.random.default_rng(self.seed if seed is None else seed)
            if self.draw_rng.random()<.55:
                options={"snapshot":self.pool[self.draw_rng.integers(len(self.pool))]}
        return super().reset(seed=seed,options=options)

    def step(self,action):
        obs,r,end,cut,info=super().step(action)
        steady=np.exp(-(info["pitch_error"]/.11)**2-(info["pitch_rate"]/.55)**2)
        rew=r-steady*.38*(info["body_speed"]/.22)**2
        return self.augmented(obs),float(rew),end,cut,info


def widened(initial,env,group,seed):
    kwargs=dict(n_steps=256,batch_size=128,n_epochs=5,learning_rate=4e-5,clip_range=.12,target_kl=.022)
    old=PPO.load(initial,device="cpu")
    if group=="Z1":
        model=PPO.load(initial,env=env,device="cpu",seed=seed,**kwargs)
    else:
        model=PPO("MlpPolicy",env,device="cpu",policy_kwargs=old.policy_kwargs,seed=seed,**kwargs)
        source=old.policy.state_dict()
        weights=model.policy.state_dict()
        for key,v in weights.items():
            if v.shape==source[key].shape:v.copy_(source[key])
            else:
                assert v.shape[1]==33 and source[key].shape[1]==32
                v.zero_();v[:,:32].copy_(source[key])
        model.policy.load_state_dict(weights)
        probe=np.random.default_rng(2100).normal(size=(40,32)).astype("f")
        p,_=old.predict(probe,deterministic=True)
        q,_=model.predict(np.c_[probe,np.ones(len(probe),dtype="f")],deterministic=True)
        np.testing.assert_allclose(p,q,atol=2.e-6)
    model.policy.optimizer=model.policy.optimizer_class(model.policy.parameters(),lr=4e-5,**model.policy.optimizer_kwargs)
    return model


def low_job(group):
    from .evaluation import policy
    seed=42
    dest=folder(MODELS/"low_speed"/group)
    initial=capture("learned_reference",seed)
    if (dest/"run.json").exists():return
    with backend(V2):
        old=snapshot_pool("learned_reference",policy("P0",seed),seed,12438000)
        new=snapshot_pool("learned_reference",policy("P2",seed),seed,12438100)
        pool=old+new
        env=DummyVecEnv([lambda i=i:Monitor(LowEnv("learned_reference",group,pool,seed=seed*101+i,seconds=8.,
                         reset_mode="artificial_balance")) for i in range(4)])
        model=widened(initial,env,group,seed)
        model.set_logger(configure(str(dest),["csv"]))
        t=time.perf_counter()
        model.learn(65536)
        model.save(dest/"final.zip")
        write_json(dest/"run.json",dict(seed=42,budget=65536,initial=digest(initial),actuator=digest(V2),goal_m_s=0,
                   group=group,old_terminal=len(old),new_terminal=len(new),elapsed_s=time.perf_counter()-t))
        env.close()


def low_context(group):
    scope=ExitStack()
    if group!="Z0":
        factory=lambda mode,**kw:LowEnv(mode,group,**kw)
        scope.enter_context(patch.object(co,"CaptureEnv",factory))
        scope.enter_context(patch.object(cp,"CaptureEnv",factory))
        scope.enter_context(patch.object(co,"style_for",lambda a:"H-Compact"))
        scope.enter_context(patch.object(cp,"style_for",lambda a:"H-Compact"))
    return scope


def update_windows(row,post):
    for seconds in (10,60):
        ticks=round(seconds/.02)
        name=f"low_quality_{seconds}"
        row[name]=False
        if len(post)<ticks:continue
        tail=post[ticks-250:ticks]
        vr=float(np.sqrt(np.mean(tail[:,3]**2)))
        pr=float(np.sqrt(np.mean(tail[:,1]**2)))
        rr=float(np.sqrt(np.mean(tail[:,2]**2)))
        row.update({f"v_rms_at_{seconds}":vr,f"v_max_at_{seconds}":float(abs(tail[:,3]).max()),
                    f"v_mean_at_{seconds}":float(tail[:,3].mean()),f"pitch_rms_at_{seconds}":pr,
                    f"rate_rms_at_{seconds}":rr,name:bool(row.get(f"success_{seconds}",False) and vr<=.10 and pr<=3),
                    f"strict_velocity_{seconds}":bool(row.get(f"success_{seconds}",False) and vr<=.05 and pr<=3)})


def evaluate_low(group):
    from .evaluation import policy
    seed=42
    actor=evaluator(capture("learned_reference",seed) if group=="Z0" else MODELS/"low_speed"/group/"final.zip")
    path=policy("P2",seed)
    terminal=snapshot_pool("true",path,seed,12438987,30)
    art=[Start(float(np.degrees(EQ)+v),.02,.04) for v in np.linspace(-3.,3.,18)]
    records=[]
    with low_context(group):
        for kind,cohort in (("artificial",art),("dynamic",terminal)):
            if not cohort:continue
            reports,traces,_=cp.evaluate(actor,"true",cohort,60.)
            for i,(r,tr) in enumerate(zip(reports,traces)):
                update_windows(r,tr)
                records.append(dict(group=group,cohort=kind,case=i,**r))
        results,traces,_=co.play("true",cases(),evaluator(path),actor,get_guard(PREVIOUS),duration=60.)
        for i,(r,tr) in enumerate(zip(results,traces)):
            post=tr[tr[:,-1]==1]
            update_windows(r,post)
            if len(post):
                tail=post[-250:]
                r.update(tail_max_speed=float(abs(tail[:,3]).max()),tail_mean_speed=float(tail[:,3].mean()),
                         net_x=float(tr[-1,4]-tr[0,4]),total_distance=float(abs(np.diff(tr[:,4])).sum()),
                         slew_rms=float(np.sqrt(np.mean(np.diff(tr[:,5])**2))))
            records.append(dict(group=group,cohort="complete",case=i,**r))
    dest=folder(OUT/"low_speed")
    pd.DataFrame(records).to_csv(dest/(group+".csv"),index=False)
    np.savez_compressed(dest/(group+".npz"),**{f"case_{i}":tr for i,tr in enumerate(traces)})


def run(stage,a,execute):
    if stage=="velocity-observation-audit":return audit_velocity()
    execute(low_job,["Z1","Z2","Z3"])
    execute(evaluate_low,["Z0","Z1","Z2","Z3"])
    d=pd.concat([pd.read_csv(OUT/"low_speed"/(g+".csv")) for g in ("Z0","Z1","Z2","Z3")])
    d.to_csv(OUT/"low_speed/episodes.csv",index=False)
