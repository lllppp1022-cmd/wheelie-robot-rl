"""A single actor retains control throughout the balance diagnostic."""
from collections import deque

import numpy as np

from ..phase12_4.plant import DT, frame
from ..phase12_4_1.capture import CaptureEnv, pack, result
from ..phase12_4_1.common import predict
from ..phase12_4_1.coordination import Episode, save_frame
from .training import ContinuationEnv


class SingleEnv(ContinuationEnv):
    def __init__(self,mode,cap,group,seed):
        super().__init__(mode,None,group,seed)
        self.duration=12.
        self.balance=None
        self.event=None
        self.after=[]
        self.stats={}

    def reset(self,*,seed=None,options=None):
        obs,info=super().reset(seed=seed,options=options)
        self.balance=None
        self.event=None
        self.after=[]
        self.stats={}
        self.duration=(12.,12.,16.,20.)[self.stage] if not options else options.get("duration",12.)
        return obs,info

    def step(self,action):
        if self.done:
            raise RuntimeError("Single actor episode needs reset")
        e=self.e
        if self.balance is not None:
            _,r,end,cut,info=self.balance.step(action)
            # Update the same 7-D observation using current measured pitch and wheel speeds.
            e.s=frame(e.plant)
            sensed=e.sensed(e.s)
            e.history.append(sensed,np.asarray(action,dtype=np.float32))
            obs=e.history.observation().copy()
            terms=info["reward_terms"]
            self.after.append(pack(e.plant,info))
            self.done=end or cut
            if self.done:
                self.stats.update(result(np.asarray(self.after),info["reason"],len(self.after)*DT))
                self.stats["failed_stage"]="" if cut else "holding"
            two=self.stats["two_wheel"]
            reward=r
        else:
            obs,reward,end,cut,info=e.step(action)
            terms=info["reward_terms"]
            two=info["two_wheel"]
            if not (end or cut) and self.latch.step(e.plant,e.s):
                self.event=float(e.robot.data.time)
                self.stats=e.episode_metrics()
                self.stats.update(eligible=True,switch=False,evaluation_event_s=self.event,
                                  handover_rate=e.s.rate,handover_speed=e.s.speed,
                                  handover_pitch=np.degrees(e.s.pitch))
                # This only advances the scoring horizon on the same physical plant.
                self.balance=CaptureEnv(self.mode)
                self.balance.attach(e.plant,self.duration,measured=e.measurement)
                terms={**terms,"first_evaluation_event":3.0}
                reward+=3.
            self.done=end or cut
            if self.done:
                self.stats={**e.episode_metrics(),"eligible":False,"switch":False,"reason":info["reason"],
                            "failed_stage":"swing","seconds":0.,**{k:False for k in (
                            "success_2","success_10","success_30","success_60","strict_10","strict_60","low_speed_10")}}
        for key,val in terms.items():
            stat=self.reward_components.setdefault(key,[0,0.,0.])
            stat[0]+=1
            stat[1]+=val
            stat[2]+=val*val
        if self.done and self.kind=="G":
            self.counts["natural_with_support"]+=int(two)
        info.update(two_wheel=two,start_kind=self.kind,candidate=self.event is not None,
                    feedback_evaluated=False,measured_capture=None,capture_ticks=0,capture_horizon=0.,
                    reward_terminal=0.)
        return obs,reward,end,cut,info


def single_trials(mode,actor,starts,duration=60.,record=False):
    jobs=[]
    eps=[]
    for j,case in enumerate(starts):
        env=SingleEnv(mode,None,"E",41411+j)
        obs,_=env.reset(seed=41411+j,options={"kind":"G","start":case,"duration":duration})
        ep=Episode(env.e,obs,env.latch,deque(maxlen=6))
        if record:
            save_frame(ep,"swing",full=True)
        jobs.append((env,ep))
        eps.append(ep)
    pending=jobs.copy()
    while pending:
        actions=predict(actor,np.stack([ep.obs for _,ep in pending]))
        next_group=[]
        for (env,ep),u in zip(pending,actions):
            holding=env.balance is not None
            ep.obs,_,end,cut,info=env.step(u)
            if record:
                ep.capture=env.balance
                save_frame(ep,"capture" if holding else "swing",info["reason"] or "rolling",
                           True,info if holding else None)
                if env.event and not holding:
                    ep.replay[-1][0]["status"]="EVALUATION EVENT"
            if end or cut:
                ep.stat=env.stats
            else:
                next_group.append((env,ep))
        pending=next_group
    return [dict(case_id=j,**ep.stat) for j,ep in enumerate(eps)],eps


def validate_single(mode,actor,cases):
    rows,_=single_trials(mode,actor,cases,duration=10.)
    summary={k:float(np.mean([r[k] for r in rows])) for k in ("rear_unload","two_wheel","eligible","switch",
                                                           "success_10","strict_10","low_speed_10")}
    summary["mean_peak_pitch"]=float(np.mean([r["max_swing_pitch_deg"] for r in rows]))
    return summary
