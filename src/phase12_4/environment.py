"""Gymnasium swing-up without controller blending or pose writes during a rollout."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ..phase12_3.environment import BalanceEnv, EQ, History
from .handover import Skill, SkillManager, region
from .plant import DT, Start, balance, frame, frozen_actor, protocol, reset_plant, swing_step


def potential(state,settings):
    angle=np.degrees(state.pitch)
    rise=np.clip(angle,0.,float(np.degrees(EQ)))/float(np.degrees(EQ))
    speed_shape=np.exp(-(.7*state.speed)**2-.12*state.rate**2)
    momentum=np.clip(state.speed/.85,0.,1.)
    load_transfer=np.clip(1-state.normal[2:].sum()/42.,0.,1.)
    return float(rise*(.82+.18*speed_shape)+(1.-rise)*
                 (settings["momentum"]*momentum+settings["rear_transfer"]*load_transfer))


def reward_terms(before,after,u,previous,state,unloaded,captured,reason,settings,verify=None,
                 first_lift=False,first_support=False,first_momentum=False):
    p=settings["reward"]
    end=bool(reason)
    return {
        "progress":p["progress"]*(p["gamma"]*(0. if end else after)-before),
        "unload":p["unload"]*int(unloaded),
        "support":p["front_support"]*int(state.lifted),
        "first_lift":p["first_lift"]*int(first_lift),
        "first_support":p["first_support"]*int(first_support),
        "first_momentum":p["first_momentum"]*int(first_momentum),
        "lift_rate":p["lift_rate"]*float(np.clip(state.rate/1.8,0.,1.))*int(unloaded),
        "terminal":p["capture"]*int(captured),
        "verify":0. if verify is None else (p["verified"] if verify else -p["verification_failure"]),
        "action":-p["action"]*u*u,
        "slew":-p["slew"]*(u-previous)**2,
        "travel":-p["travel"]*abs(state.speed),
        "clock":-p["clock"],
        "failure":-p["failure"] if end and reason!="swing_timeout" else 0.,
        "timeout":-p["timeout"] if reason=="swing_timeout" else 0.}


class SwingEnv(gym.Env):
    metadata={"render_modes":[]}
    def __init__(self,actuator_mode="true",physics_mode="planar",history=1,*,bound=None,
                 randomized=False,stage=0,env_seed=None,capture_mode="swing",balance_seed=42,
                 mechanics=None,actuator=None,split_friction=None,permit_switch=True,refinement=False,
                 verification_stride=1):
        super().__init__()
        self.p=protocol()
        self.bound=bound if bound is not None else region()
        self.plant=BalanceEnv(actuator_mode,physics_mode,1,randomized=randomized,mechanical=mechanics,
                              act_config=actuator,extra_tire_friction=split_friction)
        self.stage=stage
        self.capture_mode=capture_mode
        self.permit_switch=permit_switch
        self.refinement=refinement
        self.verification_stride=verification_stride
        self.capture_attempts=0
        self.balance_seed=balance_seed
        self.env_seed=env_seed
        self.history=History(history,self.p["observation"]["stride"],7,1)
        self.action_space=spaces.Box(-1.,1.,(1,),dtype=np.float32)
        self.observation_space=spaces.Box(-10.,10.,(history*7,),dtype=np.float32)
        self.limit=round(self.p["swing_seconds"]/DT)
        self.done=True
        self.extra_capture_steps=0

    def set_stage(self,stage):
        self.stage=int(stage)

    def set_capture_mode(self,value):
        if value not in ("swing","verify"):
            raise ValueError(value)
        self.capture_mode=value

    def sample_start(self):
        cfg=self.p["curriculum"][self.stage]
        rng=self.np_random
        on_ground=rng.random()<cfg["ground_fraction"]
        tilt=0. if on_ground else float(rng.uniform(*cfg["tilt_deg"]))
        rate=0. if on_ground else float(rng.uniform(-cfg["rate"],cfg["rate"]))
        speed=float(rng.uniform(-cfg["speed"],cfg["speed"]))
        if on_ground and "rolling_start_m_s" in cfg and rng.random()<.65:
            speed=float(rng.uniform(.22,cfg["rolling_start_m_s"]))
        return Start(tilt,rate,speed)

    def sensed(self,s):
        a=self.p["observation"]
        values=np.r_[s.pitch,s.rate,self.robot.speeds]
        if self.plant.noisy:
            n=self.plant.protocol["domain"]
            amplitude=[np.radians(n["pitch_noise_deg"]),n["rate_noise"],*[n["wheel_noise"]]*4]
            values+=self.plant.sensor_bias+self.plant.np_random.normal(0.,amplitude)
        self.measurement=values.copy()
        values/=np.array([a["pitch_rad"],a["rate_rad_s"],*[a["wheel_rad_s"]]*4])
        return np.clip(values,-a["clip"],a["clip"])

    @property
    def robot(self):
        return self.plant.robot

    def reset(self,*,seed=None,options=None):
        if not hasattr(self,"_initialized"):
            seed=self.env_seed if seed is None else seed
            self._initialized=True
        super().reset(seed=seed)
        start=options["start"] if options and "start" in options else self.sample_start()
        if isinstance(start,dict):
            start=Start(**start)
        self.start=start
        self.plant.set_stage(self.stage)
        reset_plant(self.plant,start,int(self.np_random.integers(0,2**31-1)))
        self.manager=SkillManager(self.bound)
        self.manager.start()
        self.tick=self.airborne=self.support_ticks=0
        self.prev=0.
        self.s=frame(self.plant)
        self.momentum_ready=self.s.speed>=.65
        self.phi=potential(self.s,self.p["reward"])
        self.history.reset(self.sensed(self.s))
        self.x=float(self.robot.data.xpos[self.robot.base,0])
        self.travel=self.max_excursion=self.positive_work=self.absolute_work=self.saturated=0.
        self.lift_s=self.support_s=self.unload_s=None
        self.finished_reason=""
        self.max_pitch=float(np.degrees(self.s.pitch))
        self.max_pitch_rate=abs(self.s.rate)
        self.done=False
        self.capture_stats=None
        self.first_loads=self.s.loaded.copy()
        return self.history.observation(),{"four_wheels":bool(self.s.loaded.all()),
              "initial_pitch_deg":start.pitch_deg,"hull_contact":self.s.collision}

    def swing_failure(self):
        r=self.robot
        s=self.s
        thresholds=self.p["safety"]
        if not np.isfinite(np.r_[r.data.qpos,r.data.qvel]).all() or abs(r.data.time-self.tick*DT)>1e-5:
            return "numerical"
        if s.collision:
            return "body_contact"
        if not thresholds["pitch_deg"][0]<=np.degrees(s.pitch)<=thresholds["pitch_deg"][1]:
            return "pitch_limit"
        if abs(np.degrees(s.roll))>thresholds["roll_deg"]:
            return "roll_limit"
        if self.airborne>=self.p["contact"]["airborne_ticks"]:
            return "airborne"
        if abs(s.speed)>thresholds["velocity_m_s"] or self.max_excursion>thresholds["travel_m"]:
            return "motion_limit"
        return ""

    def step(self,action):
        if self.done:
            raise RuntimeError("reset must precede a new swing-up")
        raw=float(np.asarray(action).item())
        if not np.isfinite(raw):
            raise ValueError("non-finite action")
        u=float(np.clip(raw,-1.,1.))
        r=self.robot
        prior_speed=r.speeds
        prev_x=float(r.data.xpos[r.base,0])
        self.s=s=swing_step(self.plant,u)
        t=(self.tick+1)*DT
        self.tick+=1
        work=r.data.ctrl*(prior_speed+r.speeds)*(DT/2)
        self.positive_work+=float(np.maximum(work,0.).sum())
        self.absolute_work+=float(abs(work).sum())
        x=float(r.data.xpos[r.base,0])
        self.travel+=abs(x-prev_x)
        self.max_excursion=max(self.max_excursion,abs(x-self.x))
        self.saturated+=float((abs(r.data.ctrl)>=5.9999).mean())
        self.max_pitch=max(self.max_pitch,np.degrees(s.pitch))
        self.max_pitch_rate=max(self.max_pitch_rate,abs(s.rate))
        self.airborne=0 if s.loaded.any() else self.airborne+1
        self.support_ticks=self.support_ticks+1 if s.lifted else 0
        unloaded=s.loaded[:2].all() and s.normal[2:].sum()<self.p["contact"]["unload_N"]
        if unloaded and self.unload_s is None:
            self.unload_s=t
        first_lift=s.lifted and self.lift_s is None
        first_support=self.support_ticks>=self.p["contact"]["support_ticks"] and self.support_s is None
        first_momentum=not self.momentum_ready and s.speed>=.65 and np.degrees(s.pitch)<8.
        if first_momentum:
            self.momentum_ready=True
        if first_lift:
            self.lift_s=t
        if first_support:
            self.support_s=t
        reason=self.swing_failure()
        eligible=self.permit_switch and not reason and self.manager.decide(self.plant,s)
        timeout=not eligible and not reason and self.tick>=self.limit
        self.history.append(self.sensed(s),[u])
        observation=self.history.observation().copy()
        verified=None
        if eligible:
            self.capture_attempts+=1
        if eligible and self.capture_mode=="verify" and (self.capture_attempts-1)%self.verification_stride==0:
            self.capture_stats=balance(self.plant,10.,frozen_actor(self.balance_seed),measured=self.measurement)
            verified=self.capture_stats["reason"]=="time_limit"
            self.extra_capture_steps+=round(self.capture_stats["seconds"]/DT)
            self.manager.finish(verified)
        self.finished_reason=reason or ("swing_timeout" if timeout else "" if not eligible else "candidate")
        self.done=bool(reason or timeout or eligible)
        if reason or timeout:
            self.manager.finish(False)
        new=potential(s,self.p["reward"])
        terms=reward_terms(self.phi,new,u,self.prev,s,unloaded,eligible,
                           reason or ("swing_timeout" if timeout else ""),self.p,verified,first_lift,first_support,
                           first_momentum)
        if self.refinement:
            # Shape the physical approach to the same frozen region. A fast lift
            # loses value before the actor reaches an unrecoverable pitch.
            angle=np.degrees(s.pitch)
            grounded_fraction=float(np.clip(1.-max(angle,0.)/12.,0.,1.))
            high_speed=max(s.speed-.92,0.)
            high_rate=max(s.rate-1.32,0.)
            near=np.exp(-((angle-27.)/8.)**2-((s.rate-.65)/.9)**2-(s.speed/.52)**2)
            terms.update(momentum_overshoot=-.18*grounded_fraction*high_speed**2,
                         rate_overshoot=-.12*float(np.clip(angle/12.,0.,1.))*high_rate**2,
                         controlled_approach=.15*float(near)*int(s.lifted))
        self.phi=new
        self.prev=u
        info={"action_executed":np.array([u],dtype=np.float32),"is_success":eligible,
              "reason":self.finished_reason,"phase":str(self.manager.state),"reward_terms":terms,
              "rear_unload":self.unload_s is not None,"two_wheel":self.support_s is not None,
              "eligible":eligible,"verified":verified,"extra_capture_steps":self.extra_capture_steps}
        return observation,float(sum(terms.values())),bool(reason or eligible),bool(timeout),info

    def episode_metrics(self):
        r=self.robot
        return {"rear_unload":self.unload_s is not None,"two_wheel":self.support_s is not None,
                "eligible":self.manager.switch_s is not None,
                "swingup_seconds":self.tick*DT,"rear_lift_s":self.lift_s,"rear_unload_s":self.unload_s,
                "first_support_s":self.support_s,"switch_s":self.manager.switch_s,
                "max_swing_pitch_deg":float(self.max_pitch),"maximum_pitch_rate":self.max_pitch_rate,
                "travel_m":self.travel,"max_excursion_m":self.max_excursion,
                "positive_work_j":self.positive_work,"absolute_work_j":self.absolute_work,
                "motor_work_j":r.work,"swing_torque_saturation_ratio":self.saturated/max(self.tick,1),
                "mass_kg":float(r.model.body_mass.sum()),"friction":r.p["friction"][0],
                "ballast_x_m":r.p["ballast"][0],"ballast_z_m":r.p["ballast"][2],
                "initial_pitch_deg":self.start.pitch_deg,"initial_speed_m_s":self.start.speed,
                "true_delay_s":None if self.plant.mode!="true" else float(r.actuator.params["delay"][0]),
                "true_deadzone":None if self.plant.mode!="true" else float(r.actuator.params["deadzone"][0]),
                "force_schedule":repr(self.start.forces),"failure_reason":self.finished_reason}
