"""Paired plant trials under fixed commands and fixed controller parameters."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

from ..experiments import duration_of_longest, landing_metrics, write_json
from ..model import ROOT, WHEELS, load_config, model_xml
from .actuator import CONFIG, TrueSyntheticActuator
from .audit import profile
from .dataset import altered_mechanics
from .learning import LearnedActuator, Predictor, model_folder
from .simulation import DT, Feedback, action_for, fast_integrate, make_robot, nominal, observable

FROZEN=CONFIG/"feedback_frozen.yaml"
FAMILY=("ideal","true","A1","A2","B","C")
MODE_MAP={"ideal":"ideal","true":"true","learned_measured":"A2","learned_measured_predicted":"A1",
          "learned_reference":"B","learned_load_aware":"C"}


def backend(mode, checkpoints=None, true_config=None, seed=0):
    mode=MODE_MAP.get(mode,mode)
    if mode=="ideal":
        from ..actuators import IdealActuator
        return IdealActuator(nominal()[1]["omega_max"])
    if mode=="true":
        return TrueSyntheticActuator(true_config,seed=seed)
    kind="A" if mode in ("A1","A2") else mode
    predictor=checkpoints[kind]
    if isinstance(predictor,(str,Path)):
        predictor=Predictor(predictor)
    return LearnedActuator(predictor, "measured" if mode in ("A2","C") else "predicted")


def case_specs(config, count, seed=42628):
    rng=np.random.default_rng(seed)
    eq=config["equilibrium_rad"]
    first=[(0.,0.,0.),(1.,0.,0.),(-1.,0.,0.),(3.,0.,0.),(-3.,0.,0.),
           (0.,.12,0.),(0.,-.12,0.),(0.,0.,.10),(0.,0.,-.10)]
    while len(first)<count:
        first.append(tuple(rng.uniform([-3.,-.14,-.12],[3.,.14,.12])))
    return [dict(case=f"b{i:02d}",initial={"pitch":eq+np.radians(a),"pitch_rate":w,"speed":v},
                 disturbance=float(10*(-1)**i) if i>=count-3 and i>=9 else 0.)
            for i,(a,w,v) in enumerate(first[:count])]


def analyze(frame,scenario,dt,expected_pitch,switch_ticks):
    support=(frame.contact_mode=="front_only") & (frame.rear_gap>=.002)
    motor=frame[[f"wheel_torque_{w}" for w in WHEELS]].to_numpy()
    speed=frame[[f"wheel_speed_{w}" for w in WHEELS]].to_numpy()
    takes=frame[np.r_[False,frame.rear_contact.iloc[:-1].to_numpy()>0] & (frame.rear_contact==0)]
    first_lift=frame[(frame.rear_contact==0)&(frame.rear_gap>=.002)]
    numbers=dict(duration=float(frame.time.iloc[-1]),end_reason="time_limit",end_contact=frame.contact_mode.iloc[-1],
        support_s=duration_of_longest(support.to_numpy(),dt),support_total_s=float(support.sum()*dt),
        rear_unload_edges=len(takes), first_rear_clear_s=float(first_lift.time.iloc[0]) if len(first_lift) else None,
        pitch_max_deg=float(frame.pitch_deg.max()),pitch_min_deg=float(frame.pitch_deg.min()),
        pitch_rmse_deg=float(np.sqrt(np.mean((frame.pitch_deg-expected_pitch)**2))),
        pitch_rate_rms_rad_s=float(np.sqrt(np.mean(frame.pitch_rate**2))),
        speed_rms_m_s=float(np.sqrt(np.mean(frame.base_velocity_x**2))),
        final_x_m=float(frame.base_position_x.iloc[-1]),peak_front_N=float(frame.front_normal_force.max()),
        peak_torque_Nm=float(abs(motor).max()),torque_rms_Nm=float(np.sqrt(np.mean(motor**2))),
        saturation_fraction=float((abs(motor)>=5.999).mean()),max_rear_gap_m=float(frame.rear_gap.max()),
        min_hull_gap_m=float(frame.hull_gap.min()),nonwheel=bool(frame.nonwheel_contact.any()),
        max_speed_rad_s=float(abs(speed).max()),drive_work_J=float(frame.motor_work.iloc[-1]),
        command_rate_rms=float(np.sqrt(np.mean(np.diff(frame.command_linear)**2))/dt))
    falls=frame[frame.nonwheel_contact>0]
    if scenario in ("balance","wheelie"):
        if scenario=="balance" or len(first_lift):
            from_lift=0 if scenario=="balance" else first_lift.index[0]
            losses=frame[(frame.index>=from_lift)&(frame.pitch_deg<9)]
            if len(losses):
                falls=pd.concat([falls,losses]).sort_index()
        if len(falls):
            numbers.update(end_reason="nonwheel_contact" if falls.nonwheel_contact.iloc[0] else "balance_loss",
                           failed_at_s=float(falls.time.iloc[0]))
        if scenario=="wheelie":
            row=frame.iloc[int(np.argmin(abs(frame.time-switch_ticks*DT)))]
            numbers.update(switch_pitch_deg=float(row.pitch_deg),switch_rate_rad_s=float(row.pitch_rate),
                           switch_velocity_m_s=float(row.base_velocity_x))
    if scenario=="landing":
        numbers.update(landing_metrics(frame,dt))
    numbers["success_10s"]=bool(numbers["support_s"]>=9.99 and not numbers["nonwheel"])
    return numbers


def trial(out, scenario, mode, checkpoints, *, initial=None,duration=12., case="nominal", scheme="controller",
          control=None,fixed=None,disturbance=0.,mechanical=None,true_config=None,passive=False,
          video=False,short_log=False,profile_type=None,variant=None):
    settings=load_config(FROZEN) if control is None else control
    actuator=backend(mode,checkpoints,true_config)
    r=make_robot(scenario,actuator,mechanical,variant)
    initial=initial or {}
    r.reset(**initial)
    feedback=Feedback(settings)
    count=round(duration/DT)
    signal=np.zeros(count)
    yaw=np.zeros(count)
    clock=np.arange(count)*DT
    if scenario in ("air","ground","low_speed"):
        signal=np.array([profile(t) for t in clock])
        if profile_type=="differential":
            yaw[(clock>2.)&(clock<4.5)]=.22
    if profile_type=="active_landing":
        signal[(clock>=.06)&(clock<.25)]=-.22
    if scenario=="landing" and profile_type=="reverse_landing":
        signal[(clock>=.04)&(clock<.14)]=.12
    rows, qpos, qvel, commands=[],[],[],[]
    previous_velocity=None
    keep_physics=scenario=="landing"
    def record():
        if short_log:
            state=r.pitch_state()
            gaps,hull=r.clearances()
            force,_,_,loaded,hit=r.contacts(gaps)
            mode="front_only" if loaded[:2].all() and not loaded[2:].any() else "mixed"
            row=dict(time=r.data.time,pitch_deg=np.degrees(state[0]),pitch_rate=state[1],base_velocity_x=state[2],
                     contact_mode="body_contact" if hit else mode,rear_gap=gaps[2:].min(),hull_gap=hull,
                     rear_contact=int(loaded[2:].any()),nonwheel_contact=int(hit),front_normal_force=force[:2].sum(),
                     base_position_x=r.data.xpos[r.base,0],motor_work=r.work,command_linear=r.command[0])
            for i,name in enumerate(WHEELS):
                row[f"wheel_torque_{name}"]=r.data.actuator_force[i]
                row[f"wheel_speed_{name}"]=r.speeds[i]
        else:
            row=r.sample()
        row["external_x_N"]=float(r.data.xfrc_applied[r.base,0])
        rows.append(row)
        if video:
            qpos.append(r.data.qpos.copy())
            qvel.append(r.data.qvel.copy())
    record()
    for k in range(count):
        obs=observable(r,previous_velocity)
        previous_velocity=obs["inertial_linear_velocity"]
        if isinstance(actuator,LearnedActuator):
            actuator.observe(obs)
        if fixed is not None:
            command=tuple(fixed[k])
        else:
            command=action_for(scenario,k,feedback,signal,r,yaw)
        commands.append(command)
        r.data.xfrc_applied[r.base,0]=disturbance if 3.<=clock[k]<3.08 else 0.
        r.control(*command,passive=passive)
        feedback.update(command[0])
        if keep_physics:
            for _ in range(r.substeps):
                r.integrate()
                record()
        else:
            fast_integrate(r)
            record()
        if short_log and r.clearances()[1]<-.001:
            break
    frame=pd.DataFrame(rows)
    dt=r.dt if keep_physics else DT
    if keep_physics:
        frame["com_accel_z"]=np.gradient(frame.com_velocity_z.to_numpy(),dt)
    switch=sum(ticks for _,ticks in settings["wheelie_segments"])
    metrics=analyze(frame,scenario,dt,np.degrees(settings["equilibrium_rad"]) if scenario in ("balance","wheelie") else 0.,switch)
    metrics.update(mode=mode,scheme=scheme,case=case,scenario=scenario,external_x_N=disturbance,
                   model_variant=r.variant,measurement_hz=round(1/dt),initial=initial,
                   command_sha256=sha256(np.asarray(commands,dtype=np.float64).tobytes()).hexdigest())
    if out is not None:
        out.mkdir(parents=True,exist_ok=True)
        label=f"{scheme}_{scenario}_{case}_{mode}"
        frame.to_csv(out/f"{label}.csv",index=False,float_format="%.8g")
        if video:
            xml=model_xml(r.p,r.drive,r.variant,r.fixture)
            np.savez_compressed(out/f"{label}.npz",time=frame.time,qpos=qpos,qvel=qvel)
            metrics.update(dict(robot_parameters=r.p,drive=r.drive,model=r.variant,fixture=r.fixture,
                  controller=f"{scheme} / {mode}",robot=r.p["version"],initial=initial,
                  model_sha256=sha256(xml.encode()).hexdigest(),simulation_seconds=float(frame.time.iloc[-1]),
                  checkpoint_sha256=(getattr(checkpoints.get("A" if mode in ("A1","A2") else mode),"digest",None)
                                     if checkpoints and mode not in ("true","ideal") else None)))
        write_json(out/f"{label}.json",metrics)
    return frame,np.asarray(commands),metrics


def paired_error(actual,reference):
    a,b=actual.iloc[:len(reference)],reference.iloc[:len(actual)]
    result={}
    for label,columns in (("wheel_speed_rmse",[f"wheel_speed_{w}" for w in WHEELS]),("base_speed_rmse",["base_velocity_x"]),
                          ("pitch_rmse_against_true",["pitch_deg"]),
                          ("torque_rmse",[f"wheel_torque_{w}" for w in WHEELS])):
        if all(c in a for c in columns):
            result[label]=float(np.sqrt(np.mean((a[columns].to_numpy()-b[columns].to_numpy())**2)))
    result["contact_disagreement"]=float(np.mean(a.contact_mode.to_numpy()!=b.contact_mode.to_numpy()))
    return result


def get_checkpoints(root,selected=None,seed=42):
    result={}
    for kind in ("A","B","C"):
        path=model_folder(root,kind)/f"{kind.lower()}_seed{seed}.pt"
        if selected and kind in selected:
            path=root/selected[kind]
        if path.exists():
            net=Predictor(path)
            net.digest=sha256(path.read_bytes()).hexdigest()
            result[kind]=net
    return result


def modes_for(checkpoints):
    return [m for m in FAMILY if m in ("ideal","true") or ("A" if m in ("A1","A2") else m) in checkpoints]


def matrix(root,out,protocol,selected=None,quick=False,case_filter=None,validation=False,recommended=None):
    config=load_config(FROZEN)
    cl_dir=out/"traces"
    metrics=[]
    checkpoints=get_checkpoints(root,selected)
    scenarios=("air","ground","balance","wheelie","landing")
    if case_filter:
        if case_filter not in scenarios:
            raise ValueError(f"Unknown closed-loop scenario: {case_filter}")
        scenarios=(case_filter,)
    for scheme in ("command","controller"):
        for scenario in scenarios:
            init={"pitch":config["equilibrium_rad"]+np.radians(1)} if scenario=="balance" else {}
            if scenario=="landing":
                init={"pitch":np.radians(18.),"pitch_rate":np.radians(-25.)}
            duration=3. if scenario=="landing" else 12. if scenario in ("wheelie","balance") else 14.
            if quick:
                duration=2.0
            experiments=[("nominal", None)]
            if not quick and not validation and scenario=="ground":
                experiments.append(("differential","differential"))
            if not quick and scenario=="landing":
                experiments.append(("active","active_landing"))
            for case,profile_type in experiments:
                fs,cmd,truth=trial(cl_dir,scenario,"true",checkpoints,initial=init,duration=duration,case=case,
                                   scheme=scheme,video=not validation,profile_type=profile_type)
                metrics.append({**truth,**paired_error(fs,fs)})
                for mode in modes_for(checkpoints):
                    if mode=="true":
                        continue
                    fy,used,report=trial(cl_dir,scenario,mode,checkpoints,initial=init,duration=duration,case=case,scheme=scheme,
                             fixed=cmd if scheme=="command" else None,video=not validation,profile_type=profile_type)
                    if scheme=="command":
                        assert np.array_equal(used,cmd)
                    metrics.append({**report,**paired_error(fy,fs)})
        print(f"closed loop {scheme}: {len(metrics)} paired trials",flush=True)
    if "landing" in scenarios and not validation:
        _,_,passive=trial(cl_dir,"landing","true",checkpoints,initial={"pitch":np.radians(18.),"pitch_rate":np.radians(-25.)},
                          duration=3.,case="passive_diagnostic",scheme="command",passive=True)
        metrics.append(passive)
    if "wheelie" in scenarios and not quick and not validation:
        fs,cmd,target=trial(cl_dir,"wheelie","true",checkpoints,case="3d",variant="3d",scheme="controller",video=True)
        metrics.append({**target,**paired_error(fs,fs)})
        for mode in modes_for(checkpoints):
            if mode=="true":
                continue
            fy,_,result=trial(cl_dir,"wheelie",mode,checkpoints,case="3d",variant="3d",scheme="controller",video=True)
            metrics.append({**result,**paired_error(fy,fs)})
        legacy={**config,"legacy_only":True,"wheelie_segments":[[-1.,15],[-.1,5]]}
        for mode in ("true","ideal"):
            _,_,entry=trial(cl_dir,"wheelie",mode,checkpoints,control=legacy,case="phase12_1_controller",
                            duration=12.,scheme="controller")
            metrics.append(entry)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(metrics).to_csv(out/"paired_metrics.csv",index=False)
    if "balance" in scenarios and not quick and not validation:
        trials=[]
        for seed in protocol["seeds"]:
            nets=get_checkpoints(root,seed=seed)
            for case in case_specs(config,protocol["balance_initial_cases"]):
                modes=modes_for(nets)
                if seed!=protocol["seeds"][0]:
                    modes=[m for m in modes if m not in ("true","ideal")]
                if recommended and seed==protocol["seeds"][0]:
                    modes.append("frozen_"+recommended)
                for mode in modes:
                    is_frozen=mode.startswith("frozen_")
                    used=checkpoints if is_frozen else nets
                    rmode=mode.removeprefix("frozen_")
                    _,_,r=trial(out/"balance_trials", "balance",rmode,used,initial=case["initial"],
                                case=f"seed{seed}_{case['case']}_{mode}",duration=10.4,
                                disturbance=case["disturbance"],short_log=True)
                    trials.append({**r,"mode":mode,"network_seed":seed})
            print(f"paired balance {seed}: {len(trials)} trials accumulated",flush=True)
        pd.DataFrame(trials).to_csv(out/"balance_initial_conditions.csv",index=False)
        extension=[]
        for mode in modes_for(checkpoints):
            _,_,row=trial(out/"balance_trials","balance",mode,checkpoints,
                          initial={"pitch":config["equilibrium_rad"]+np.radians(1)},case="extended_30s",
                          duration=30.,short_log=True)
            extension.append(row)
        pd.DataFrame(extension).to_csv(out/"balance_30s.csv",index=False)
    return pd.DataFrame(metrics)


def benchmark(out,nets):
    reports=[]
    for key,p in nets.items():
        for size in (1,8,16,32):
            x=np.zeros((4*size,len(p.x_mean)),dtype=np.float32)
            for _ in range(50):
                p.predict(x)
            timing=[]
            for _ in range(400):
                start=perf_counter_ns()
                p.predict(x)
                timing.append((perf_counter_ns()-start)/1e6)
            reports.append(dict(kind=key,environments=size,median_ms=float(np.median(timing)),
                                p95_ms=float(np.quantile(timing,.95)),network_inputs=x.shape[-1]))
    pd.DataFrame(reports).to_csv(out/"cpu_inference.csv",index=False)
    return reports
