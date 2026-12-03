"""Episode-level datasets with explicit pre/post control semantics."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from ..actuators import mix
from ..experiments import write_json
from ..model import ROOT, WHEELS, load_config
from .actuator import CONFIG, TrueSyntheticActuator
from .simulation import (DT, EXCITATIONS, PROTOCOL, SCENARIOS, Feedback, action_for,
                         excitation, fast_integrate, initial_for, make_robot, nominal, observable, support)

GROUPS = ("command", "delayed_command", "effective_command", "valve", "reference_pre",
          "wheel_ref", "wheel_speed", "wheel_speed_next", "wheel_torque", "normal_force", "contact_state")
BODY = ("time", "linear", "yaw_command", "base_velocity_x", "base_velocity_y", "base_velocity_z",
        "pitch", "pitch_rate", "roll", "roll_rate", "yaw", "yaw_rate", "imu_ax", "imu_ay", "imu_az",
        "front_contact", "rear_contact", "nonwheel_contact", "rear_gap", "hull_gap")
COLUMNS = BODY + tuple(f"{group}_{wheel}" for group in GROUPS for wheel in WHEELS)
GROUP_INDEX = {group: slice(len(BODY)+i*4,len(BODY)+(i+1)*4) for i,group in enumerate(GROUPS)}
COL = {name:i for i,name in enumerate(COLUMNS)}
FRACTIONS = (.22,.27,.18,.08,.08,.17)
DURATION = (14.,14.,13.,5.,3.,14.)


def altered_mechanics(base, scale=1., ballast_x=0., friction=None, asymmetric=False):
    new = {**base}
    for key in ("chassis_mass","ballast_mass","wheel_mass"):
        new[key] = float(base[key]*scale)
    new["chassis_inertia"] = (np.array(base["chassis_inertia"])*scale).tolist()
    new["ballast"] = (np.asarray(base["ballast"])+[ballast_x,0,0]).tolist()
    if asymmetric:
        new["ballast"][1] = .035
    if friction is not None:
        new["friction"] = [friction,*base["friction"][1:]]
    return new


def sample_row(r, obs, previous_reference, command, force, flags, collision, gaps, hull):
    v = obs["inertial_linear_velocity"]
    rotation = r.data.xmat[r.base].reshape(3,3)
    yaw = np.arctan2(rotation[1,0],rotation[0,0])
    yaw_rate = (rotation.T @ r.velocity("chassis")[:3])[2]
    initial_time = r.data.time
    speed = r.speeds
    dt = r.p["control_dt"]
    r.control(*command)
    act = r.actuator
    values = [np.array([initial_time,*command,*v,obs["pitch"],obs["pitch_rate"],obs["roll"],obs["roll_rate"],
                        yaw,yaw_rate,obs["imu_ax"],obs["imu_ay"],obs["imu_az"],
                        flags[:2].all(),flags[2:].any(),collision,gaps[2:].min(),hull]),
              mix(*command), act.delayed, act.effective, act.z, previous_reference, r.reference,
              speed, np.empty(4), r.data.actuator_force.copy(), force, flags]
    return np.concatenate(values).astype(np.float32)


def episode(r, scenario, seed, kind, duration, setup, *, ood=False, passive=False, collect_impact=False):
    rng = np.random.default_rng(seed)
    if scenario == "wheelie":
        segments = [[float(np.clip(value+rng.uniform(-.035,.035),-1,1)), int(ticks+rng.integers(-1,2))]
                    for value,ticks in setup["wheelie_segments"]]
        setup = {**setup,"wheelie_segments":segments}
    f = Feedback(setup)
    initial = initial_for(scenario, setup["equilibrium_rad"], rng)
    r.reset(**initial)
    steps = round(duration / DT)
    signal = excitation(kind, steps, rng, scenario, ood)
    yaw = None
    if scenario == "balance":
        signal *= .014
    if scenario == "ground" and seed % 3 == 0:
        yaw = .24*excitation("sine",steps,rng,scenario,ood)
    if scenario == "landing":
        signal[:] = 0.
        if seed % 2 == 0 and not passive:
            signal[(np.arange(steps)*DT>=.06) & (np.arange(steps)*DT<.25)] = -.22
    rows, physical = np.empty((steps,len(COLUMNS)), dtype=np.float32), []
    prev_vel = None
    reason = "time_limit"
    for k in range(steps):
        obs = observable(r, prev_vel)
        prev_vel = obs["inertial_linear_velocity"]
        previous_reference = r.actuator.reference.copy()
        command = action_for(scenario,k,f,signal,r,yaw)
        force, flags, collision, gaps = support(r)
        _, hull = r.clearances()
        rows[k] = sample_row(r,obs,previous_reference,command,force,flags,collision,gaps,hull)
        if passive:
            r.data.ctrl[:] = 0.
            rows[k,GROUP_INDEX["wheel_torque"]] = 0.
        f.update(command[0])
        if collect_impact:
            for _ in range(r.substeps):
                r.integrate()
                forces, _, present, loaded, hit = r.contacts()
                physical.append(np.r_[r.data.time,forces,present,loaded,hit])
        else:
            fast_integrate(r)
        rows[k,GROUP_INDEX["wheel_speed_next"]] = r.speeds
        if not np.isfinite(rows[k]).all():
            reason = "nonfinite"
            rows = rows[:k]
            break
        if k>=4 and r.clearances()[1]<-.001:
            rows = rows[:k+1]
            reason = "body_contact"
            break
        if scenario == "balance" and r.pitch_state()[0]<np.radians(9):
            rows = rows[:k+1]
            reason = "balance_loss"
            break
    return rows, {"initial":initial,"termination_reason":reason,"passive":passive,
                  "wheelie_segments":setup["wheelie_segments"] if scenario=="wheelie" else None}, np.asarray(physical)


def data_dir(root, label):
    return root/"data/synthetic/phase12_2"/label


def collect(root, minutes, label="full", seed=None, reuse=False, quick=False):
    path = data_dir(root,label)
    path.mkdir(parents=True,exist_ok=True)
    protocol = load_config(PROTOCOL)
    control = load_config(CONFIG/"feedback_frozen.yaml")
    p, drive, true = nominal()
    splits = {"train":.70,"validation":.15,"test":.15}
    if label=="full" and not quick:
        splits.update({name:.016 for name in ("excitation","mechanical","actuator","transition")})
    all_index = []
    for split,fraction in splits.items():
        archive = path/f"{split}.npz"
        meta = path/f"{split}_episodes.json"
        if reuse and archive.exists() and meta.exists():
            existing = json.loads(meta.read_text(encoding="utf-8"))
            if existing.get("schema_version") == 2 and existing["requested_minutes"] == minutes and existing["override_seed"] == seed:
                all_index.extend(existing["episodes"])
                continue
        split_seed = protocol["split_seeds"][split]+(seed or 0)
        rng = np.random.default_rng(split_seed)
        arrays, index, impact, offset = [],[],{},0
        for scenario, share, duration in zip(SCENARIOS,FRACTIONS,DURATION):
            if split=="transition" and scenario not in ("wheelie","landing","balance"):
                continue
            target = max(1,round(minutes*60*fraction*share/DT))
            if quick:
                duration = min(duration, 2.8)
            mechanical = altered_mechanics(p,1.10,-.014,.73,True) if split=="mechanical" else p
            parameters = ({**true,"delay":[.10,.14,.10,.14],"deadzone":[.09,.12,.09,.12],"fall_tau":.17}
                          if split=="actuator" else true)
            r = make_robot(scenario,TrueSyntheticActuator(parameters, seed=split_seed),mechanical)
            done, count = 0,0
            while (done<target or count<2) and count<target//3+12:
                e_seed = int(rng.integers(0,2**31-1))
                kind = EXCITATIONS[count%len(EXCITATIONS)] if split!="excitation" else ("chirp","hold","step")[count%3]
                key = f"{label}-{split}-{scenario}-{count:04d}"
                passive = scenario=="landing" and count%11==10
                arr, detail, raw = episode(r,scenario,e_seed,kind,duration,control,
                                           ood=split=="excitation",passive=passive,
                                           collect_impact=scenario=="landing")
                if detail["termination_reason"]=="nonfinite":
                    raise FloatingPointError(f"Non-finite physical sample in {key}")
                assert len(arr)>0
                index.append(dict(id=key, split=split, seed=e_seed, split_seed=split_seed, scenario=scenario,
                                  excitation=kind, steps=len(arr), seconds=len(arr)*DT, offset=offset,
                                  model_version=p["version"], actuator_version=true["version"], archive=archive.name,
                                  mechanical=mechanical, actuator=parameters, wheel_pd=drive,
                                  controller="frozen feedback" if scenario in ("balance","wheelie") else "fixed command",
                                  eligible=not passive, **detail))
                arrays.append(arr)
                if raw.size:
                    impact[key] = raw
                offset += len(arr)
                done += len(arr)
                count += 1
        if impact:
            np.savez_compressed(path/f"{split}_impact_500Hz.npz",**impact)
        combined = np.concatenate(arrays)
        np.savez_compressed(archive, rows=combined, columns=np.array(COLUMNS))
        signature = sha256(archive.read_bytes()).hexdigest()
        write_json(meta,{"schema_version":2,"seed":split_seed,"requested_minutes":minutes,"override_seed":seed,
                         "sha256":signature,"impact_fields":["time",*["force_"+w for w in WHEELS],
                                                             *["presence_"+w for w in WHEELS],
                                                             *["load_"+w for w in WHEELS],"body_hit"],
                         "episodes":index})
        all_index.extend(index)
        print(f"{label} {split}: {len(index)} episodes, {len(combined)*DT:.1f} s",flush=True)
    with (path/"index.jsonl").open("w",encoding="utf-8") as f:
        for item in all_index:
            f.write(json.dumps(item,ensure_ascii=False)+"\n")
    return path


def load_episodes(path, split, eligible=True):
    archive = path/f"{split}.npz"
    with np.load(archive,allow_pickle=False) as file:
        rows = file["rows"]
        if tuple(file["columns"])!=COLUMNS:
            raise ValueError("Unexpected data column order")
    meta=json.loads((path/f"{split}_episodes.json").read_text(encoding="utf-8"))
    return [(e, rows[e["offset"]:e["offset"]+e["steps"]]) for e in meta["episodes"]
            if e["eligible"] or not eligible]


def dataset_audit(path, output):
    output.mkdir(parents=True,exist_ok=True)
    data, modes = [],Counter()
    all_ids, all_seeds = set(),set()
    for archive in sorted(path.glob("*_episodes.json")):
        split=archive.name.split("_episodes")[0]
        for ep,x in load_episodes(path,split,False):
            assert ep["id"] not in all_ids and ep["seed"] not in all_seeds
            all_ids.add(ep["id"])
            all_seeds.add(ep["seed"])
            assert np.isfinite(x).all() and np.allclose(np.diff(x[:,0]), DT, atol=2e-6)
            assert np.allclose(x[:-1,GROUP_INDEX["wheel_speed_next"]],x[1:,GROUP_INDEX["wheel_speed"]],atol=1e-6)
            assert np.allclose(x[:-1,GROUP_INDEX["wheel_ref"]],x[1:,GROUP_INDEX["reference_pre"]],atol=1e-6)
            contact=x[:,GROUP_INDEX["contact_state"]].astype(bool)
            front=contact[:,:2].all(1)
            rear=contact[:,2:].any(1)
            mode=np.where(x[:,COL["nonwheel_contact"]]>0,4,np.where(contact.all(1),3,
                          np.where(front&~rear,2,np.where(contact.any(1),1,0))))
            modes.update(mode.tolist())
            data.append(dict(id=ep["id"], seed=ep["seed"], split=split, scenario=ep["scenario"], excitation=ep["excitation"],
                             seconds=ep["seconds"], samples=len(x), windows=len(x) if ep["eligible"] else 0,
                             terminated=ep["termination_reason"]!="time_limit", reason=ep["termination_reason"],
                             body_contacts=int(np.sum(mode==4)), nonfinite=int((~np.isfinite(x)).sum()),
                             wheel_lift=int(np.sum(rear[:-1]&~rear[1:])),
                             rear_touch=int(np.sum(~rear[:-1]&rear[1:])),
                             deadzone_fraction=float((abs(x[:,GROUP_INDEX["command"]])<=.06).mean()),
                             near_deadzone_fraction=float(((abs(x[:,GROUP_INDEX["command"]])>=.045)&
                                                           (abs(x[:,GROUP_INDEX["command"]])<=.075)).mean()),
                             torque_saturation=float((abs(x[:,GROUP_INDEX["wheel_torque"]])>=5.999).mean())))
    frame=pd.DataFrame(data)
    frame.to_csv(output/"dataset_index.csv",index=False)
    examples=[]
    seen=set()
    for episode,x in load_episodes(path,"test"):
        scenario=episode["scenario"]
        if scenario in seen:
            continue
        seen.add(scenario)
        example=pd.DataFrame(x,columns=COLUMNS)
        example.insert(0,"control_step",np.arange(len(x)))
        examples.append(example.assign(episode_id=episode["id"],seed=episode["seed"],scenario=scenario,
            model_version=episode["model_version"],actuator_version=episode["actuator_version"],
            termination_reason=episode["termination_reason"],
            terminated=(np.arange(len(x))==len(x)-1)&(episode["termination_reason"]!="time_limit")))
    pd.concat(examples,ignore_index=True).to_csv(output/"representative_50Hz.csv",index=False)
    group=frame.groupby(["split","scenario"],as_index=False).agg(
        episodes=("id","count"), seconds=("seconds","sum"), control_steps=("samples","sum"),
        windows=("windows","sum"), rear_unload_transitions=("wheel_lift","sum"), rear_load_transitions=("rear_touch","sum"),
        failures=("terminated","sum"), nonfinite=("nonfinite","sum"))
    group.to_csv(output/"coverage.csv",index=False)
    core=frame[frame.split.isin(("train","validation","test"))]
    package={"episodes":len(frame),"seconds":float(frame.seconds.sum()),"windows":int(frame.windows.sum()),
             "core_seconds":float(core.seconds.sum()),"core_episodes":len(core),"core_windows":int(core.windows.sum()),
             "train_windows":int(frame[frame.split=="train"].windows.sum()),
             "scenario_shares":(core.groupby("scenario").seconds.sum()/core.seconds.sum()).to_dict(),
             "contact_modes":{str(k):v for k,v in modes.items()},
             "padding":"repeat initial measured/history target and zero prior command; causal per episode",
             "impact_hz":500,"training_sample_hz":50}
    write_json(output/"audit.json",package)
    return package
