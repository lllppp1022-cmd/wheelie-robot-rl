"""Freeze the prior mechanics and validate the synthetic execution path."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from ..design import equilibrium, mass_properties
from ..experiments import write_json
from ..model import ROOT, WHEELS
from ..physics import Robot
from .actuator import CONFIG, TrueSyntheticActuator, deadband
from .simulation import DT, fast_integrate, make_robot, nominal


def baseline(output):
    output.mkdir(parents=True,exist_ok=True)
    p,drive,_=nominal()
    robot=Robot(p,drive,model_path=ROOT/"assets/mjcf/wheelie_robot_planar.xml")
    _,com,inertia=mass_properties(robot)
    old=ROOT/"results/phase12_1/experiments"
    load=lambda key:json.loads((old/f"{key}.json").read_text())
    paths=["configs/robot_nominal.yaml","configs/actuator_nominal.yaml","assets/mjcf/wheelie_robot_planar.xml",
           "assets/mjcf/wheelie_robot_3d.xml","assets/mjcf/wheelie_robot_air_fixture.xml","src/physics.py","src/actuators.py"]
    fingerprint={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}
    prior={"front_only_planar_s":load("wheelie_capture")["front_support_longest_s"],
           "front_only_3d_s":load("wheelie_capture_3d")["front_support_longest_s"],
           "fixture_t90_s":load("drive_comparison")["conditions"][0]["positive_t90_s"],
           "ground_t90_s":load("drive_comparison")["conditions"][1]["positive_t90_s"],
           "fixture_ground_rmse":load("drive_comparison")["air_vs_ground_wheel_mean_rmse_rad_s"],
           "passive_impulse":load("landing_2ms")["rear_impulse_40ms_Ns"],
           "zero_command_impulse":load("landing_zero_pd")["rear_impulse_40ms_Ns"]}
    state={"files_sha256":fingerprint,"mass":float(robot.model.body_mass.sum()),"com":com.tolist(),
           "Iyy":float(inertia[1,1]),"wheel_Iyy":float(robot.model.body_inertia[robot.model.body("wheel_fl").id,1]),
           "balance_deg":float(np.degrees(equilibrium(robot))),"previous_results":prior,"wheel_pd":drive,
           "mechanical":p}
    write_json(output/"baseline_freeze.json",state)
    return state


def profile(t):
    if t<.5:return 0.
    if t<2.4:return .32
    if t<3.2:return 0.
    if t<4.7:return -.32
    if t<6.4:return .32
    if t<7.0:return 0.
    if t<9.0:return .35*np.sin(2*np.pi*.75*(t-7))
    if t<10.5:return -.13+.26*(t-9)/1.5
    if t<11.3:return .04
    if t<12.:return .08
    if t<12.7:return 1.
    if t<13.5:return .16*np.sign(np.sin(2*np.pi*5*(t-12.7)))
    return 0.


def validate_actuator(output):
    output.mkdir(parents=True,exist_ok=True)
    synthetic=TrueSyntheticActuator()
    rows=[]
    for k in range(810):
        t=k*DT
        u=profile(t)
        value=synthetic.step(np.full(4,u),np.zeros(4),DT)
        rows.append([t,u,synthetic.delayed[0],synthetic.effective[0],synthetic.z[0],
                     synthetic.target[0],value[0],synthetic.tau[0]])
    frame=pd.DataFrame(rows,columns=["time","command","delayed","effective","valve","target","reference","tau"])
    frame.to_csv(output/"standalone.csv",index=False)
    onset=frame.index[frame.command.ne(0)][0]
    delay=frame.index[frame.delayed.ne(0)][0]-onset
    assert delay==3 and frame.reference.abs().max()<=24+1e-12
    assert abs(frame.reference.iloc[-1])<1e-5
    standalone=dict(delay_steps=int(delay),delay_s=delay*DT,peak_reference=float(frame.reference.abs().max()),
                    final_zero_command=float(frame.reference.iloc[-1]),tau_values=sorted(frame.tau.unique()))
    in_grid=np.linspace(-1,1,1001)
    p=nominal()[2]
    zero=deadband(in_grid,p["deadzone"])
    pd.DataFrame({"command":in_grid,"deadzone_output":zero,
                  "static_reference":p["omega_max"]*np.tanh(p["shape"]*zero)/np.tanh(p["shape"])}).to_csv(
        output/"mapping.csv",index=False)
    for mode in ("ideal","true"):
        for scenario in ("air","ground"):
            actuator=TrueSyntheticActuator() if mode=="true" else None
            r=make_robot(scenario,actuator)
            trace=[]
            for k in range(700):
                u=profile(k*DT)
                r.control(u)
                fast_integrate(r)
                row=r.sample()
                row["delayed_mean"]=float(actuator.delayed.mean()) if actuator else u
                row["valve_mean"]=float(actuator.z.mean()) if actuator else u
                row["effective_mean"]=float(actuator.effective.mean()) if actuator else u
                trace.append(row)
            pd.DataFrame(trace).to_csv(output/f"{mode}_{scenario}.csv",index=False)
    write_json(output/"standalone_summary.json",standalone)
    return standalone
