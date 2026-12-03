import numpy as np
import pytest
import torch
from src.phase13_0.runtime import PolicyAdapter,Runtime,sides,wrap
from src.phase13_0.evaluation import command
from src.phase13_0.policy_registry import MODELS,network

@pytest.fixture(scope="module",autouse=True)
def torch_threads():
    torch.set_num_threads(1)

@pytest.mark.parametrize("name,obs,act",[("Z-Star",32,1),("V-Plus",34,1),("SP-Terrain",35,1),("Turn-Mirrored",47,2),("SL-P5",59,2)])
def test_checkpoint_schema(name,obs,act):
    spec=network(MODELS/(name+".zip"))
    assert (spec["observation_dimension"],spec["action_dimension"])==(obs,act)

def test_mapping():
    assert sides([.3,0]).tolist()==pytest.approx([.3]*4)
    assert sides([.8,.5]).tolist()==pytest.approx([.3/1.3,1.,.3/1.3,1.])
    assert wrap(np.pi+.1)==pytest.approx(-np.pi+.1)

def test_rejections_and_pause():
    r=Runtime(record=False)
    assert r.submit("forward","keyboard").command_status=="REJECTED"
    assert r.submit("swing","keyboard").command_status=="ACCEPTED"
    r.tick()
    assert r.submit("left45","gui").command_status=="REJECTED"
    assert r.submit("left","gui").command_status=="WAITING_FOR_HANDOVER"
    time=r.time
    r.paused=True;r.tick()
    assert r.time==time

def test_live_handover_and_substep_record():
    r=Runtime(record=False)
    assert command(r,"swing")
    assert command(r,"forward")
    assert command(r,"brake")
    assert command(r,"reverse")
    assert command(r,"landing")
    assert r.state=="FOUR_WHEEL_STOP"
    assert r.substeps
    time=np.array(r.substeps)[:,0]
    assert np.max(np.diff(time))==pytest.approx(.002,abs=1.e-9)
    assert r.time>5.
    assert all(row["before"]==row["after"] for row in r.events)
    assert len(set(c.command_id for c in r.commands))==len(r.commands)

def test_new_episode_is_not_a_continuous_handover():
    old=Runtime(record=False)
    old.submit("swing");old.tick()
    t=old.time
    new=Runtime("Ramp 3°",record=False)
    assert old.session_id!=new.session_id and t>new.time
    assert old.robot is not new.robot
    assert old.time==t


def tick_for(runtime,seconds):
    for _ in range(round(seconds/.02)):
        runtime.tick()


def test_live_ground_drive_and_swing_again_without_reset():
    r=Runtime(live_driving=True,record=False)
    initial_session=r.session_id
    original_robot=r.robot
    r.set_manual(1,0)
    tick_for(r,.2)
    assert r.latest["actual_velocity"]>.10
    tick_for(r,.6)
    r.set_manual(-1,0)
    tick_for(r,1.)
    assert r.latest["actual_velocity"]<-.30
    r.set_manual(1,1)
    tick_for(r,2.)
    assert np.degrees(r.yaw)>25.
    before=r.time
    assert command(r,"swing")
    assert r.time-before<6.
    assert command(r,"landing")
    assert r.state=="FOUR_WHEEL_STOP"
    landing_time=r.time
    assert command(r,"swing")
    assert r.state=="BALANCE"
    assert r.time>landing_time
    assert r.session_id==initial_session and r.robot is original_robot
    assert all(e["before"]==e["after"] for e in r.events)


def test_live_steering_changes_direction_without_stopping_between_turns():
    r=Runtime(live_driving=True,record=False)
    assert command(r,"swing")
    assert r.time<5.
    r.set_manual(1,1)
    tick_for(r,3.)
    left=r.yaw
    assert np.degrees(left)>10.
    assert r.state=="MANUAL_STEER"
    r.set_manual(1,-1)
    tick_for(r,3.)
    assert np.degrees(wrap(r.yaw-left))<-10.
    assert r.state=="MANUAL_STEER"
    assert r.latest["actual_velocity"]>.10
    r.set_manual(0,0)
    r.tick()
    assert r.state=="BALANCE"
    assert r.target==0.
