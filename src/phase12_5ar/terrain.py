"""Read-only audit of historical development terrain and a longitudinal extrusion."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path
import struct
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pandas as pd
import torch

from ..model import WHEELS
from ..phase12_5a_terrain import evaluation as historical
from ..phase12_5a_terrain.geometry import Terrain, actual_height, build as build_original, profile
from .common import OUT, TERRAIN, atomic_csv, report

BASE=OUT/"terrain_diagnostics"


def scene(case,layout,variant):
    dest=BASE/"scenes"/variant/layout
    path=build_original(case,layout,directory=dest)
    if variant=="original" or case.kind!="T5":
        return path
    tree=ET.parse(path)
    x,y,z=profile(case)
    centre=z[np.argmin(abs(y))]
    extruded=np.repeat(centre[None,:], 3, axis=0)
    wave_file=path.parent/"elevation.bin"
    wave_file.write_bytes(struct.pack("<ii",*extruded.shape)+extruded.astype("<f4").tobytes())
    entry=tree.find("./asset/hfield")
    dims=list(map(float,entry.get("size").split()))
    dims[2]=float(np.ptp(extruded))
    entry.set("size"," ".join(map(str,dims)))
    floor=tree.find("./worldbody/geom[@name='ground']")
    where=list(map(float,floor.get("pos").split()))
    where[2]=float(extruded.min())
    floor.set("pos"," ".join(map(str,where)))
    ET.indent(tree)
    tree.write(path,encoding="utf8",xml_declaration=True)
    return path


def contact_metrics(robot):
    d,m=robot.data,robot.model
    buckets=[[] for _ in WHEELS]
    contact_force=np.zeros(6)
    chassis=False
    depth=0.
    largest_force=0.
    largest_tangent=0.
    contact_geoms=0
    normal_z=[]
    for i in range(d.ncon):
        contact=d.contact[i]
        g1,g2=contact.geom
        if g1 in robot.surfaces:
            geom,sign=g2,1.
        elif g2 in robot.surfaces:
            geom,sign=g1,-1.
        else:
            continue
        if contact.efc_address<0:
            continue
        mj.mj_contactForce(m,d,i,contact_force)
        force=max(0.,float(contact_force[0]))
        depth=min(depth,float(contact.dist))
        largest_force=max(largest_force,force)
        largest_tangent=max(largest_tangent,float(np.linalg.norm(contact_force[1:3])))
        contact_geoms+=1
        if geom not in robot.tire_index:
            chassis|=force>1. or contact.dist<0.
            continue
        wheel=robot.tire_index[geom]
        normal=sign*contact.frame.reshape(3,3)[0]
        normal_z.append(normal[2])
        axis=np.array([1.,0.,0.])-normal[0]*normal
        axis/=max(np.linalg.norm(axis),1e-12)
        if force>.5:
            body=m.body(f"wheel_{WHEELS[wheel]}").id
            velocity=robot.velocity(f"wheel_{WHEELS[wheel]}")
            delta=contact.pos-d.xipos[body]
            rotational=np.cross(velocity[:3],delta)
            point=velocity[3:]+rotational
            slip=float(point@axis)
            centre=float(velocity[3:]@axis)
            rolling=-float(rotational@axis)
            ratio=slip/max(abs(centre),abs(rolling),.05)
            buckets[wheel].append((force,slip,ratio,centre,rolling))
    row=dict(body_contact_present=chassis,contact_depth_m=depth,contact_force_peak_N=largest_force,
             contact_tangent_peak_N=largest_tangent,contact_points=contact_geoms,
             solver_iterations=int(np.max(d.solver_niter)),
             normal_z_min=float(min(normal_z)) if normal_z else np.nan)
    for i,(wheel,items) in enumerate(zip(WHEELS,buckets)):
        centre=d.geom_xpos[robot.tires[i],:2]
        row[f"ground_{wheel}"]=actual_height(m,d,*centre)
        row[f"touch_{wheel}"]=bool(items)
        if items:
            arr=np.asarray(items)
            peak=arr[abs(arr[:,1]).argmax()]
            row[f"slip_m_s_{wheel}"]=float(peak[1])
            row[f"slip_ratio_{wheel}"]=float(peak[2])
            row[f"rolling_opposed_{wheel}"]=bool(peak[3]*peak[4]<0. and max(abs(peak[3]),abs(peak[4]))>=.05)
            row[f"floor_limited_{wheel}"]=bool(max(abs(peak[3]),abs(peak[4]))<.05)
            row[f"force_{wheel}"]=float(arr[:,0].sum())
        else:
            row.update({f"slip_m_s_{wheel}":np.nan,f"slip_ratio_{wheel}":np.nan,
                        f"rolling_opposed_{wheel}":False,f"floor_limited_{wheel}":False,f"force_{wheel}":0.})
    gaps=robot.clearances()[0]
    row["rear_local_clearance"]=float(min(gaps[2:]))
    row["front_contact_valid"]=all(row[f"force_{n}"]>=1. for n in ("fl","fr"))
    row["rear_contact_present"]=any(row[f"force_{n}"]>=1. for n in ("rl","rr"))
    row["strict_new"]=bool(row["front_contact_valid"] and not row["rear_contact_present"] and
                           not chassis and row["rear_local_clearance"]>=.006)
    row["laterally_uneven_front_m"]=abs(row["ground_fl"]-row["ground_fr"])
    return row


def audit_row(robot,goal,name,status,phase):
    old=ROW(robot,goal,name,status,phase)
    old["old_slip_peak"]=old["max_slip"]
    old["old_strict"]=old["strict_two_wheel"]
    return old|contact_metrics(robot)


ROW=historical.terrain_row


def paired_job(item):
    case,layout,variant,skip=item
    torch.set_num_threads(1)
    base=BASE/"runs"/f"{case.kind}_{case.seed}_{case.height:.3f}_{case.length:.3f}_{case.angle:+.1f}_{layout}_{variant}".replace(".","p")
    csv=base.with_suffix(".summary.csv")
    if skip and csv.exists() and base.with_suffix(".csv.gz").exists():
        return pd.read_csv(csv)
    with patch.object(historical,"build",lambda c,l:scene(c,l,variant)),          patch.object(historical,"terrain_row",audit_row):
        trace,_,path=historical.simulate(case,layout,"zero_local",duration=20.)
    window=trace.iloc[1:]
    contact_active=window[[f"touch_{n}" for n in WHEELS]].astype(bool).to_numpy()
    ratio=window[[f"slip_ratio_{w}" for w in WHEELS]].to_numpy()
    slip=window[[f"slip_m_s_{w}" for w in WHEELS]].to_numpy()
    opposed=window[[f"rolling_opposed_{n}" for n in WHEELS]].to_numpy()
    floor=window[[f"floor_limited_{n}" for n in WHEELS]].to_numpy()
    complete=len(window)==1000 and str(trace.failure_reason.iloc[-1])=="time_limit"
    first=window.iloc[0] if len(window) else trace.iloc[0]
    start=trace.iloc[0]
    geometry_error= min(start.contact_depth_m,first.contact_depth_m)
    unsupported_init=bool(start.body_contact_present or first.body_contact_present or geometry_error<-.004)
    data=dict(kind=case.kind,seed=case.seed,height=case.height,length=case.length,angle=case.angle,
              layout=layout,variant=variant,mjcf=str(path),ticks=len(window),reason=trace.failure_reason.iloc[-1],
              completed=complete,strict_old=bool(complete and window.old_strict.all()),
              strict_new=bool(complete and window.strict_new.all()),init_illegal=unsupported_init,
              first_front_N=float(first.front_normal_force),first_rear_N=float(first.rear_normal_force),
              initial_depth_m=float(geometry_error),peak_normal_N=float(trace.contact_force_peak_N.max()),
              peak_tangent_N=float(trace.contact_tangent_peak_N.max()),peak_depth_m=float(trace.contact_depth_m.min()),
              normal_impulse_Ns=.02*float(window.front_normal_force.sum()+window.rear_normal_force.sum()),
              solver_max=int(trace.solver_iterations.max()),old_peak_slip=float(window.old_slip_peak.max()) if len(window) else np.nan,
              peak_slip_m_s=float(np.nanmax(abs(slip))) if contact_active.any() else np.nan,
              peak_new_ratio=float(np.nanmax(abs(ratio))) if contact_active.any() else np.nan,
              ratio_clip_count=0,contacts_used=int(contact_active.sum()),
              ratio_opposed_count=int((opposed&contact_active).sum()),
              ratio_protected_count=int((floor&contact_active).sum()),
              peak_left_right_height_m=float(window.laterally_uneven_front_m.max()) if len(window) else np.nan)
    base.parent.mkdir(parents=True,exist_ok=True)
    trace.to_csv(base.with_suffix(".csv.gz"),index=False,compression={"method":"gzip","mtime":0})
    result=pd.DataFrame([data])
    atomic_csv(result,csv)
    print("terrain",case.kind,layout,variant,case.seed,complete,data["strict_new"],flush=True)
    return result


def run_terrain(workers=2,quick=False,skip=True):
    old=pd.read_csv(TERRAIN/"frozen_rollout/summary.csv",dtype={"domain":str})
    assert set(old.split)=={"development"}
    prior=old[old.kind.eq("T5")]
    if not quick:
        assert len(prior)==90
    historic=prior.groupby("layout").agg(trials=("kind","size"),
        closed=("status",lambda z:(z=="time_limit").sum())).reset_index()
    strict=prior.assign(full_strict=prior.strict_two_wheel & prior.status.eq("time_limit"))
    historic=historic.merge(strict.groupby("layout").full_strict.sum(),on="layout")
    atomic_csv(historic,BASE/"historical_comparison.csv")
    cases_=[]
    selected=old[old.layout.eq("planar")]
    for kind,panel in selected.groupby("kind"):
        if kind=="T5":
            panel=panel.iloc[:3] if quick else panel
        else:
            panel=panel.iloc[:1]
        for _,row in panel.iterrows():
            dict_={field.name:row[field.name] for field in fields(Terrain)}
            dict_.update(seed=int(row.seed),direction=int(row.direction))
            cases_.append(Terrain(**dict_))
    jobs=[(c,layout,variant,skip) for c in cases_ for layout in ("planar","3d")
          for variant in (("original","extruded") if c.kind=="T5" else ("original",))]
    if workers==1:
        rows=[paired_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=list(pool.map(paired_job,jobs,chunksize=1))
    all_=pd.concat(rows,ignore_index=True)
    atomic_csv(all_,BASE/"episodes.csv")
    summary=all_.groupby(["kind","layout","variant"]).agg(trials=("kind","size"),support=("completed","sum"),
         old_strict=("strict_old","sum"),new_strict=("strict_new","sum"),illegal=("init_illegal","sum"),
         old_peak=("old_peak_slip","median"),new_slip_m_s=("peak_slip_m_s","median"),
         new_peak=("peak_new_ratio","median"),normal_N=("peak_normal_N","max")).reset_index()
    atomic_csv(summary,BASE/"summary.csv")
    report("PLANAR_TERRAIN_CONTACT_AUDIT","# 开发地形平面与三维配对审计\n\n"+summary.round(5).to_string(index=False)+
           "\n\n原位置、轮距和高度坐标保留。诊断挤出采用中心行曲线并重新设置真实高度标度。严格支撑只计入积分样本。原场景和全部保留集权重与模型均冻结。")
    report("SLIP_METRIC_AUDIT","# 轮地实际接触点滑移\n\n实际速度使用接触点 v中心 + ω×r，再向地表纵向切线投影。滑移率分母取中心与滚动速度幅值、0.05 m/s 三者最大，无数值裁剪。无载样本为空。两个速度方向相反时，旧定义可接近 2.00。原轨迹判据及新量测并列保留。")
