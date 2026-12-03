"""Phase-specific spatial heightfields and sealed geometries."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import os
import struct
import xml.etree.ElementTree as ET
import numpy as np
from scipy.ndimage import gaussian_filter
from ..phase12_5a_terrain.geometry import BASE, build, Terrain, scene_path
from .core import OUT

@dataclass(frozen=True)
class Surface:
    kind: str
    magnitude: float
    length: float
    seed: int
    side: int=1
    split: str="development"
    direction: int=1
    start: float=1.15
    finish: float=4.65

    @property
    def key(self):
        return f"{self.kind}_{self.seed}_{self.magnitude:.5f}_{self.length:.4f}_{self.side:+d}"

def development():
    return ([Terrain("T1",seed=12801,angle=a) for a in (-10,-8,-5,5,8,10)]
            +[Terrain(k,seed=12801,height=h,length=l) for k,h,l in product(("T2","T3"),(.02,.03,.05),(.38,.72))]
            +[Surface(k,h,.65,12801,side) for k,h,side in product(("T-A1","T-A2","T-A3","T-A4","T-A5","T-A6"),(.008,.02),(-1,1))])

def reserved():
    rng=np.random.default_rng(128090)
    return [Surface(k,float(rng.uniform(.008,.03)),float(rng.uniform(.53,.87)),128090+i,(-1)**i,"heldout")
            for k,i in product(("T-A1","T-A2","T-A3","T-A4","T-A5","T-A6","longitudinal"),range(6))]

def turn_cases():
    return [{"seed":128900+i,"heading_deg":h,"yaw_rate":float(np.sign(h)*.18)} for i,h in enumerate((-60,-30,-15,15,30,60))]

def elevation(c,x,y):
    s=x-c.start
    taper=np.sin(np.pi*np.clip(s/3.5,0,1))**2
    window=np.sin(np.pi*np.clip((s-.25)/c.length,0,1))**2
    side=(1+np.tanh(c.side*y/.07))*.5
    if c.kind=="T-A1":return c.magnitude*side*window
    if c.kind=="T-A2":return c.magnitude*taper*np.sin(2*np.pi*s/c.length+np.pi*side)
    if c.kind=="T-A3":return c.magnitude*taper*np.clip(c.side*y/.25,-1,1)
    if c.kind=="T-A4":
        noise=gaussian_filter(np.random.default_rng(c.seed).normal(size=x.shape),(1.4,3.2))
        return c.magnitude*taper*noise/max(abs(noise).max(),1e-9)
    if c.kind=="T-A5":return np.zeros_like(x)
    if c.kind=="course":
        from ..phase12_7.course import elevation as historical
        return historical(x)
    if c.kind=="longitudinal":
        ramp=lambda a,w:(1-np.cos(np.pi*np.clip((s-a)/w,0,1)))*.5
        z=(.72*2/np.pi*np.tan(np.radians(5)))*(ramp(0,.72)-ramp(2.47,.72))
        z+=c.magnitude*.48*np.sin(2*np.pi*(s-.75)/c.length)*np.sin(np.pi*np.clip((s-.75)/1.10,0,1))**2
        return z+c.magnitude*np.sin(np.pi*np.clip((s-1.89)/.45,0,1))**2
    return c.magnitude*(side*window+taper*np.sin(2*np.pi*s/c.length+np.pi*side)*.5)

def model(c,layout="3d",*,stopping_zone=False):
    if c is None:return BASE[layout]
    if isinstance(c,Terrain):
        p=scene_path(c,layout,OUT/"scenes")
        return p if p.exists() else build(c,layout,OUT/"scenes")
    p=OUT/"scenes"/c.split/(c.key+("_stop" if stopping_zone else ""))/(layout+".xml")
    if p.exists():return p
    p.parent.mkdir(parents=True,exist_ok=True)
    doc=ET.parse(BASE[layout]); world=doc.find("worldbody")
    if c.kind=="T-A5":
        world.remove(world.find("geom[@name='ground']"))
        side_friction=.40 if c.split=="development" else float(np.clip(.75-13*c.magnitude,.30,.72))
        for i,k in enumerate((-1,1)):
            ET.SubElement(world,"geom",name="ground" if i==0 else "ground_other",type="box",pos=f"2 {k} -.10",
                size="8 1 .10",material="floor",contype="1",conaffinity="2",priority="1",
                friction=f"{side_friction if k==c.side else .90} .004 .0002")
    else:
        x0,x1=(c.start-.2,c.finish+.1) if stopping_zone else (-6.,10.)
        x,y=np.meshgrid(np.linspace(x0,x1,round((x1-x0)*40)+1),np.linspace(-2,2,81))
        z=elevation(c,x,y)
        path=p.parent/"elevation.bin"
        path.write_bytes(struct.pack("<ii",*z.shape)+(z-z.min()).astype("<f4").tobytes())
        ET.SubElement(doc.find("asset"),"hfield",name="surface",file=path.name,size=f"{(x1-x0)/2} 2 {z.max()-z.min()} .25")
        ground=world.find("geom[@name='ground']")
        ground.attrib.pop("size",None);ground.set("type","hfield");ground.set("hfield","surface");ground.set("pos",f"{(x0+x1)/2} 0 {z.min()}")
        if stopping_zone:
            for suffix,a,b in (("approach",-6.,x0),("stopping",x1,10.)):
                ET.SubElement(world,"geom",name=f"ground_{suffix}",type="box",
                    size=f"{(b-a)/2} 2 .10",pos=f"{(a+b)/2} 0 -.10",
                    material="floor",contype="1",conaffinity="2")
    tmp=p.with_suffix(f".{os.getpid()}.tmp")
    doc.write(tmp,encoding="utf-8",xml_declaration=True)
    tmp.replace(p)
    return p
