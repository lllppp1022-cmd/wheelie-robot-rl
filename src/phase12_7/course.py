"""Smooth uphill, wave, bump and downhill with fixed physical dimensions."""
from dataclasses import dataclass
from xml.etree import ElementTree as ET
import struct
import numpy as np
from ..phase12_5a_terrain.geometry import catalog,profile,scene_path
from .baseline import OUT

@dataclass(frozen=True)
class Course:
    kind:str="compound"
    key:str="phase127_3deg_wave5mm_bump10mm_downhill"
    direction:int=1
    start:float=1.15
    finish:float=4.65

def elevation(x):
    def transition(left,width):
        u=np.clip((x-left)/width,0.,1.)
        return (1.-np.cos(np.pi*u))*.5
    rise=.7*np.tan(np.radians(3))*2/np.pi
    wave=np.where((x>=1.95)&(x<=2.95),.005*np.sin(2*np.pi*(x-1.95)) *np.sin(np.pi*(x-1.95))**2,0.)
    bump=.01*np.sin(np.pi*np.clip((x-3.10)/.36,0,1))**2
    return rise*(transition(1.15,.7)-transition(3.95,.7))+wave+bump

def course_model(layout):
    path=OUT/"scenes"/"compound"/layout/"model.xml"
    if path.exists():return path
    path.parent.mkdir(parents=True,exist_ok=True)
    c=next(t for t in catalog() if t.kind=="T2")
    doc=ET.parse(scene_path(c,layout))
    x,y,_=profile(c)
    z=elevation(x)
    h=doc.find("./asset/hfield")
    size=h.get("size").split()
    size[2]=str(float(z.max()-z.min()))
    h.set("size"," ".join(size))
    ground=doc.find("./worldbody/geom[@name='ground']")
    pos=ground.get("pos").split()
    pos[2]=str(float(z.min()))
    ground.set("pos"," ".join(pos))
    grid=np.repeat(z[None,:],len(y),axis=0).astype("<f4")
    (path.parent/"elevation.bin").write_bytes(struct.pack("<ii",*grid.shape)+grid.tobytes())
    doc.write(path,encoding="utf8",xml_declaration=True)
    return path
