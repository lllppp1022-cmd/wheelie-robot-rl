"""Independent development-only compound terrain and evaluation additions."""
from dataclasses import dataclass
import struct
import xml.etree.ElementTree as ET
import numpy as np
from ..phase12_5a_terrain.geometry import catalog,profile,scene_path
from ..phase12_5ar.common import atomic_csv
from .common import OUT
@dataclass(frozen=True)
class Compound:
    kind:str="compound"
    key:str="dev_wave_bump_ramp"
    direction:int=1
    start:float=1.15
    finish:float=3.75
def compound_path(layout):
    dest=OUT/"scenes"/"compound"/layout/"model.xml"
    if dest.exists():return dest
    dest.parent.mkdir(exist_ok=True,parents=True)
    c=next(t for t in catalog() if t.kind=="T2")
    doc=ET.parse(scene_path(c,layout))
    x,y,_=profile(c)
    z=np.zeros_like(x)
    for start,length,h,waves in ((1.15,.85,.005,2),(2.2,.42,.012,1),(2.95,.8,.019,1)):
        part=np.clip((x-start)/length,0,1)
        z+=h*np.sin(np.pi*waves*part)**2
    zz=np.repeat(z[None,:],len(y),axis=0)
    (dest.parent/"elevation.bin").write_bytes(struct.pack("<ii",*zz.shape)+zz.astype("<f4").tobytes())
    hf=doc.find("./asset/hfield");v=hf.get("size").split();v[2]=str(float(z.max()));hf.set("size"," ".join(v))
    gr=doc.find("./worldbody/geom[@name='ground']");coords=gr.get("pos").split();coords[2]="0";gr.set("pos"," ".join(coords))
    doc.write(dest,encoding="utf8",xml_declaration=True)
    return dest

def additional():
    from .system import run
    from .experiments import trial
    from .stages import save,scenes
    c=next(t for t in catalog() if t.kind=="T1" and t.angle>0)
    records=[trial("V-Plus",case=c,v=.2,g=.2,ticks=1700,save="uphill")]
    records.append(trial("V-Plus",case=Compound(),v=.2,g=.2,ticks=1700,save="composite"))
    save("terrain_extra",records)
    items=[]
    for terrain in (scenes()[2],Compound()):
        for i in range(3):
            items.append(run(case=terrain,rep=i,save=f"mission_{terrain.kind}" if i==0 else None))
    return save("compound_system",items)
