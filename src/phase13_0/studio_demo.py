"""Exercise the real keyboard and button paths and capture the live Studio window."""
from pathlib import Path
import ctypes
import sys
import time
import tkinter as tk

import imageio.v2 as imageio
import numpy as np
from PIL import ImageGrab
from .studio import Studio,Settings
from .policy_registry import ROOT,MEDIA,FIGURES,OUT,read,digest,write_json

SEQUENCE=[("U","swing"),("gui","forward"),("space","brake"),("s","reverse"),("space","brake"),("a","turn"),("d","turn"),("gui","landing")]
FINAL_SEQUENCE=[("u","swing"),("b","balance"),("gui","forward"),("gui","left"),
                ("gui","forward"),("gui","right"),("gui","reverse"),("space","brake"),("l","landing")]

def demo(final=False):
    root=tk.Tk()
    root.attributes("-topmost",True)
    studio=Studio(root,Settings(),live_driving=final)
    root.geometry("1280x880+15+15")
    root.update_idletasks()
    root.focus_force()
    studio.viewport.focus_force()
    MEDIA.mkdir(exist_ok=True,parents=True);FIGURES.mkdir(exist_ok=True,parents=True)
    sequence=FINAL_SEQUENCE if final else SEQUENCE
    name="Final-Interactive-Complete" if final else "Final-Video-02"
    video=MEDIA/f"{name}.mp4";tmp=video.with_suffix(".tmp.mp4")
    direct=imageio.get_writer(tmp,fps=25,codec="libx264",macro_block_size=2,quality=8,ffmpeg_params=["-preset","ultrafast","-threads","2"])
    pointer=0;frames=0;submitted=False;saved=False;failed=False
    clock=time.perf_counter();next_frame=clock;previous_pixels=None
    screenshot=FIGURES/("GUI-v1.png" if final else "GUI-live.png")
    def grab():
        if final:
            root.update_idletasks()
            if sys.platform=="win32":
                ctypes.windll.dwmapi.DwmFlush()
        x=root.winfo_rootx();y=root.winfo_rooty()
        w=root.winfo_width()//2*2;h=root.winfo_height()//2*2
        return ImageGrab.grab(bbox=(x,y,x+w,y+h)).resize((1280,880))
    def loop():
        nonlocal pointer,frames,submitted,saved,next_frame,failed,previous_pixels
        now=time.perf_counter()
        frame=studio.latest
        if frame and frame.row:
            if now>=next_frame:
                snap=grab()
                pixels=np.asarray(snap.convert("RGB"))
                wanted=int(frame.row["time"]*25+1e-7)+1
                while frames<wanted:
                    direct.append_data(pixels if frames==wanted-1 or previous_pixels is None else previous_pixels)
                    frames+=1
                previous_pixels=pixels
                next_frame=max(next_frame+.04,now)
                if not saved and frame.row.get("status") in ("TURN_LEFT","TURN_RIGHT"):
                    snap.save(screenshot)
                    saved=True
            if pointer<len(sequence):
                method,k=sequence[pointer]
                if submitted and frame.statuses and frame.statuses[-1][0]==pointer+1:
                    status=frame.statuses[-1][3]
                    if status=="COMPLETED":
                        pointer+=1;submitted=False
                    elif status in ("FAILED","REJECTED"):
                        pointer=len(sequence);failed=True
                if not submitted and pointer<len(sequence):
                    method,k=sequence[pointer]
                    if method=="gui":
                        studio.command_buttons[k].invoke()
                    elif final:
                        studio.viewport.event_generate(f"<KeyPress-{method}>",when="tail")
                        studio.viewport.event_generate(f"<KeyRelease-{method}>",when="tail")
                    elif pointer==0:
                        studio.viewport.focus_force()
                        studio.viewport.event_generate("<KeyPress-u>",when="tail")
                    else:
                        key=tk.Event()
                        key.keysym=method.lower()
                        key.widget=studio.viewport
                        studio.key(key)
                    submitted=True
            if pointer==len(sequence) or now-clock>180:
                last=np.asarray(grab().convert("RGB"))
                final_frames=int(frame.row["time"]*25+1e-7)+(14 if final else 1)
                while frames<final_frames:
                    direct.append_data(last)
                    frames+=1
                if not saved:grab().save(screenshot)
                studio.close()
                return
        elif now-clock>12:
            failed=True
            studio.close();return
        root.after(10,loop)
    def error_stop(kind,error,tb):
        import traceback
        traceback.print_exception(kind,error,tb)
        studio.close()
    root.report_callback_exception=error_stop
    root.after(200,loop)
    try:root.mainloop()
    finally:direct.close()
    if frames==0:raise RuntimeError("No frames from the actual Tk / MuJoCo Studio")
    tmp.replace(video)
    ident=studio.worker.runtime.session_id
    trace=OUT/"studio_sessions"/ident
    commands=read(trace/"commands.json")
    passed=pointer==len(sequence) and not failed and len(commands)==len(sequence) and all(c["command_status"]=="COMPLETED" for c in commands)
    info=dict(video=video.relative_to(ROOT).as_posix(),title="Interactive Control Studio: keyboard and buttons",
              source=trace.relative_to(ROOT).as_posix(),trace_sha256=digest(trace/"trace.csv.gz"),sha256=digest(video),fps=25,frames=frames,
              passed=passed,source_type="live application window capture",
              input_driver="Tk KeyPress/KeyRelease and button invocations" if final else "Tk KeyPress for U; application keyboard handler and actual button invocations for subsequent commands",
              control_seconds=studio.worker.runtime.time,commands=commands,screenshot=screenshot.relative_to(ROOT).as_posix())
    write_json(MEDIA/f"{name}.json",info)
    if not final:write_json(OUT/"studio_smoke.json",info)
    if not passed:raise RuntimeError("Studio interaction did not finish every command")
if __name__=="__main__":demo("--final" in sys.argv[1:])
