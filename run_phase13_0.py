"""Launch or reproduce the frozen-policy Wheelie Robot RL release candidate."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback

STAGES=["freeze","policy-inventory","policy-selection","runtime","handover-validation","interactive","gui","full-system",
        "evaluation","known-approach","regression","render","historical-summary","word-report","readme","career-materials","test","release-verify","archives"]
FULL=["freeze","policy-inventory","policy-selection","runtime","evaluation","known-approach","regression","gui-smoke",
      "render","test","historical-summary","readme","career-materials","word-report","release-verify","archives"]

def execute(stage,args):
    from src.phase13_0.policy_registry import ROOT,OUT,freeze,inventory
    from src.phase13_0 import evaluation,release
    portable=(ROOT/"configs/release/snapshot.json").is_file()
    if stage=="freeze":return freeze()
    if stage=="policy-inventory":return inventory()
    if stage=="policy-selection":return evaluation.choose()
    if stage in ("quick","runtime"):return release.quick()
    if stage=="handover-validation":return evaluation.evaluation(smoke=True)
    if stage in ("full-system","evaluation"):return evaluation.evaluation()
    if stage in ("gui","interactive"):
        from src.phase13_0.studio import launch
        return launch(stage=="interactive")
    if stage=="gui-smoke":
        from src.phase13_0.studio_demo import demo
        return demo()
    if stage=="known-approach":
        from src.phase13_0.extensions import known_approach
        return known_approach()
    if stage=="regression":
        from src.phase13_0.extensions import compare_landing_and_sp8
        evaluation.regressions()
        return compare_landing_and_sp8()
    if stage=="test":
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/"tests.txt").open("w",encoding="utf8") as dest:
            suite=["tests/test_phase13_0.py"] if portable else []
            subprocess.run([sys.executable,"-m","pytest","-q",*suite],cwd=ROOT,stdout=dest,stderr=subprocess.STDOUT,check=True)
        return
    if stage=="render":
        from src.phase13_0.media import render
        return render()
    if stage=="release-verify":
        if portable:return release.quick()
        return release.verify()
    if stage=="archives":return release.archives()
    from src.phase13_0 import delivery,career
    exe=args.word_python or sys.executable
    if stage=="historical-summary":return delivery.summarize()
    if stage=="readme":return delivery.release_docs()
    if stage=="career-materials":
        career.generate()
        subprocess.run([exe,"-m","src.phase13_0.word",str(OUT/"career_word_source.json"),str(career.FOLDER/(career.DOC+".docx"))],cwd=ROOT,check=True)
        return
    if stage=="word-report":
        delivery.report_data()
        subprocess.run([exe,"-m","src.phase13_0.word",str(OUT/"word_source.json"),str(delivery.REPORTS/(delivery.DOC+".docx"))],cwd=ROOT,check=True)
        return
    raise ValueError(stage)

def main():
    from src.phase13_0.policy_registry import ROOT,OUT,read,write_json
    p=argparse.ArgumentParser(description=__doc__)
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument("--quick",action="store_true")
    a.add_argument("--full",action="store_true")
    a.add_argument("--gui",action="store_true")
    a.add_argument("--interactive",action="store_true")
    a.add_argument("--replay",nargs="?",const="")
    a.add_argument("--stage",choices=[*STAGES,"gui-smoke"])
    p.add_argument("--word-python")
    p.add_argument("--skip-completed",action="store_true")
    args=p.parse_args()
    os.chdir(ROOT)
    if args.replay is not None:
        from src.phase13_0.replay import play
        return play(args.replay or None)
    stages=FULL if args.full else [args.stage or ("quick" if args.quick else "gui" if args.gui else "interactive")]
    errors=[]
    for s in stages:
        stamp=OUT/"status"/(s+".json")
        if args.skip_completed and stamp.exists() and read(stamp).get("complete"):continue
        try:
            execute(s,args)
            write_json(stamp,dict(stage=s,complete=True))
        except Exception:
            traceback.print_exc()
            errors.append(s)
    if errors:raise SystemExit("Failed: "+", ".join(errors))
if __name__=="__main__":main()
