"""Verify file coverage and trace indices for completed Phase 12.4.4 runs."""
from .common import *
from .evaluation import LOG
from .study import jobs


def study_verification():
    df=pd.read_csv(OUT/"transfer/summary.csv",dtype={"domain":str})
    uses=df[df.group.isin(["LZ1","LZ2","TZ","Z0","Z6"])&df.condition.eq("nominal")]
    assert len(uses)==45
    expected={"A":60,"B":120,"C":90}
    assert all(row.trials==expected[row.task] for row in uses.itertuples())
    run_settings=[]
    for g in ("LZ1","LZ2","TZ"):
        for seed in SEEDS:
            be=load_config(MODELS/g/str(seed)/"run.json")
            assert be["steps"]==262144 and be["initial_actor"]==digest(actor_path("Z0",seed))
            limits=spec()["curriculum"]["probabilities"]
            assert be["curriculum_tally"]["terminal"]>0 and len(limits)==5
            run_settings.append(dict(group=g,seed=seed,steps=be["steps"],sha256=be["validation_best"]))
    for path in (OUT/"transfer/runs").glob("*.npz"):
        with np.load(path) as z:
            d=pd.read_csv(path.with_suffix(".csv"))
            assert len([k for k in z.files if k.startswith("case_")])==len(d)
            if d.task.iloc[0]=="C":
                assert len([k for k in z.files if k.startswith("swing_")])==len(d)
            for r in d.itertuples():
                a=z[f"case_{r.case}"]
                assert len(a)==r.ticks
                if len(a):
                    assert np.isfinite(a).all()
                    np.testing.assert_allclose(np.diff(a[:,0]),.02,rtol=0,atol=5e-6)
                if r.success_60:
                    assert len(a)==3000
    write_json(OUT/"verified.json",dict(registered_rows=len(df),full_cells=len(uses),activity=run_settings))
    print("Formal registry and all recorded trial clocks verified",flush=True)


if __name__=="__main__":
    study_verification()
