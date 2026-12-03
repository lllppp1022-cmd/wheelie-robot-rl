"""Summaries of measured braking, actuator offsets and zero-speed failures."""
from .common import *
from .evaluation import LOG


def actuator_stats():
    d=pd.read_csv(OUT/"actuator_audit/steady_signal.csv")
    results=[]
    for name,q in d[d.id.lt(24)].groupby("domain"):
        commands=q.command.to_numpy()
        values=q.ref_hold.to_numpy()
        valid=(abs(commands)>1e-8)&(abs(commands)<=.06)
        inner=q[np.abs(q.command)<=.06]
        first_away=np.min(abs(commands[abs(values)>0.15]),initial=np.inf)
        results.append(dict(domain=name,lowest_excitation_abs_command_over_015_rad_s=first_away,
              inner_slope=float(commands[valid]@values[valid]/(commands[valid]@commands[valid])),
              inner_peak_rad_s=float(abs(inner.ref_hold).max()),release_signed_bias=float(q.residual.median()),
              release_abs_bias=float(abs(q.residual).median())))
    pd.DataFrame(results).to_csv(OUT/"actuator_audit/small_signal_gains.csv",index=False)
    r=pd.read_csv(OUT/"actuator_interventions/episodes.csv",dtype={"domain":str})
    r.groupby(["group","task","condition"])[["low_60","success_60","v_rms","v_mean","slew","pitch_rms"]].agg(
        {"low_60":"sum","success_60":"sum","v_rms":"median","v_mean":"median","slew":"median","pitch_rms":"median"}).to_csv(
            OUT/"actuator_interventions/causal_diagnostics.csv")


def dynamic_sensor():
    from .evaluation import rms
    p=OUT/"transfer/runs"
    rows=[]
    for name in ("TZ","LZ1","LZ2","Z0"):
        for s in SEEDS:
            with np.load(p/f"{name}_true_{s}_C_test_nominal_planar.npz") as z:
                for key in z.files:
                    if key.startswith("swing_"):
                        target={"rolling_prefix":z[key]}
                    elif key.startswith("case_"):
                        x=z[key]
                        target={"capture_first_2s":x[:100],"tail_last_5s":x[-250:]}
                    else:continue
                    for phase,trace in target.items():
                        if len(trace)<2:continue
                        v=trace[:,1]
                        for k in (11,12,13):
                            est=trace[:,k]
                            shift=np.nan
                            if len(v)>=16 and np.std(v)>.004:
                                indices=np.arange(5,len(v)-5)
                                shifts=list(range(-5,6))
                                shift=min(shifts,key=lambda j:rms(est[indices+j]-v[indices]))*20
                            rows.append(dict(group=name,seed=s,trajectory=key,phase=phase,estimate=LOG[k],rows=len(v),delay_ms=shift,
                                rmse=rms(est-v),bias=float((est-v).mean()),
                                p95=float(np.quantile(abs(est-v),.95)),sign_error=float(((est*v<0)&(abs(v)>.05)).mean())))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"velocity_estimation/formal_trajectory_errors.csv",index=False)
    df.groupby(["phase","estimate"])[["rmse","bias","p95","sign_error","delay_ms"]].median().to_csv(OUT/"velocity_estimation/formal_phase_summary.csv")


if __name__=="__main__":
    actuator_stats()
    dynamic_sensor()
