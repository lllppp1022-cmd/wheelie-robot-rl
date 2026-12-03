"""Phase runners separate training from frozen evaluation and artifact rebuilds."""
def run(stage,a,execute):
    if stage in ("reproduce-low-speed","braking-feasibility","actuator-low-signal","deadzone-ablation","velocity-estimation"):
        from . import audit
        return {"reproduce-low-speed":audit.history,"braking-feasibility":audit.feasibility,
                "actuator-low-signal":audit.low_signal,"deadzone-ablation":audit.interventions,
                "velocity-estimation":audit.velocity}[stage](execute)
    if stage=="zero-actuator-audit":
        from .audit import interventions
        return interventions(execute,include_new=True)
    if stage=="finalize-data":
        from .ledger import finish
        from .measured import actuator_stats,dynamic_sensor
        finish()
        actuator_stats()
        return dynamic_sensor()
    if stage in ("reward-pilot","braking-curriculum","observation-reward-ablation","train-true","train-v1","train-v2","train-oracle","quick","zero-margin-pilot"):
        from .training import study
        return study(stage,a,execute)
    if stage in ("transfer","full-task","braking-analysis","disturbance","spatial"):
        from .study import study
        return study(stage,a,execute)
    from .delivery import deliver
    return deliver(stage,a)
