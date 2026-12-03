def run(stage,a,execute):
    if stage=="validate":
        from .validation import reproduce,stats,benchmark
        from .supplement import full_pass,original_regimes
        reproduce(execute);stats();benchmark()
        full_pass();return original_regimes()
    if stage=="feedback-ablation":
        from .ppo import feedback
        return feedback(a,execute)
    if stage in ("train-ppo-v1","train-ppo-v2","train-ppo-true","domain-randomization"):
        from .ppo import SEEDS,train_one
        groups={"train-ppo-v1":["P1"],"train-ppo-v2":["P2"],"train-ppo-true":["P3"],"domain-randomization":["R01","R11"]}[stage]
        if stage=="domain-randomization" and a.actuator:
            groups=[{"V1":"R01","V2":"R11"}[a.actuator]]
        return execute(train_one,[(g,s,a.timesteps,a.num_envs) for g in groups for s in ([a.seed] if a.seed else SEEDS)])
    if stage in ("dataset-audit","train-actuator-ablation","prediction-evaluation","freeze-v2","closed-loop"):
        from .ident import stage_ident
        return stage_ident(stage,a,execute)
    if stage=="test":
        import subprocess,sys
        from .common import ROOT,OUT,folder
        file=folder(OUT/"jobs")/"pytest.txt"
        with file.open("w",encoding="utf8") as sink:
            subprocess.run([sys.executable,"-m","pytest","-q"],cwd=ROOT,stdout=sink,stderr=subprocess.STDOUT,check=True)
        return
    from .evaluation import study
    return study(stage,a,execute)
