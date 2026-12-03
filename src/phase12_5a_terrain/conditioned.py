"""Deploy available frozen speed checkpoints only after the main development gate."""
import json
from pathlib import Path

import pandas as pd

from ..phase12_5a.common import MODELS, OUTPUT, digest
from .evaluation import simulate, score
from .geometry import OUT


def deploy_available(args, cases, layouts):
    path = OUTPUT / "pilot_gate.json"
    if args.checkpoint:
        actors = [(Path(args.checkpoint), args.observation_mode, "custom", 2026)]
    elif path.is_file() and json.loads(path.read_text(encoding="utf8"))["advance"]:
        actors = []
        for group in ("GT-True", "GL-V1", "GL-V2"):
            for seed in (42, 73, 2026):
                record = MODELS / group / str(seed) / "run.json"
                if record.is_file():
                    source = json.loads(record.read_text(encoding="utf8"))
                    actors.append((record.parent / "validation_best.zip", source["observation"], source["domain"], seed))
    else:
        return pd.DataFrame()
    distinct = {kind: next((c for c in cases if c.kind == kind and c.difficulty == "basic"), None)
                for kind in ("T0", "T1", "T2", "T3", "T4", "T5", "T6")}
    destination = OUT / "frozen_rollout/runs"
    destination.mkdir(exist_ok=True, parents=True)
    rows = []
    from dataclasses import replace
    for checkpoint, obs, training, seed in actors:
        sha = digest(checkpoint)
        for case in distinct.values():
            if case is None:
                continue
            for layout in layouts:
                for speed in (-.2,-.1,0.,.1,.2):
                    test_case = replace(case, direction=-1) if speed < 0 else case
                    label = f"conditioned_{sha[:10]}_{case.key}_{layout}_{speed:+.2f}_{seed}"
                    archive = destination / f"{label}.csv.gz"
                    ledger = destination / f"{label}.summary.csv"
                    if args.skip_completed and archive.is_file() and ledger.is_file():
                        rows.extend(pd.read_csv(ledger).to_dict("records"))
                        continue
                    traces, _, _ = simulate(test_case, layout, "conditioned", speed, checkpoint=checkpoint,
                                            observation=obs, domain="true", duration=60., swing_seed=seed)
                    entry = score(test_case, layout, "conditioned", traces, "true")
                    entry.update(training_domain=training, checkpoint=str(checkpoint), actor_sha=sha, observation=obs,
                                 target=speed, swing_seed=seed, log=str(archive))
                    traces.to_csv(archive, index=False, compression={"method":"gzip", "mtime":0})
                    pd.DataFrame([entry]).to_csv(ledger,index=False)
                    rows.append(entry)
    return pd.DataFrame(rows)
