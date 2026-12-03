# Reproduction

In a release checkout, run the following commands with the environment described in [Installation](INSTALLATION.md).

```bash
python run_phase13_0.py --quick
python run_phase13_0.py --interactive
python run_phase13_0.py --gui
python run_phase13_0.py --stage release-verify
python run_phase13_0.py --stage test
python run_phase13_0.py --replay
```

Quick and release verification in the distribution check the 18 PPO checkpoints, both actuator files, and a live CPU swing-up and landing. The distribution test stage runs the release suite. The 488-test research suite and full archival verification run in the original research checkout. Simulation results remain in the paired [historical trials](../results/phase13_0/evaluation.csv) and [staged trials](../results/phase13_0/staged_evaluation.csv).
