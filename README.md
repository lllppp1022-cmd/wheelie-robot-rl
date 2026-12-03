# Wheelie Robot RL

**Learning-based Multi-skill Dynamic Control of a Spatial Wheeled Robot in MuJoCo**

A 20 kg synthetic research robot with nonlinear actuator identification, independent PPO skills and event-driven transitions. The studio combines frozen policies with live keyboard and button control. [中文 README](README_CN.md)

| Swing-up | Differential turning |
| --- | --- |
| ![Swing-up](media/previews/swing_up.gif) | ![Differential turning](media/previews/differential_turning.gif) |

## Capabilities

Spatial dynamics, history-conditioned actuators, autonomous swing-up and capture, two-wheel balance, signed travel, differential steering, registered terrain traversal, brake-to-landing coordination, real-time telemetry and trajectory replay.

```mermaid
flowchart LR
  UI[Keys, buttons and scripts] --> S[Event-driven scheduler]
  S --> PPO[Frozen PPO skills]
  S --> M[Manual wheel-speed and steering feedback]
  PPO --> A[Four actuator histories and wheel PD]
  M --> A
  A --> P[Spatial MuJoCo]
  P --> O[Observation histories]
  O --> PPO
  P --> L[Telemetry and replay]
```

![Live control studio](media/figures/final/GUI-v1.png)

## Start

```bash
python -m pip install -r requirements.txt
python run_phase13_0.py --quick
python run_phase13_0.py --gui
```

Use Python 3.11 and Tk 8.6. CPU inference and the packaged models suffice. Hold WASD to drive. U swings up and L lands after braking. The 30° buttons execute the evaluated fixed turns. [Installation](docs/INSTALLATION.md) · [Controls](docs/INTERACTIVE_CONTROL_GUIDE.md) · [Reproduction](docs/REPRODUCTION_GUIDE.md)

## Measured results

| Frozen Phase 13.0 protocol | Strict success |
| --- | ---: |
| Flat integrated missions | 20/20 |
| Asymmetric terrain | 19/20 |
| Fixed ±30° turns | 20/20 combined |
| Staged turn and traversal | 12/20 |
| Active landing after braking | 20/20 |

The historical release evaluation covers 190 trials. The v1 research checkout passed 488 tests. The lightweight distribution has 11 release tests. Additional v1 PPO training was 0 steps.

Phase 12.4.3 independently measured a reduction in 2 s actuator rollout RMSE from 1.691 to 0.754 rad/s. Its historical V2 swing-up combination on True Synthetic achieved 90/90 functional and 88/90 strict.

[Trials and capability matrix](FINAL_CAPABILITY_MATRIX.md) · [Research report PDF](reports/Wheelie_Robot_RL_Final_Research_Report_CN.pdf) · [Model checksums](models/release/checksums.sha256) · [Preview index](media/previews/manifest.json)

## Limits

Wide-range speed tracking, turns beyond 30°, and full-system learned-actuator transfer remain experimental. Direct turning at an obstacle and the joint low-impact landing target passed 0/20 each. The 20 kg model is a synthetic simulation platform. Physical hardware deployment has not been performed. [Protocol limitations](docs/KNOWN_LIMITATIONS.md)

## References

Lorentz et al., *Heavy metal acrobatics: Learning dynamic control for skid-steer loaders*, Science Robotics. [Article DOI](https://doi.org/10.1126/scirobotics.aef0894) · [Dryad dataset](https://doi.org/10.5061/dryad.d7wm37qhh)

Distribution assets are available under [GitHub Releases](https://github.com/lllppp1022-cmd/wheelie-robot-rl/releases).
