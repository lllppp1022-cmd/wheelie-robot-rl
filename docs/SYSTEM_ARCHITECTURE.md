# System architecture

Tk processes keyboard and buttons, then sends commands through a queue. The simulation worker owns the live MuJoCo data, policy inference, actuator histories and renderer. A separate replay viewer reconstructs recorded poses without stepping the live robot. See the [runtime and interfaces](../FINAL_SYSTEM_ARCHITECTURE.md).
