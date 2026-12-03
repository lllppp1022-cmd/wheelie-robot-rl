# Installation

Use Python 3.11 with Tk 8.6 on a desktop for the control studio.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_phase13_0.py --quick
python run_phase13_0.py --gui
```

The checkout includes the release checkpoints. To restore them from a downloaded attachment, obtain the archive SHA-256 from the release checksums, then run:

```bash
python scripts/v1_release.py install wheelie-robot-rl-models-v1.0.zip --sha256 <archive-sha256>
python scripts/v1_release.py verify
```

The installer also accepts an HTTPS model-archive URL. Files are verified before installation. For private release attachments, download the archive through the signed-in GitHub interface and supply the local path. CPU inference requires no CUDA setup. A working display and OpenGL context are required for GUI and replay.
