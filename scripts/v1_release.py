"""Assemble the v1 distribution from an explicit allowlist and verify model installation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
MODELS = Path("models/release")
MODEL_PACKAGE = "wheelie-robot-rl-models-v1.0.zip"
TREES = ("assets/mjcf", "configs", "src", "models/release", "media/previews",
         "media/figures/final", "results/final", "results/phase13_0/scenes")
BASE = (
    "README.md", "README_CN.md", ".gitignore", ".gitattributes", "CHANGELOG.md",
    "requirements.txt", "environment.yml", "run_phase13_0.py",
    "FINAL_CAPABILITY_MATRIX.md", "FINAL_SYSTEM_ARCHITECTURE.md", "FINAL_POLICY_REGISTRY.json",
    "REPRODUCTION_GUIDE.md", "scripts/v1_release.py", "tests/test_phase13_0.py",
    "media/previews/manifest.json", "scripts/v1_media.py", "scripts/v1_report.py",
    "results/phase12_4_3/figures/horizons.png",
    "docs/INSTALLATION.md", "docs/REPRODUCTION_GUIDE.md", "docs/INTERACTIVE_CONTROL_GUIDE.md",
    "docs/PHASE13_0_CONTROL_AND_REPLAY.md", "docs/POLICY_REGISTRY.md", "docs/SYSTEM_ARCHITECTURE.md",
    "docs/KNOWN_LIMITATIONS.md", "docs/THIRD_PARTY_NOTICES.md",
    "reports/PROJECT_FINAL_RESEARCH_REPORT.md", "reports/FINAL_GITHUB_RELEASE_REPORT.md",
    "reports/Wheelie_Robot_RL_Final_Research_Report_CN.pdf",
    "reports/Wheelie_Robot_RL_Final_Research_Report_CN.docx",
    "results/phase13_0/evaluation.csv", "results/phase13_0/staged_evaluation.csv",
    "results/phase13_0/frozen_mechanics.json", "results/phase13_0/replays/flat_interactive_0/poses.npz",
    "results/phase13_0/replays/flat_interactive_0/trace.csv.gz",
    "results/phase13_0/replays/flat_interactive_0/meta.json",
    "results/phase12_4_2/selected.json", "results/phase12_4_3/transfer/summary.csv",
    "media/videos/final/Final-Interactive-Complete.json",
    "data/external/heavy_metal_acrobatics/DATA_SOURCE.md",
)
SECRET = re.compile(rb"gh[pousr]_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{25,}|"
                    rb"sk-(?:proj-)?[a-zA-Z0-9_-]{30,}|AKIA[A-Z0-9]{16}|"
                    rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_files(root):
    mapping = {}
    for line in (root / MODELS / "checksums.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = MODELS / Path(name).name
        if sha(root / path) != digest:
            raise ValueError(f"Model checksum mismatch: {path}")
        mapping[path] = digest
    return mapping


def archive():
    paths = dict.fromkeys(model_files(ROOT))
    paths.update(dict.fromkeys((MODELS / "checksums.sha256", MODELS / "policy_registry.json",
                               Path("configs/phase13_0/release.json"), Path("results/phase13_0/frozen_mechanics.json"))))
    target = ROOT / "dist" / MODEL_PACKAGE
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as z:
        for path in paths:
            z.write(ROOT / path, path.as_posix())
    with ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError("The model archive has a damaged member")
    print(target.name, sha(target), target.stat().st_size)


def install(source, expected):
    if source.startswith("https://"):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory) / MODEL_PACKAGE
            with urlopen(source, timeout=60) as response, path.open("wb") as f:
                shutil.copyfileobj(response, f)
            return install(str(path), expected)
    archive_path = Path(source)
    if sha(archive_path) != expected.lower():
        raise ValueError("Download SHA-256 mismatch")
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as directory, ZipFile(archive_path) as z:
        staging = Path(directory)
        for info in z.infolist():
            name = Path(info.filename)
            if not name.is_relative_to(MODELS) or len(name.parts) != 3 or name.suffix not in (".zip", ".pt", ".json", ".sha256"):
                continue
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(info))
        model_files(staging)
        shutil.copytree(staging / MODELS, ROOT / MODELS, dirs_exist_ok=True)
    print(f"Installed and verified {len(model_files(ROOT))} model files")


def snapshot(destination):
    destination.mkdir(parents=True, exist_ok=True)
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *TREES], cwd=ROOT)
    names = set(BASE) | {name for name in tracked.decode().split("\0") if name}
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "media/previews").glob("*.gif"))
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "career").glob("*.md"))
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "src/phase13_0").glob("*.py"))
    names.add("media/figures/final/GUI-v1.png")
    report = ROOT / "reports/PROJECT_FINAL_RESEARCH_REPORT.md"
    names.update(re.findall(r"\]\(\.\./(results/[^)]+\.png)\)", report.read_text(encoding="utf-8")))
    interactive = ROOT / "media/videos/final/Final-Interactive-Complete.json"
    if interactive.is_file():
        entry = json.loads(interactive.read_text(encoding="utf-8"))
        evidence = Path(entry["source"])
        if not evidence.is_relative_to("results/phase13_0/studio_sessions") or ".." in evidence.parts:
            raise ValueError("Interactive evidence is outside the session directory")
        if not entry["passed"] or sha(ROOT / evidence / "trace.csv.gz") != entry["trace_sha256"]:
            raise ValueError("Interactive evidence checksum mismatch")
        names.update((evidence / n).as_posix() for n in ("trace.csv.gz", "poses.npz", "transitions.json",
                                                        "commands.json", "contacts.csv.gz", "meta.json"))
    extra = ROOT / "configs/release/runtime_files.txt"
    if extra.exists():
        names.add(extra.relative_to(ROOT).as_posix())
        names.update(extra.read_text(encoding="utf-8").splitlines())
    records = []
    for name in sorted(names):
        src = ROOT / name
        if not src.is_file():
            continue
        if src.stat().st_size >= 100 * 1024**2:
            raise ValueError(f"Git file limit exceeded: {name}")
        if SECRET.search(src.read_bytes()):
            raise ValueError(f"Credential pattern in {name}")
        dst = destination / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        records.append({"path": name, "bytes": src.stat().st_size, "sha256": sha(src)})
    marker = destination / "configs/release/snapshot.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"files": records, "training_steps": 0}, indent=2) + "\n", encoding="utf-8")
    print(len(records), sum(r["bytes"] for r in records), destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("archive")
    actions.add_parser("verify")
    snap = actions.add_parser("snapshot")
    snap.add_argument("destination", type=Path)
    get = actions.add_parser("install")
    get.add_argument("source")
    get.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "archive":
        archive()
    elif args.action == "verify":
        print(f"Verified {len(model_files(ROOT))} model files")
    elif args.action == "snapshot":
        snapshot(args.destination.resolve())
    else:
        install(args.source, args.sha256)


if __name__ == "__main__":
    main()
