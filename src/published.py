"""Retrieve official Dryad metadata and inspect archives without invoking publisher code."""
import hashlib
import json
import pickletools
import re
import subprocess
from zipfile import ZipFile

import pandas as pd

from .experiments import write_json
from .model import ROOT

DOI = "10.5061/dryad.d7wm37qhh"
BASE = "https://datadryad.org"
SOURCE = ROOT / "data/external/heavy_metal_acrobatics"
ARXIV = "https://arxiv.org/html/2611.18365v1"
METADATA = SOURCE / "metadata"
FILES = SOURCE / "raw"
DATASET_API = BASE + "/api/v2/datasets/doi%3A10.5061%2Fdryad.d7wm37qhh"

DOCUMENTED = {
    "figure_3.pkl": ("3B/C/E/F", "real and simulated command, pitch, pitch rate, wheel speed; MPC on selected panels",
                     "%; deg; deg/s; rad/s", "C", "four maneuver groups"),
    "figure_4.pkl": ("4A–C", "arm angle, spin, terrain, target and measured wheel-speed traces",
                     "deg; rpm; %; rad/s", "C", "three maneuver groups"),
    "figure_5.pkl": ("5B/C", "paired air/ground and measured/simulated command and speed snippets, plot x/y",
                     "%; rad/s", "C", "two groups; individual trace count unverified"),
    "figure_6.pkl": ("6A/C–H", "histogram bins and weights, reward, curriculum, termination probability",
                     "deg; deg/s; rad/s; dimensionless", "D", "summary panels; no episode IDs documented"),
    "figure_s2.pkl": ("8C/E (Dryad S2)", "left/right command, measured and simulated linear speed and yaw rate",
                      "%; m/s; rad/s", "C", "two groups"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, dest, sha=None, refresh=False):
    if dest.exists() and not refresh and (sha is None or digest(dest.read_bytes()) == sha):
        return {"url": url, "status": "cached", "file": dest.name}
    temp = dest.with_suffix(dest.suffix + ".part")
    result = subprocess.run(["curl", "-fLsS", "--retry", "1", "--retry-delay", "1", "--connect-timeout", "7",
                             "--max-time", "18", "-w", "%{http_code}", "-o", str(temp), url],
                            capture_output=True, text=True, check=False)
    status = result.stdout[-3:]
    if result.returncode == 0 and temp.is_file() and (sha is None or digest(temp.read_bytes()) == sha):
        temp.replace(dest)
    elif result.returncode == 0:
        status = "checksum mismatch"
    return {"url": url, "status": status, "detail": result.stderr.strip(), "file": dest.name}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def download(refresh=False):
    for path in (METADATA, FILES):
        path.mkdir(parents=True, exist_ok=True)
    dataset = METADATA / "dryad.json"
    logs = [fetch(DATASET_API, dataset, refresh=refresh),
            fetch(f"{BASE}/dataset/doi:{DOI}", METADATA / "dryad-doi.html", refresh=refresh)]
    if dataset.exists():
        href = read_json(dataset)["_links"]["stash:version"]["href"]
        listing = METADATA / "dryad_files.json"
        logs.append(fetch(BASE + href + "/files", listing, refresh=refresh))
        if listing.exists():
            for item in read_json(listing)["_embedded"]["stash:files"]:
                target = FILES / item["path"]
                digest_value = item["digest"]
                endpoint = item["_links"]["stash:download"]["href"]
                logs.append(fetch(BASE + endpoint, target, digest_value, refresh=refresh))
                if not target.exists() or digest(target.read_bytes()) != digest_value:
                    file_id = item["_links"]["self"]["href"].rsplit("/", 1)[-1]
                    logs.append(fetch(f"{BASE}/downloads/file_stream/{file_id}", target, digest_value))
    previous = read_json(METADATA / "download_log.json") if (METADATA / "download_log.json").exists() else []
    write_json(METADATA / "download_log.json", previous + [record for record in logs if record not in previous])


def paper():
    METADATA.mkdir(parents=True, exist_ok=True)
    result = fetch(ARXIV, METADATA / "arxiv.html")
    write_json(METADATA / "paper_fetch.json", result)
    if not (METADATA / "arxiv.html").exists():
        raise RuntimeError("Author HTML unavailable. See paper_fetch.json")


def recover_readme(expected):
    landing = METADATA / "dryad-doi.html"
    if not landing.exists():
        return False
    text = landing.read_text(encoding="utf-8")
    for script in re.findall(r'<script type="application/ld\+json">(.+?)</script>', text, flags=re.S):
        schema = json.loads(script)
        for block in schema.get("description", []):
            if block.startswith("# Data from:"):
                raw = block.encode("utf-8")
                target = FILES / "README.md"
                for candidate in (raw, raw+b"\n", raw.rstrip(b"\n"), raw.replace(b"\n", b"\r\n")):
                    if digest(candidate) == expected:
                        if not target.exists():
                            target.write_bytes(candidate)
                        return True
                (METADATA / "README_from_landing_page.md").write_bytes(raw)
    return False


def inventory_row(name, size, kind, reference="", fields="", units="", scope="F", count="", source=""):
    return dict(file_name=name, file_size=size, file_type=kind, figure_reference=reference, data_fields=fields,
                array_shapes="unverified", time_range="unverified", sampling_frequency="unverified",
                units=units, missing_values="unverified", trajectory_count=count, provenance=source, usage_scope=scope)


def audit(out):
    out.mkdir(parents=True, exist_ok=True)
    listing = METADATA / "dryad_files.json"
    rows = []
    verified = {}
    if listing.exists():
        for item in read_json(listing)["_embedded"]["stash:files"]:
            name = item["path"]
            official = item["digest"]
            target = FILES / name
            if name == "README.md" and not target.exists():
                recover_readme(official)
            matched = target.is_file() and digest(target.read_bytes()) == official
            verified[name] = dict(bytes=item["size"], sha256=official, checksum_verified=matched,
                                  api_url=BASE+item["_links"]["stash:download"]["href"])
            source = "locally verified Dryad bytes" if matched else "Dryad version 7 official file listing"
            rows.append(inventory_row(name, item["size"], item["mimeType"], source=source,
                                      scope="C,D,E (container)" if name.endswith(".zip") else "F documentation"))
    archive = FILES / "figures_scripts_and_data.zip"
    archive_ok = verified.get(archive.name, {}).get("checksum_verified", False)
    examined = set()
    if archive_ok:
        with ZipFile(archive) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                name = member.filename.rsplit("/", 1)[-1]
                suffix = name.rsplit(".", 1)[-1]
                fields = DOCUMENTED.get(name, ("", "", "", "E" if suffix in {"py", "sh"} else "F", ""))
                row = inventory_row(member.filename, member.file_size, suffix, *fields,
                                    source="verified ZIP member plus author README")
                if suffix == "pkl" and member.file_size <= 10_000_000:
                    # Opcode inventory only: pickletools parses bytecode without dispatching reducers.
                    try:
                        ops = sorted({op.name for op, _, _ in pickletools.genops(zf.read(member))})
                        row["data_fields"] += " | opcode names: " + ", ".join(ops)
                    except (ValueError, EOFError) as exc:
                        row["data_fields"] += f" | static parse failed: {type(exc).__name__}"
                rows.append(row)
                examined.add(name)
    for name, fields in DOCUMENTED.items():
        if name not in examined:
            rows.append(inventory_row(name, None, "pickle (documented)", *fields, source="author README on Dryad landing page"))
    pd.DataFrame(rows).to_csv(out / "data_inventory.csv", index=False)
    if (METADATA / "dryad-doi.html").exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        counts = [sum(fields[3] == category for fields in DOCUMENTED.values()) for category in ("C","D")]
        fig, ax = plt.subplots(figsize=(7.7,3.3))
        ax.barh(["Figure trace containers (C)", "Training statistics containers (D)"], counts,
                color=["#226792","#b47a2a"])
        ax.set(xlabel="Member names listed in the author README", xlim=(0,5),
               title="Dryad v7 published-data documentation")
        ax.set_xticks(range(6))
        ax.spines[["top","right","left"]].set_visible(False)
        ax.bar_label(ax.containers[0], padding=5)
        fig.text(.09,.025,"DOI 10.5061/dryad.d7wm37qhh  |  Dryad landing-page metadata and author README",
                 fontsize=8,color="#516c83")
        fig.tight_layout(rect=(0,.07,1,.99))
        fig.savefig(out / "data_structure.png", dpi=200)
        plt.close(fig)
    write_json(out / "data_availability.json", dict(
        doi=DOI, dataset_release="2026-10-22", version=7, dryad_version_id=470859,
        license="CC0-1.0", audited_on="2026-11-26", verified_files=verified,
        embedded_author_readme=(METADATA / "README_from_landing_page.md").exists() or (FILES / "README.md").exists(),
        raw_signal_archive_verified=archive_ok, full_107min_verified=False,
        fit_or_retrain_supported=False, numeric_signal_audit_run=False,
        pending=["figure member arrays", "sample clocks", "missing values", "replot", "lag analysis"],
        source_basis="Dryad file API and author README; complete source pickle signals not decoded"
    ))
