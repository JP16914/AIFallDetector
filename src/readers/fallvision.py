"""FallVision (CC0). Raw videos only: {scenario}_{type}_{id}[_resized|_anonymized].mp4

The label is the ARCHIVE FOLDER (f_raw_b_1, f_raw_c_2 ... = falls from bed/chair/stand), as the
dataset intends. The type letter in the file name (D/N/M) is NOT fall/non-fall: we checked frames
of D, N and M clips and all show a fall. Folders whose prefix is not in
configs/default.yaml -> labels.fallvision_folder_labels are skipped with a warning, never guessed.
Labels are per clip.
"""
import re
import warnings
from pathlib import Path

from .base import ClipInfo, read_video


# suffixes seen in the wild: _resized, _anonymized, _resized_anonymized; " - Copy" files are skipped
NAME_RE = re.compile(r"^(?P<scn>[A-Za-z])_(?P<typ>[A-Za-z])_(?P<id>\d+)(?P<suffix>(?:_(?:resized|anonymized))*)$")
SCENARIO_RE = re.compile(r"raw_([a-z])_", re.I)
LICENSE = "CC0"


def parse_name(path: Path):
    m = NAME_RE.match(Path(path).stem)
    return m.groupdict() if m else None


def folder_activity(folder: str, rules: dict):
    """'f_raw_b_1' -> 'fall' using the longest matching prefix rule; None if no rule matches."""
    low = folder.lower()
    hits = [k for k in rules if low.startswith(k.lower())]
    return rules[max(hits, key=len)] if hits else None


def discover(raw_root: Path, cfg: dict):
    rules = cfg["labels"]["fallvision_folder_labels"]
    scenarios = cfg["labels"]["fallvision_scenarios"]
    # the same recording can exist as original / _resized / _anonymized: keep one (plain original first)
    best, unknown = {}, set()
    for p in sorted((Path(raw_root) / "fallvision").rglob("*.mp4")):
        n = parse_name(p)
        if n is None:
            continue
        if folder_activity(p.parent.name, rules) is None:
            unknown.add(p.parent.name)
            continue
        penalty = 2 * ("anonymized" in n["suffix"]) + ("resized" in n["suffix"])
        key = (p.parent.name, n["scn"].upper(), n["typ"].upper(), int(n["id"]))
        if key not in best or penalty < best[key][0]:
            best[key] = (penalty, p, n)
    if unknown:
        warnings.warn(f"FallVision: skipped folders with no label rule: {sorted(unknown)}")
    clips = []
    for _, p, n in sorted(best.values(), key=lambda v: str(v[1])):
        batch = p.parent.name
        activity = folder_activity(batch, rules)
        sm = SCENARIO_RE.search(batch)
        scn = (sm.group(1) if sm else n["scn"]).upper()
        clips.append(ClipInfo(
            clip_id=f"fallvision_{batch}_{p.stem}",
            dataset="fallvision",
            raw_path=p,
            activity=activity,
            session=batch,
            fall_origin=scenarios.get(scn, "") if activity == "fall" else "",
            label_source="clip",
            license=LICENSE,
        ))
    return clips


read_frames = read_video
