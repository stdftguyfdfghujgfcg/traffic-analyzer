"""Saved intersections ("site profiles").

Each intersection keeps its road lines (gates), the analysis settings that
suit it, and the list of videos analyzed there, so later videos from the same
camera reuse everything, and all of them land in one spreadsheet:
"<Intersection> - all videos.xlsx".

Stored in site_profiles/<name>/ next to this file:
  profile.json   settings, the video size the gates were drawn on, the
                 per-video data files, and where the shared workbook is
  gates.json     the road lines (+ movements table), same format as
                 <video>_gates.json

Command line (used by analyze_traffic.sh):
  python site_profiles.py list
  python site_profiles.py gates NAME VIDEO      prints a gates file for VIDEO
  python site_profiles.py add NAME DATA_JSON OUTPUT_DIR
                                                adds a video's results and
                                                rebuilds the intersection workbook
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SITES_DIR = SCRIPT_DIR / "site_profiles"


def safe_name(name: str) -> str:
    return re.sub(r"[^\w .&()+-]", "_", name).strip() or "Intersection"


def site_dir(name: str) -> Path:
    return SITES_DIR / safe_name(name)


def list_sites() -> list[str]:
    if not SITES_DIR.is_dir():
        return []
    names = []
    for p in sorted(SITES_DIR.iterdir()):
        try:
            names.append(json.loads((p / "profile.json").read_text(encoding="utf-8"))["name"])
        except (OSError, ValueError, KeyError):
            continue
    return names


def load_site(name: str) -> dict | None:
    try:
        return json.loads((site_dir(name) / "profile.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_site(profile: dict) -> None:
    d = site_dir(profile["name"])
    d.mkdir(parents=True, exist_ok=True)
    profile["updated"] = datetime.now().isoformat(timespec="seconds")
    tmp = d / "profile.json.tmp"
    tmp.write_text(json.dumps(profile, indent=1), encoding="utf-8")
    tmp.replace(d / "profile.json")


def new_site(name: str, settings: dict, gates_source: Path | None, video_size: tuple[int, int] | None) -> dict:
    profile = load_site(name) or {"name": name, "data_files": [], "workbook": None}
    profile["name"] = name
    profile["settings"] = settings
    d = site_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    if gates_source is not None and Path(gates_source).exists() and Path(gates_source).resolve() != gates_path(name).resolve():
        gates_path(name).write_text(Path(gates_source).read_text(encoding="utf-8"), encoding="utf-8")
        if video_size:
            profile["video_size"] = list(video_size)
    save_site(profile)
    return profile


def delete_site(name: str) -> None:
    """Moves the profile folder into site_profiles/_deleted (nothing is lost)."""
    d = site_dir(name)
    if not d.exists():
        return
    trash = SITES_DIR / "_deleted"
    trash.mkdir(parents=True, exist_ok=True)
    d.rename(trash / f"{d.name} {datetime.now().strftime('%Y-%m-%d %H-%M-%S')}")


def gates_path(name: str) -> Path:
    return site_dir(name) / "gates.json"


def set_gates_video_size(name: str, size: tuple[int, int]) -> None:
    profile = load_site(name)
    if profile is not None:
        profile["video_size"] = list(size)
        save_site(profile)


def gates_for_video(name: str, video_size: tuple[int, int] | None) -> Path | None:
    """The intersection's gates file, rescaled when this video's resolution
    differs from the one the gates were drawn on (same camera, e.g. 4K and
    1080p copies). None if the intersection has no gates yet."""
    src = gates_path(name)
    if not src.exists():
        return None
    profile = load_site(name) or {}
    drawn = profile.get("video_size")
    if not drawn or not video_size or (int(drawn[0]), int(drawn[1])) == (int(video_size[0]), int(video_size[1])):
        return src
    sx, sy = video_size[0] / drawn[0], video_size[1] / drawn[1]
    data = json.loads(src.read_text(encoding="utf-8"))
    for g in data.get("gates", []):
        g["x1"], g["x2"] = g["x1"] * sx, g["x2"] * sx
        g["y1"], g["y2"] = g["y1"] * sy, g["y2"] * sy
    out = site_dir(name) / f"gates_scaled_{video_size[0]}x{video_size[1]}.json"
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out


def workbook_path(name: str, output_dir: Path) -> Path:
    return Path(output_dir) / f"{safe_name(name)} - all videos.xlsx"


def add_video(name: str, data_file: Path, output_dir: Path) -> tuple[Path, list[str]]:
    """Record a video's results under this intersection and rebuild its
    workbook. Returns (workbook path, warnings)."""
    import report_extras

    profile = load_site(name)
    if profile is None:
        raise ValueError(f"No saved intersection called '{name}'")
    data_file = str(Path(data_file).resolve())
    files = [f for f in profile.get("data_files", []) if f != data_file]
    files.append(data_file)
    existing = [f for f in files if Path(f).exists()]
    warnings = [f"{Path(f).name} is missing (moved or deleted); left out." for f in files if f not in existing]
    profile["data_files"] = existing
    out = Path(profile["workbook"]) if profile.get("workbook") else workbook_path(name, output_dir)
    profile["workbook"] = str(out)
    save_site(profile)
    warnings += report_extras.combine(existing, out, name)
    return out, warnings


def rebuild(name: str) -> tuple[Path | None, list[str]]:
    profile = load_site(name)
    if not profile or not profile.get("workbook"):
        return None, []
    import report_extras

    existing = [f for f in profile.get("data_files", []) if Path(f).exists()]
    return Path(profile["workbook"]), report_extras.combine(existing, profile["workbook"], name)


def sites_using(data_file: Path) -> list[str]:
    data_file = str(Path(data_file).resolve())
    return [n for n in list_sites() if data_file in (load_site(n) or {}).get("data_files", [])]


def _video_size(video: str) -> tuple[int, int] | None:
    try:
        import cv2

        cap = cv2.VideoCapture(video)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return (w, h) if w and h else None
    except Exception:  # noqa: BLE001
        return None


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("list", "gates", "add"):
        print(__doc__)
        return 1
    if argv[0] == "list":
        for n in list_sites():
            print(n)
        return 0
    if argv[0] == "gates":
        name, video = argv[1], argv[2]
        if load_site(name) is None:
            print(f"No saved intersection called '{name}'", file=sys.stderr)
            return 1
        p = gates_for_video(name, _video_size(video))
        if p:
            print(p)
        return 0
    name, data_file, out_dir = argv[1], argv[2], argv[3]
    out, warnings = add_video(name, Path(data_file), Path(out_dir))
    for w in warnings:
        print(w)
    print(f"Updated intersection workbook: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
