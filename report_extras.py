"""Extra reporting for summarize_tracks.py and the GUI.

 - Per-vehicle data file (<summary>_data.json) written next to the
   spreadsheet: every vehicle's class, movement, when it was counted, a short
   outline of its path, and why it was flagged for review (if it was).
 - Review decisions (<summary>_review.json): made in the GUI's "Review
   Flagged" window, applied the next time the summary is built.
 - Extra spreadsheet tabs: "Peak Hour & Charts", "By Vehicle Class" and
   "Flagged for Review".
 - One workbook per intersection, built from the data files of every video
   recorded there (also used for a batch's combined summary).

Frame numbers in these files are OTVision's, which start at 1.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

DATA_VERSION = 1
TURN_SHORT = {"Left turn": "L", "Left": "L", "Straight": "T", "Right turn": "R", "Right": "R", "U-turn": "U"}
TURN_ORDER = ["L", "T", "R", "U"]
TURN_NAMES = {"L": "Left", "T": "Through", "R": "Right", "U": "U-turn"}
HEAVY_CLASSES = {"truck", "bus"}
OTHER_USER_CLASSES = {"person": "pedestrian", "bicycle": "bicycle"}
CLASS_LABELS = {
    "car": "Cars", "truck": "Trucks", "bus": "Buses", "motorcycle": "Motorcycles",
    "bicycle": "Bicycles (approx.)", "pedestrian": "Pedestrians (approx.)",
}


def data_path_for(xlsx_path: str | Path) -> Path:
    p = Path(xlsx_path)
    return p.with_name(p.stem + "_data.json")


def review_path_for(xlsx_path: str | Path) -> Path:
    p = Path(xlsx_path)
    return p.with_name(p.stem + "_review.json")


def _pos(d: dict) -> tuple[float, float]:
    return (d["x"] + d["w"] / 2, d["y"] + d["h"] / 2)


def _path_outline(ds: list[dict], max_points: int = 40) -> list[list[float]]:
    """[frame, x, y, w, h] (top-left box) for up to max_points detections,
    always including the first and last."""
    if len(ds) <= max_points:
        picked = ds
    else:
        step = (len(ds) - 1) / (max_points - 1)
        picked = [ds[round(i * step)] for i in range(max_points)]
    return [[d["frame"], round(d["x"], 1), round(d["y"], 1), round(d["w"], 1), round(d["h"], 1)] for d in picked]


# ---------------------------------------------------------------------------
# Flags (taken before review decisions are applied)
# ---------------------------------------------------------------------------
def snapshot_flags(
    vehicles: dict, entry_exit: dict, departures: dict, uncertain: set, duplicate_of: dict,
    folded_into: dict, entry_inferred_from: dict, kept_by_color: dict, is_through_traffic: dict,
    present_at_start: set | None = None,
) -> dict[str, dict]:
    """Status and reasons to double-check each vehicle, as the automatic
    rules left it."""
    out: dict[str, dict] = {}
    for key in vehicles:
        flags = []
        if key in folded_into:
            status = "folded"
            flags.append(f"Merged into car {folded_into[key]} as part of the same car")
        elif key in duplicate_of:
            status = "duplicate"
            flags.append(f"Treated as a duplicate of car {duplicate_of[key]} (not counted)")
        elif present_at_start and key in present_at_start:
            status = "at_start"
            flags.append("Already in the frame when the video started, away from the road edges (not counted)")
        elif key in uncertain:
            status = "uncertain"
            flags.append("Moved, but no movement matched (not counted)")
        elif key in departures:
            status = "counted"
        elif is_through_traffic.get(key):
            status = "counted"
        else:
            status = "parked"
        turn = entry_exit.get(key, ("", "", ""))[2]
        if status == "counted" and turn == "U-turn":
            flags.append("U-turn (often a tracking mistake; check it)")
        if status == "counted" and turn == "Unclassified":
            flags.append("Counted, but no movement matched")
        if key in entry_inferred_from:
            flags.append(f"Entry guessed from car {entry_inferred_from[key]}")
        if key in kept_by_color:
            flags.append(f"Kept apart from car {kept_by_color[key]} because colors differ")
        if status in ("counted", "uncertain") and "+" in key:
            flags.append(f"Joined from {key.count('+') + 1} tracker pieces")
        if status in ("counted", "uncertain") and key and key[-1].isalpha():
            flags.append("Split off a longer tracker ID")
        out[key] = {"status": status, "flags": flags}
    return out


# ---------------------------------------------------------------------------
# Review decisions
# ---------------------------------------------------------------------------
def load_review(path: str | Path | None) -> dict[str, dict]:
    if not path:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data.get("decisions", {}) if isinstance(data, dict) else {}


def save_review(path: str | Path, decisions: dict[str, dict]) -> None:
    Path(path).write_text(json.dumps({"version": DATA_VERSION, "decisions": decisions}, indent=1), encoding="utf-8")


def apply_review(
    decisions: dict[str, dict], vehicles: dict, vehicle_class: dict, entry_exit: dict, approach: dict,
    departures: dict, uncertain: set, duplicate_of: dict, folded_into: dict, moving_class_counts: Counter,
    departure_fn,
) -> list[str]:
    """Apply review decisions in place. Each decision is
    {"action": "count" | "reject", "first_frame": int,
     optional "entry", "exit", "turn", "approach",
     optional "extra": [{"entry", "exit", "turn", "approach"} or {}, ...]}.
    "extra" lists more vehicles hidden in this one (two cars the program
    merged into one track). Each is counted as its own vehicle, keyed
    "<key>*2", "<key>*3", …, with the same class and departure time and
    its own movement ({} = the same movement as this car).
    {"action": "same_as", "other": key, "other_first_frame": int, optional
    movement} joins two pieces the tracker split: the later piece is folded
    into the earlier one, which is counted once, by default entering where
    the earlier piece entered and leaving where the later piece left.
    A decision is skipped when its vehicle no longer exists with the same
    first frame (for example after re-running detection or tracking)."""
    notes = []
    for key, dec in decisions.items():
        ds = vehicles.get(key)
        if ds is None or (dec.get("first_frame") is not None and ds[0]["frame"] != dec["first_frame"]):
            notes.append(f"skipped review decision for car {key} (no longer matches this run)")
            continue
        if dec.get("action") == "same_as":
            notes += _join_pieces(key, dec, vehicles, vehicle_class, entry_exit, approach, departures,
                                  uncertain, duplicate_of, folded_into, moving_class_counts, departure_fn)
            continue
        cls = vehicle_class[key]
        counted_now = key in departures and key not in uncertain and key not in duplicate_of
        if dec.get("action") == "reject":
            if counted_now:
                moving_class_counts[cls] -= 1
            departures.pop(key, None)
            uncertain.discard(key)
            duplicate_of.pop(key, None)
            entry_exit[key] = ("-", "-", "Rejected in review")
            approach.pop(key, None)
            notes.append(f"car {key}: not counted (review)")
        elif dec.get("action") == "count":
            if not counted_now:
                moving_class_counts[cls] += 1
            uncertain.discard(key)
            duplicate_of.pop(key, None)
            folded_into.pop(key, None)
            if key not in departures:
                departures[key] = departure_fn(ds)
            if dec.get("turn"):
                entry_exit[key] = (dec.get("entry", ""), dec.get("exit", ""), dec["turn"])
                if dec.get("approach"):
                    approach[key] = dec["approach"]
                else:
                    approach.pop(key, None)
            elif key not in entry_exit:
                entry_exit[key] = ("Unclassified", "Unclassified", "Unclassified")
            notes.append(f"car {key}: counted (review)" + (f" as {dec['turn']}" if dec.get("turn") else ""))
            for i, extra in enumerate(dec.get("extra") or [], start=2):
                if extra.get("car"):
                    notes.append(_count_existing(str(extra["car"]), extra.get("car_first_frame"), key, vehicles,
                                                 vehicle_class, entry_exit, departures, uncertain, duplicate_of,
                                                 folded_into, moving_class_counts, departure_fn))
                    continue
                xk = f"{key}*{i}"
                vehicles[xk] = ds
                vehicle_class[xk] = cls
                departures[xk] = departures[key]
                moving_class_counts[cls] += 1
                if extra.get("turn"):
                    entry_exit[xk] = (extra.get("entry", ""), extra.get("exit", ""), extra["turn"])
                    if extra.get("approach"):
                        approach[xk] = extra["approach"]
                else:
                    entry_exit[xk] = entry_exit[key]
                    if key in approach:
                        approach[xk] = approach[key]
                notes.append(f"car {xk}: second vehicle merged into car {key}, counted (review)"
                             + (f" as {entry_exit[xk][2]}" if entry_exit[xk][2] else ""))
    for c in [c for c, n in moving_class_counts.items() if n <= 0]:
        del moving_class_counts[c]
    return notes


def _count_existing(
    other: str, first_frame, key: str, vehicles: dict, vehicle_class: dict, entry_exit: dict,
    departures: dict, uncertain: set, duplicate_of: dict, folded_into: dict, moving_class_counts: Counter,
    departure_fn,
) -> str:
    """The car merged into `key` is car `other`, which has its own track:
    make sure it's counted once (it may have been set aside as a duplicate
    or piece of `key`), and add nothing new."""
    ods = vehicles.get(other)
    if ods is None or other == key or (first_frame is not None and ods[0]["frame"] != first_frame):
        return f"skipped merged car {other} for car {key} (no longer matches this run)"
    if other in departures and other not in uncertain and other not in duplicate_of and other not in folded_into:
        return f"car {other}: merged with car {key} for a while, already counted on its own (review)"
    moving_class_counts[vehicle_class[other]] += 1
    uncertain.discard(other)
    duplicate_of.pop(other, None)
    folded_into.pop(other, None)
    departures.setdefault(other, departure_fn(ods))
    if entry_exit.get(other, ("", "", ""))[2] in ("", "-", "Rejected in review"):
        entry_exit[other] = ("Unclassified", "Unclassified", "Unclassified")
    return f"car {other}: merged with car {key} for a while, now counted on its own (review)"


def _join_pieces(
    key: str, dec: dict, vehicles: dict, vehicle_class: dict, entry_exit: dict, approach: dict,
    departures: dict, uncertain: set, duplicate_of: dict, folded_into: dict, moving_class_counts: Counter,
    departure_fn,
) -> list[str]:
    other = str(dec.get("other", ""))
    ods = vehicles.get(other)
    if other == key or ods is None or (
        dec.get("other_first_frame") is not None and ods[0]["frame"] != dec["other_first_frame"]
    ):
        return [f"skipped review decision for car {key} (car {other} no longer matches this run)"]
    host, piece = sorted((key, other), key=lambda k: vehicles[k][0]["frame"])
    while host in folded_into:  # already joined to an even earlier piece
        host = folded_into[host]
    if piece in folded_into:
        return [f"car {piece}: already part of car {folded_into[piece]}"]

    def counted(k: str) -> bool:
        return k in departures and k not in uncertain and k not in duplicate_of and k not in folded_into

    # Movement: entry of the first piece, exit of the last, unless picked.
    he = entry_exit.get(host, ("", "", ""))[0]
    px = entry_exit.get(piece, ("", "", ""))[1]
    for k in (piece, host):
        if counted(k):
            moving_class_counts[vehicle_class[k]] -= 1
    departures.pop(piece, None)
    uncertain.discard(piece)
    duplicate_of.pop(piece, None)
    approach.pop(piece, None)
    entry_exit.pop(piece, None)
    folded_into[piece] = host
    for k, v in list(folded_into.items()):
        if v == piece:
            folded_into[k] = host
    vehicles[host] = sorted(vehicles[host] + vehicles[piece], key=lambda d: d["frame"])
    uncertain.discard(host)
    duplicate_of.pop(host, None)
    departures[host] = departure_fn(vehicles[host])
    moving_class_counts[vehicle_class[host]] += 1
    if dec.get("turn"):
        entry_exit[host] = (dec.get("entry", ""), dec.get("exit", ""), dec["turn"])
        if dec.get("approach"):
            approach[host] = dec["approach"]
    elif host not in entry_exit or entry_exit[host][2] in ("", "-", "Unclassified", "Rejected in review"):
        bad = ("", "-")
        entry_exit[host] = ("Unclassified" if he in bad else he, "Unclassified" if px in bad else px, "Unclassified")
    turn = entry_exit[host][2]
    return [f"car {piece}: same car as {host}, joined and counted once (review)"
            + (f" as {turn}" if turn and turn != "Unclassified" else "")]


# ---------------------------------------------------------------------------
# Data file
# ---------------------------------------------------------------------------
def build_data(
    *, ottrk: str, xlsx: str | None, argv: list[str], meta: dict, fps: float, start_dt: datetime | None,
    bucket_seconds: int, interval_labels: list[str], leg_order: list[str], gates: list[dict] | None,
    movements: dict | None, vehicles: dict, vehicle_class: dict, entry_exit: dict, approach: dict,
    departures: dict, uncertain: set, duplicate_of: dict, folded_into: dict, flags: dict[str, dict],
    decisions: dict[str, dict], other_users: list[dict], min_displacement: float,
) -> dict:
    records = []
    for key, ds in vehicles.items():
        entry, exit_, turn = entry_exit.get(key, ("", "", ""))
        if key in folded_into:
            status = "folded"
        elif key in duplicate_of:
            status = "duplicate"
        elif key in uncertain:
            status = "uncertain"
        elif key in departures:
            status = "counted"
        elif turn == "Rejected in review":
            status = "rejected"
        elif flags.get(key, {}).get("status") == "at_start":
            status = "at_start"
        else:
            status = "parked"
        dep = departures.get(key)
        f = flags.get(key, {"status": status, "flags": []})
        records.append({
            "key": key,
            "class": vehicle_class.get(key, ""),
            "status": status,
            "orig_status": f["status"],
            "flags": f["flags"],
            "entry": entry, "exit": exit_, "turn": turn,
            "leg": approach.get(key, entry) if turn in TURN_SHORT else "",
            "depart_frame": dep,
            "depart_s": round(dep / fps, 2) if dep is not None and fps else None,
            "first_frame": ds[0]["frame"],
            "last_frame": ds[-1]["frame"],
            "review": decisions.get(key),
            "path": _path_outline(ds) if (f["flags"] or status != "parked") else _path_outline(ds, 4),
        })
    movement_list = []
    if movements:
        for pair, m in movements.items():
            entry, _, exit_ = pair.partition("|")
            movement_list.append({"entry": entry, "exit": exit_, "turn": m.get("turn", ""), "approach": m.get("approach", entry)})
    else:
        seen = {(r["entry"], r["exit"], r["turn"]) for r in records if r["turn"] in TURN_SHORT}
        movement_list = [{"entry": e, "exit": x, "turn": t, "approach": e} for e, x, t in sorted(seen)]
    return {
        "version": DATA_VERSION,
        "video": meta.get("filename", ""),
        "ottrk": str(Path(ottrk).resolve()),
        "xlsx": str(Path(xlsx).resolve()) if xlsx else None,
        "argv": argv,
        "fps": fps,
        "frames": meta.get("number_of_frames"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "start": start_dt.isoformat() if start_dt else None,
        "bucket_seconds": bucket_seconds,
        "interval_labels": interval_labels,
        "leg_order": leg_order,
        "gates": gates,
        "movements": movement_list,
        "min_displacement": round(min_displacement, 1),
        "records": records,
        "other_users": other_users,
    }


def other_road_users(by_track: dict, final_class: dict, min_displacement: float, fps: float, departure_fn) -> list[dict]:
    """Pedestrians and bicycles that moved at least the through-traffic
    distance. Approximate: from a high camera these are often missed or
    split into several tracks."""
    out = []
    for tid, cls in final_class.items():
        if cls not in OTHER_USER_CLASSES:
            continue
        ds = by_track[tid]
        x0, y0 = _pos(ds[0])
        if max(math.dist((x0, y0), _pos(d)) for d in ds) < min_displacement * 0.5:
            continue
        dep = departure_fn(ds)
        out.append({"key": str(tid), "class": OTHER_USER_CLASSES[cls], "depart_frame": dep,
                    "depart_s": round(dep / fps, 2) if fps else None})
    return out


def write_data(path: str | Path, data: dict) -> None:
    Path(path).write_text(json.dumps(data), encoding="utf-8")


def load_data(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Counting helpers shared by the per-video tabs and the intersection workbook
# ---------------------------------------------------------------------------
def counted(data: dict) -> list[dict]:
    return [r for r in data["records"] if r["status"] == "counted" and r["depart_s"] is not None]


def interval_rows(data: dict) -> list[dict]:
    """One row per 15-minute interval of a video:
    {"start": datetime | None, "label", "classes": Counter, "tmc": {leg: Counter(L/T/R/U)},
     "tmc_by_class": {cls: {leg: Counter}}, "other": Counter}"""
    bs = data.get("bucket_seconds") or 900
    labels = data.get("interval_labels") or []
    duration = (data.get("frames") or 0) / (data.get("fps") or 1)
    n = max(len(labels), int(duration // bs) + 1 if duration else 1)
    start = datetime.fromisoformat(data["start"]) if data.get("start") else None
    rows = []
    for i in range(n):
        rows.append({
            "index": i,
            "start": start + timedelta(seconds=i * bs) if start else None,
            "label": labels[i] if i < len(labels) else f"{i * bs // 60}-{(i + 1) * bs // 60} min",
            "minutes": min(bs, max(0.0, duration - i * bs)) / 60 if duration else bs / 60,
            "classes": Counter(),
            "tmc": defaultdict(Counter),
            "tmc_by_class": defaultdict(lambda: defaultdict(Counter)),
            "other": Counter(),
        })
    for r in counted(data):
        i = min(int(r["depart_s"] // bs), n - 1)
        rows[i]["classes"][r["class"]] += 1
        short = TURN_SHORT.get(r["turn"])
        if short and r["leg"]:
            rows[i]["tmc"][r["leg"]][short] += 1
            rows[i]["tmc_by_class"][r["class"]][r["leg"]][short] += 1
    for u in data.get("other_users", []):
        if u.get("depart_s") is None:
            continue
        i = min(int(u["depart_s"] // bs), n - 1)
        rows[i]["other"][u["class"]] += 1
    return rows


def find_peak(rows: list[dict], size: int = 4) -> dict | None:
    """Busiest run of `size` consecutive 15-minute intervals (one hour).
    Consecutive means back to back in real time when start times are known.
    Returns {"first": i, "last": j, "volume", "max15", "phf"} or None when
    there aren't `size` consecutive intervals."""
    best = None
    for i in range(len(rows) - size + 1):
        window = rows[i:i + size]
        if any(w["start"] is not None for w in window):
            ok = all(
                b["start"] is not None and a["start"] is not None
                and abs((b["start"] - a["start"]).total_seconds() - 900) < 60
                for a, b in zip(window, window[1:])
            )
            if not ok:
                continue
        if any(w["minutes"] < 14.5 for w in window):
            continue  # a partial interval would understate the hour
        vols = [sum(w["classes"].values()) for w in window]
        vol = sum(vols)
        if best is None or vol > best["volume"]:
            best = {"first": i, "last": i + size - 1, "volume": vol, "max15": max(vols),
                    "phf": round(vol / (4 * max(vols)), 2) if max(vols) else None}
    return best


def _bold():
    from openpyxl.styles import Font
    return Font(bold=True)


def _fill(color: str):
    from openpyxl.styles import PatternFill
    return PatternFill("solid", start_color=color, end_color=color)


def _autosize(ws, widths: dict[str, float]) -> None:
    for col, w in widths.items():
        ws.column_dimensions[col].width = w


def _legs_in(rows: list[dict], leg_order: list[str]) -> list[str]:
    legs = list(leg_order)
    for r in rows:
        for leg in r["tmc"]:
            if leg not in legs:
                legs.append(leg)
    return legs


def _row_label(r: dict, with_date: bool) -> str:
    if r["start"] is None:
        return r["label"]
    fmt = "%a %m/%d %-I:%M %p" if with_date else "%-I:%M %p"
    return r["start"].strftime(fmt)


# ---------------------------------------------------------------------------
# Peak hour + charts
# ---------------------------------------------------------------------------
def write_peak_sheet(wb, rows: list[dict], leg_order: list[str], title: str = "Peak Hour & Charts",
                     with_date: bool = False) -> None:
    from openpyxl.chart import BarChart, Reference

    ws = wb.create_sheet(title)
    bold = _bold()
    legs = _legs_in(rows, leg_order)
    classes = sorted({c for r in rows for c in r["classes"]}, key=lambda c: (c != "car", c))

    peak = find_peak(rows)
    ws.append(["Peak hour"])
    ws["A1"].font = bold
    if peak:
        a, b = rows[peak["first"]], rows[peak["last"]]
        end = b["start"] + timedelta(minutes=15) if b["start"] else None
        span = (f"{_row_label(a, with_date)} – {end.strftime('%-I:%M %p')}" if end
                else f"{a['label']} – {b['label']}")
        ws.append(["Time", span])
        ws.append(["Volume (vehicles)", peak["volume"]])
        ws.append(["Busiest 15 minutes in that hour", peak["max15"]])
        ws.append(["Peak hour factor (PHF)", peak["phf"] if peak["phf"] is not None else "-"])
    else:
        busiest = max(rows, key=lambda r: sum(r["classes"].values()), default=None)
        mins = sum(r["minutes"] for r in rows)
        ws.append(["Time", "Not enough video: a peak hour needs at least four full, back-to-back 15-minute intervals."])
        if busiest is not None:
            v = sum(busiest["classes"].values())
            ws.append(["Busiest 15 minutes", f"{_row_label(busiest, with_date)}: {v} vehicles"])
            total = sum(sum(r["classes"].values()) for r in rows)
            if mins >= 15:
                ws.append(["Average hourly rate over the whole video", round(total * 60 / mins)])
    ws.append([])

    # Peak hour turning movements
    if peak:
        sel = rows[peak["first"]:peak["last"] + 1]
        ws.append(["Peak hour turning movements"])
        ws.cell(ws.max_row, 1).font = bold
        ws.append(["Approach"] + [TURN_NAMES[t] for t in TURN_ORDER] + ["Total", "Heavy vehicles %"])
        for c in ws[ws.max_row]:
            c.font = bold
        for leg in legs:
            vals = [sum(r["tmc"][leg][t] for r in sel) for t in TURN_ORDER]
            heavy = sum(r["tmc_by_class"][c][leg][t] for r in sel for c in HEAVY_CLASSES for t in TURN_ORDER)
            tot = sum(vals)
            ws.append([leg] + vals + [tot, f"{heavy / tot * 100:.1f}%" if tot else "-"])
        ws.append([])

    # Interval table that feeds the charts
    ws.append(["Volume per 15 minutes (data for the charts)"])
    ws.cell(ws.max_row, 1).font = bold
    head_row = ws.max_row + 1
    ws.append(["Interval"] + [CLASS_LABELS.get(c, c) for c in classes] + ["Total"])
    for c in ws[head_row]:
        c.font = bold
    for i, r in enumerate(rows):
        ws.append([_row_label(r, with_date)] + [r["classes"].get(c, 0) for c in classes] + [sum(r["classes"].values())])
        if peak and peak["first"] <= i <= peak["last"]:
            for c in ws[ws.max_row]:
                c.fill = _fill("FFF2CC")
    last_row = ws.max_row
    if peak:
        ws.append(["(peak hour rows are shaded)"])
    ws.append([])

    # Movement totals table
    ws.append(["Turning movements, whole video (data for the chart)"])
    ws.cell(ws.max_row, 1).font = bold
    mv_head = ws.max_row + 1
    ws.append(["Approach"] + [TURN_NAMES[t] for t in TURN_ORDER])
    for c in ws[mv_head]:
        c.font = bold
    for leg in legs:
        ws.append([leg] + [sum(r["tmc"][leg][t] for r in rows) for t in TURN_ORDER])
    mv_last = ws.max_row

    if classes and rows:
        ch = BarChart()
        ch.type = "col"
        ch.grouping = "stacked"
        ch.overlap = 100
        ch.title = "Vehicles per 15 minutes"
        ch.y_axis.title = "Vehicles"
        ch.height, ch.width = 8, 18
        data = Reference(ws, min_col=2, max_col=1 + len(classes), min_row=head_row, max_row=last_row)
        cats = Reference(ws, min_col=1, min_row=head_row + 1, max_row=last_row)
        ch.add_data(data, titles_from_data=True)
        ch.set_categories(cats)
        ws.add_chart(ch, "I2")
    if legs:
        ch2 = BarChart()
        ch2.type = "bar"
        ch2.grouping = "stacked"
        ch2.overlap = 100
        ch2.title = "Turning movements by approach"
        ch2.x_axis.title = None
        ch2.height, ch2.width = 8, 18
        data = Reference(ws, min_col=2, max_col=5, min_row=mv_head, max_row=mv_last)
        cats = Reference(ws, min_col=1, min_row=mv_head + 1, max_row=mv_last)
        ch2.add_data(data, titles_from_data=True)
        ch2.set_categories(cats)
        ws.add_chart(ch2, "I20")
    _autosize(ws, {"A": 34, "B": 14, "C": 12, "D": 12, "E": 12, "F": 12, "G": 16})


# ---------------------------------------------------------------------------
# Vehicle class breakdown
# ---------------------------------------------------------------------------
def write_class_sheet(wb, rows: list[dict], leg_order: list[str], title: str = "By Vehicle Class",
                      with_date: bool = False) -> None:
    ws = wb.create_sheet(title)
    bold = _bold()
    legs = _legs_in(rows, leg_order)
    classes = sorted({c for r in rows for c in r["classes"]}, key=lambda c: (c != "car", c))
    others = sorted({c for r in rows for c in r["other"]})

    ws.append(["Counts per 15 minutes by type"])
    ws["A1"].font = bold
    ws.append(["Interval"] + [CLASS_LABELS.get(c, c) for c in classes] + ["Vehicles total", "Heavy vehicles %"]
              + [CLASS_LABELS.get(c, c) for c in others])
    for c in ws[2]:
        c.font = bold
    tot = Counter()
    tot_other = Counter()
    for r in rows:
        v = sum(r["classes"].values())
        heavy = sum(r["classes"][c] for c in HEAVY_CLASSES)
        ws.append([_row_label(r, with_date)] + [r["classes"].get(c, 0) for c in classes] + [v, f"{heavy / v * 100:.1f}%" if v else "-"]
                  + [r["other"].get(c, 0) for c in others])
        tot.update(r["classes"])
        tot_other.update(r["other"])
    v = sum(tot.values())
    heavy = sum(tot[c] for c in HEAVY_CLASSES)
    ws.append(["Total"] + [tot.get(c, 0) for c in classes] + [v, f"{heavy / v * 100:.1f}%" if v else "-"]
              + [tot_other.get(c, 0) for c in others])
    for c in ws[ws.max_row]:
        c.font = bold
    if others:
        ws.append(["Pedestrians and bicycles are approximate: they are hard to see from a high camera and aren't matched to roads."])
    ws.append([])

    for cls in classes:
        ws.append([f"Turning movements: {CLASS_LABELS.get(cls, cls)}"])
        ws.cell(ws.max_row, 1).font = bold
        h1 = ["Approach"]
        h2 = ["Interval"]
        for leg in legs:
            h1 += [leg, "", "", "", ""]
            h2 += ["L", "T", "R", "U", "App"]
        ws.append(h1 + ["Total"])
        r1 = ws.max_row
        ws.append(h2 + [""])
        for c in ws[r1] + ws[r1 + 1]:
            c.font = bold
        col = 2
        for _ in legs:
            ws.merge_cells(start_row=r1, start_column=col, end_row=r1, end_column=col + 4)
            col += 5
        grand = defaultdict(Counter)
        for r in rows:
            line = [_row_label(r, with_date)]
            all_ = 0
            for leg in legs:
                vals = [r["tmc_by_class"][cls][leg][t] for t in TURN_ORDER]
                line += vals + [sum(vals)]
                all_ += sum(vals)
                for t, n in zip(TURN_ORDER, vals):
                    grand[leg][t] += n
            ws.append(line + [all_])
        line = ["Total"]
        all_ = 0
        for leg in legs:
            vals = [grand[leg][t] for t in TURN_ORDER]
            line += vals + [sum(vals)]
            all_ += sum(vals)
        ws.append(line + [all_])
        for c in ws[ws.max_row]:
            c.font = bold
        ws.append([])
    from openpyxl.utils import get_column_letter
    ws.column_dimensions["A"].width = 22
    for i in range(2, 3 + max(5 * len(legs), len(classes) + 2 + len(others))):
        ws.column_dimensions[get_column_letter(i)].width = 10


# ---------------------------------------------------------------------------
# Flagged list
# ---------------------------------------------------------------------------
def write_flagged_sheet(wb, data: dict) -> None:
    ws = wb.create_sheet("Flagged for Review")
    bold = _bold()
    flagged = [r for r in data["records"] if r["flags"] or r.get("review")]
    ws.append(["Vehicles worth a second look. Open them with 'Review Flagged…' in the analyzer to watch each one "
               "and confirm or fix it; your choices are applied to every tab."])
    ws.append([])
    ws.append(["Car", "Type", "Time in video", "Why flagged", "Movement", "Counted?", "Your review"])
    for c in ws[3]:
        c.font = bold
    fps = data.get("fps") or 30
    for r in sorted(flagged, key=lambda r: r["first_frame"]):
        t = r["first_frame"] / fps
        rev = r.get("review") or {}
        rev_text = {"count": "Count it" + (f" as {rev.get('turn')}" if rev.get("turn") else ""),
                    "reject": "Don't count"}.get(rev.get("action"), "")
        mv = f"{r['entry']} → {r['exit']} ({r['turn']})" if r["turn"] in TURN_SHORT else r["turn"]
        ws.append([r["key"], r["class"], f"{int(t // 60)}:{int(t % 60):02d}", "; ".join(r["flags"]), mv,
                   "Yes" if r["status"] == "counted" else "No", rev_text])
    if not flagged:
        ws.append(["Nothing flagged."])
    _autosize(ws, {"A": 10, "B": 10, "C": 12, "D": 60, "E": 50, "F": 10, "G": 24})


def add_report_sheets(xlsx_path: str | Path, data: dict) -> None:
    """Add the extra tabs to a summary workbook already written."""
    from openpyxl import load_workbook

    wb = load_workbook(xlsx_path)
    rows = interval_rows(data)
    write_peak_sheet(wb, rows, data.get("leg_order") or [])
    write_class_sheet(wb, rows, data.get("leg_order") or [])
    write_flagged_sheet(wb, data)
    wb.save(xlsx_path)


# ---------------------------------------------------------------------------
# One workbook for many videos (an intersection, or a batch)
# ---------------------------------------------------------------------------
def combine(data_paths: list[str | Path], out_xlsx: str | Path, title: str) -> list[str]:
    """Build one workbook from several videos' data files. Videos are sorted
    by recording start time; the same video listed twice keeps the newest
    file. Returns warnings (missing files etc.)."""
    from openpyxl import Workbook

    warnings = []
    latest: dict[str, tuple[float, dict]] = {}
    for p in data_paths:
        p = Path(p)
        try:
            d = load_data(p)
        except (OSError, ValueError):
            warnings.append(f"Couldn't read {p.name}; left out.")
            continue
        key = d.get("ottrk") or d.get("video") or p.name  # same video re-run: keep the newest
        mtime = p.stat().st_mtime
        if key not in latest or mtime >= latest[key][0]:
            latest[key] = (mtime, d)
    videos = sorted((d for _, d in latest.values()), key=lambda d: (d.get("start") or "", d.get("video") or ""))

    wb = Workbook()
    bold = _bold()
    all_rows: list[dict] = []
    leg_order: list[str] = []
    for d in videos:
        for leg in d.get("leg_order") or []:
            if leg not in leg_order:
                leg_order.append(leg)
        for r in interval_rows(d):
            r["video"] = d.get("video", "")
            all_rows.append(r)
    all_rows.sort(key=lambda r: (r["start"] is None, r["start"] or datetime.min, r["video"]))
    legs = _legs_in(all_rows, leg_order)
    classes = sorted({c for r in all_rows for c in r["classes"]}, key=lambda c: (c != "car", c))

    ws = wb.active
    ws.title = "Summary"
    ws.append([title])
    ws["A1"].font = _bold()
    ws.append([f"{len(videos)} video(s). Updated {datetime.now().strftime('%Y-%m-%d %-I:%M %p')}."])
    ws.append([])
    ws.append(["Date", "Interval", "Video"] + [CLASS_LABELS.get(c, c) for c in classes] + ["Total"])
    for c in ws[4]:
        c.font = bold
    tot = Counter()
    for r in all_rows:
        ws.append([r["start"].strftime("%Y-%m-%d") if r["start"] else "", _row_label(r, False), r["video"]]
                  + [r["classes"].get(c, 0) for c in classes] + [sum(r["classes"].values())])
        tot.update(r["classes"])
    ws.append(["Total", "", ""] + [tot.get(c, 0) for c in classes] + [sum(tot.values())])
    for c in ws[ws.max_row]:
        c.font = bold
    _autosize(ws, {"A": 12, "B": 12, "C": 44})

    # Turning movement count, all videos, standard layout
    tmc = wb.create_sheet("Turning Count 15 min")
    h1 = ["", "", "Leg"]
    h2 = ["Date", "Video", "Time"]
    for leg in legs:
        h1 += [leg, "", "", "", ""]
        h2 += ["L", "T", "R", "U", "App"]
    tmc.append(h1 + [""])
    tmc.append(h2 + ["Int"])
    for c in tmc[1] + tmc[2]:
        c.font = bold
    col = 4
    for _ in legs:
        tmc.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col + 4)
        col += 5
    grand = defaultdict(Counter)
    for r in all_rows:
        line = [r["start"].strftime("%Y-%m-%d") if r["start"] else "", r["video"], _row_label(r, False)]
        it = 0
        for leg in legs:
            vals = [r["tmc"][leg][t] for t in TURN_ORDER]
            line += vals + [sum(vals)]
            it += sum(vals)
            for t, n in zip(TURN_ORDER, vals):
                grand[leg][t] += n
        tmc.append(line + [it])
    line = ["Total", "", ""]
    it = 0
    for leg in legs:
        vals = [grand[leg][t] for t in TURN_ORDER]
        line += vals + [sum(vals)]
        it += sum(vals)
    tmc.append(line + [it])
    for c in tmc[tmc.max_row]:
        c.font = bold
    pct = ["% Approach", "", ""]
    for leg in legs:
        vals = [grand[leg][t] for t in TURN_ORDER]
        s = sum(vals)
        pct += [f"{v / s * 100:.1f}%" if s else "-" for v in vals] + ["-"]
    tmc.append(pct + ["-"])
    _autosize(tmc, {"A": 12, "B": 30, "C": 12})

    # Per-day peak hours
    days: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        days[r["start"].strftime("%Y-%m-%d") if r["start"] else "(no date)"].append(r)
    if len(days) > 1:
        ph = wb.create_sheet("Peak Hour by Day")
        ph.append(["Date", "Peak hour", "Volume", "PHF"])
        for c in ph[1]:
            c.font = bold
        for day, rs in days.items():
            p = find_peak(rs)
            if p:
                a = rs[p["first"]]
                ph.append([day, f"{_row_label(a, False)} – {(rs[p['last']]['start'] + timedelta(minutes=15)).strftime('%-I:%M %p') if rs[p['last']]['start'] else rs[p['last']]['label']}",
                           p["volume"], p["phf"]])
            else:
                ph.append([day, "less than an hour of back-to-back video", "", ""])
        _autosize(ph, {"A": 12, "B": 26, "C": 10, "D": 8})

    write_peak_sheet(wb, all_rows, leg_order, with_date=True)
    write_class_sheet(wb, all_rows, leg_order, with_date=True)

    vids = wb.create_sheet("Videos")
    vids.append(["Video", "Recording start", "Length (min)", "Vehicles counted", "Flagged", "Reviewed", "Summary file"])
    for c in vids[1]:
        c.font = bold
    for d in videos:
        length = (d.get("frames") or 0) / (d.get("fps") or 1) / 60
        vids.append([d.get("video", ""), d.get("start") or "", round(length, 1), len(counted(d)),
                     sum(1 for r in d["records"] if r["flags"]), sum(1 for r in d["records"] if r.get("review")),
                     d.get("xlsx") or ""])
    _autosize(vids, {"A": 44, "B": 22, "C": 12, "D": 16, "E": 10, "F": 10, "G": 60})

    Path(out_xlsx).parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)
    return warnings


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Combine several videos' *_summary_data.json files into one workbook.")
    ap.add_argument("data_files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Traffic counts")
    a = ap.parse_args()
    for w in combine(a.data_files, a.out, a.title):
        print(w)
    print(f"Wrote {a.out}")
