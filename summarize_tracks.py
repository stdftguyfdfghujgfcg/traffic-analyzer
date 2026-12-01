"""Print vehicle counts from an OTVision .ottrk file, and optionally write
them to an Excel spreadsheet.

Reports:
 - the raw unique-track count (every distinct object ever seen, including
   parked/stationary vehicles) and a "through-traffic" count that excludes
   tracks that never really moved (parked cars, vehicles stuck in a queue
   for the whole clip);
 - turning movements for through-traffic vehicles: which edge of the frame
   each one entered from and exited to (Top/Right/Bottom/Left by default --
   rename with --edge-labels if you know the camera's real-world
   orientation), and the resulting Straight/Left turn/Right turn/U-turn;
 - through-traffic totals broken into 15-minute buckets of the video.
"""

import argparse
import bz2
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import ujson

import gates as gates_module
import report_extras

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}

# Clockwise order as seen on screen: Top -> Right -> Bottom -> Left -> Top.
EDGE_ORDER = ["Top", "Right", "Bottom", "Left"]
BUCKET_SECONDS = 15 * 60
TURN_SHORT = {"Left turn": "L", "Left": "L", "Straight": "T", "Right turn": "R", "Right": "R", "U-turn": "U"}


def load(path: str) -> dict:
    try:
        with bz2.open(path, "rt", encoding="utf-8") as f:
            return ujson.load(f)
    except OSError:
        with open(path, "r", encoding="utf-8") as f:
            return ujson.load(f)


# OTVision 0.7.2 stores x/y as the box's top-left corner (detect/yolo.py), so add half the size to get the center.
def pos(d: dict) -> tuple[float, float]:
    return (d["x"] + d["w"] / 2, d["y"] + d["h"] / 2)


def box_inside(a: dict, b: dict) -> float:
    """Share of detection a's box that lies within detection b's box."""
    iw = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    ih = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    return max(0.0, iw) * max(0.0, ih) / max(1.0, a["w"] * a["h"])


def track_max_displacement(detections: list[dict]) -> float:
    x0, y0 = pos(detections[0])
    return max(((pos(d)[0] - x0) ** 2 + (pos(d)[1] - y0) ** 2) ** 0.5 for d in detections)


def is_likely_merged_track(detections: list[dict], ratio_threshold: float = 0.3) -> bool:
    """Detect a "there and back" signature: the track's start and end points
    sit close together while it traveled far from that area at some point in
    between. A real vehicle passing through an intersection doesn't loop
    back to where it started; this pattern instead means the lenient
    tracker settings (needed to bridge occlusion gaps for queued traffic)
    most likely bridged two separate, unrelated appearances into a single
    track ID. Trusting this track's first/last point as a genuine entry/exit
    would produce a false U-turn, so it should be left unclassified instead.
    """
    x0, y0 = pos(detections[0])
    x1, y1 = pos(detections[-1])
    endpoint_distance = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    max_disp = track_max_displacement(detections)
    if max_disp == 0:
        return False
    return (endpoint_distance / max_disp) < ratio_threshold


def departure_frame(detections: list[dict], min_displacement: float) -> int:
    x0, y0 = pos(detections[0])
    for d in detections:
        disp = ((pos(d)[0] - x0) ** 2 + (pos(d)[1] - y0) ** 2) ** 0.5
        if disp >= min_displacement:
            return d["frame"]
    return detections[-1]["frame"]


def heading_change_degrees(detections: list[dict]) -> float:
    """Angle between the start heading (point k minus point 0) and the end
    heading (last point minus point -1-k), with k = max(2, len // 5). A real
    U-turn reverses direction, so this should be close to 180 degrees."""
    k = min(max(2, len(detections) // 5), len(detections) - 1)
    sx, sy = pos(detections[0])
    kx, ky = pos(detections[k])
    ex, ey = pos(detections[-1 - k])
    lx, ly = pos(detections[-1])
    ax, ay = kx - sx, ky - sy
    bx, by = lx - ex, ly - ey
    na, nb = math.hypot(ax, ay), math.hypot(bx, by)
    if na == 0 or nb == 0:
        return 0.0
    cos = max(-1.0, min(1.0, (ax * bx + ay * by) / (na * nb)))
    return math.degrees(math.acos(cos))


def max_step_per_frame(detections: list[dict]) -> float:
    """Largest jump between consecutive detections, in px per frame. A jump
    far bigger than any vehicle can move means the tracker swapped IDs."""
    worst = 0.0
    for a, b in zip(detections, detections[1:]):
        gap = max(1, b["frame"] - a["frame"])
        (ax, ay), (bx, by) = pos(a), pos(b)
        worst = max(worst, math.hypot(bx - ax, by - ay) / gap)
    return worst


def split_heading_change(before: list[dict], after: list[dict], min_run: float) -> float:
    """Degrees between a piece's heading where it ends and the next piece's
    heading where it starts. A real ID handover to another vehicle usually
    shows a big change (often a reversal); the same car reappearing after a
    brief occlusion keeps going roughly the same way."""
    ax, ay = direction_vector(before, from_start=False, min_run=min_run)
    bx, by = direction_vector(after, from_start=True, min_run=min_run)
    na, nb = math.hypot(ax, ay), math.hypot(bx, by)
    if na == 0 or nb == 0:
        return 180.0
    cos = max(-1.0, min(1.0, (ax * bx + ay * by) / (na * nb)))
    return math.degrees(math.acos(cos))


def split_track(
    detections: list[dict],
    max_step_px: float,
    min_piece_travel: float,
    stationary_travel: float,
    min_heading_change: float = 90.0,
    appearance_check=None,
) -> list[list[dict]]:
    """Split a track where the tracker most likely handed its ID to a
    different vehicle, so each piece can be classified as its own car.

    Two signatures are used: a jump of more than `max_step_px` per frame or a
    gap of over 30 frames (where the tracker most often re-acquires the
    wrong vehicle, e.g. a parked car), and
    a "there and back" track (see `is_likely_merged_track`), which is split
    at its farthest point from where it started. A split is only made when
    both resulting pieces travel at least `min_piece_travel` px on their own,
    so a single-frame box glitch near the frame edge doesn't create phantom
    vehicles. The one exception: if everything before the jump/gap never
    moved (less than `stationary_travel` px -- a parked car the ID started
    on) and what follows is a real journey, that stationary lead-in is
    dropped, so the vehicle's entry is taken from where it first appears.
    And a short but real movement is kept as its own piece when the ID then
    jumps back to where that movement started (the next car in a queue).
    Both of those splits also require the heading to change by at least
    `min_heading_change` degrees across the split (see
    `split_heading_change`), so one car briefly hidden and carrying on in
    the same direction isn't counted twice.

    With `appearance_check` (the opt-in --appearance-video mode), a callable
    taking the detections before and after the jump and returning True
    (clearly a different car), False (clearly the same car) or None (can't
    tell), that verdict replaces the heading test whenever it isn't None.
    """
    pieces = []
    start = 0
    for i in range(1, len(detections)):
        a, b = detections[i - 1], detections[i]
        gap = b["frame"] - a["frame"]
        dist = math.dist(pos(a), pos(b))
        if dist / max(1, gap) > max_step_px or gap > 30:
            before = track_max_displacement(detections[start:i])
            after = track_max_displacement(detections[i:])
            if after < min_piece_travel:
                continue
            if before < stationary_travel:
                start = i
                continue
            turned = (
                split_heading_change(detections[start:i], detections[i:], stationary_travel) >= min_heading_change
            )
            if appearance_check is not None:
                verdict = appearance_check(detections[start:i], detections[i:], turned)
                if verdict is not None:
                    turned = verdict
            if turned and before >= min_piece_travel:
                pieces.append(detections[start:i])
                start = i
            elif turned and math.dist(pos(b), pos(detections[start])) < stationary_travel:
                # A short real movement, then the ID jumps back to where it
                # started (e.g. onto the next car waiting in the same queue):
                # keep the short movement as a vehicle of its own.
                pieces.append(detections[start:i])
                start = i
    pieces.append(detections[start:])

    result = []
    for piece in pieces:
        if is_likely_merged_track(piece):
            origin = pos(piece[0])
            k = max(range(len(piece)), key=lambda j: math.dist(pos(piece[j]), origin))
            if (
                track_max_displacement(piece[: k + 1]) >= min_piece_travel
                and track_max_displacement(piece[k:]) >= min_piece_travel
            ):
                result += [piece[: k + 1], piece[k:]]
                continue
        result.append(piece)
    return result


def ray_hit_gate(
    px: float, py: float, dx: float, dy: float, gates: list[dict], tolerance: float, max_along: float = math.inf
) -> dict | None:
    """First gate hit by a ray from (px, py) along (dx, dy), within
    `max_along` px, counting a gate as hit if the ray crosses it or passes
    within `tolerance` px of one of its ends (pass 0 for crossings only).
    Used to infer where a vehicle lost mid-road was heading, and to tell
    apart two gates that meet at a corner."""
    norm = math.hypot(dx, dy)
    if norm == 0:
        return None
    dx, dy = dx / norm, dy / norm
    best = None
    for gate in gates:
        ends = [(gate["x1"], gate["y1"]), (gate["x2"], gate["y2"])]
        offsets = [(ex - px) * dy - (ey - py) * dx for ex, ey in ends]
        alongs = [(ex - px) * dx + (ey - py) * dy for ex, ey in ends]
        if offsets[0] * offsets[1] <= 0 and offsets[0] != offsets[1]:
            t = offsets[0] / (offsets[0] - offsets[1])
            along = alongs[0] + t * (alongs[1] - alongs[0])
        else:
            i = min((0, 1), key=lambda j: abs(offsets[j]))
            if abs(offsets[i]) > tolerance:
                continue
            along = alongs[i]
        if 0 <= along <= max_along and (best is None or along < best[1]):
            best = (gate, along)
    return best[0] if best else None


def classify_direction(dx: float, dy: float) -> str:
    """Dominant compass-ish edge for a travel-direction vector.

    Using the direction of travel (rather than raw on-screen position) so a
    road that runs left-to-right along, say, the bottom portion of the frame
    is correctly read as Left<->Right, not misread as Bottom<->Bottom just
    because it never comes near the Top edge.
    """
    if dx == 0 and dy == 0:
        return "Bottom"
    if abs(dx) >= abs(dy):
        return "Right" if dx > 0 else "Left"
    return "Bottom" if dy > 0 else "Top"


def _linfit_slope(independent: list[float], dependent: list[float]) -> float:
    """Least-squares slope of dependent vs. independent."""
    n = len(independent)
    if n < 2:
        return 0.0
    mean_i = sum(independent) / n
    mean_d = sum(dependent) / n
    denominator = sum((i - mean_i) ** 2 for i in independent)
    if denominator == 0:
        return 0.0
    numerator = sum((i - mean_i) * (d - mean_d) for i, d in zip(independent, dependent))
    return numerator / denominator


def direction_vector(detections: list[dict], from_start: bool, min_run: float) -> tuple[float, float]:
    """Net travel direction near the track's start (or end).

    A vehicle that sat queued for a long stretch before (or after) actually
    moving would put a plain displacement-accumulation window mostly inside
    its stationary period; since that period contributes many points with
    almost no frame-to-frame movement, a least-squares fit over the whole
    window comes out near zero -- the correct average, but useless as a
    direction. So this first skips past any stationary lead-in (using a
    small onset threshold) to find where the vehicle actually starts moving,
    then fits a line through the following run of at least `min_run` px of
    real displacement.
    """
    seq = detections if from_start else list(reversed(detections))
    onset_threshold = min(15.0, min_run / 4)
    ox, oy = pos(seq[0])
    onset = 0
    for i, d in enumerate(seq):
        if ((pos(d)[0] - ox) ** 2 + (pos(d)[1] - oy) ** 2) ** 0.5 >= onset_threshold:
            onset = i
            break

    moving_seq = seq[onset:]
    mx, my = pos(moving_seq[0])
    chunk = [moving_seq[0]]
    for d in moving_seq[1:]:
        chunk.append(d)
        if ((pos(d)[0] - mx) ** 2 + (pos(d)[1] - my) ** 2) ** 0.5 >= min_run:
            break
    frames = [d["frame"] for d in chunk]
    dx = _linfit_slope(frames, [pos(d)[0] for d in chunk])
    dy = _linfit_slope(frames, [pos(d)[1] for d in chunk])
    return (dx, dy)


def classify_turn(entry_edge: str, exit_edge: str) -> str:
    """Straight/Left turn/Right turn/U-turn from entry/exit frame edges.

    Verified against image coordinates (y increases downward): stepping one
    edge clockwise (Top->Right->Bottom->Left->Top) corresponds to a LEFT
    turn in real-world driving terms, and one step counter-clockwise to a
    RIGHT turn -- e.g. entering from the Top edge (heading down/south) and
    exiting the Right edge (heading east) is a left turn for that driver.
    """
    i, j = EDGE_ORDER.index(entry_edge), EDGE_ORDER.index(exit_edge)
    diff = (j - i) % 4
    return {0: "U-turn", 1: "Left turn", 2: "Straight", 3: "Right turn"}[diff]


def parse_edge_labels(spec: str | None) -> dict[str, str]:
    labels = {e: e for e in EDGE_ORDER}
    if not spec:
        return labels
    for part in spec.split(","):
        key, _, value = part.partition("=")
        key = key.strip()
        if key not in labels:
            raise ValueError(f"Unknown edge '{key}' in --edge-labels (expected one of {EDGE_ORDER})")
        labels[key] = value.strip()
    return labels


def _build_tmc_sheet(
    ws,
    bold,
    leg_order: list[str],
    interval_labels: list[str],
    tmc_counts: list[dict[str, dict[str, int]]],
    hour_group_size: int = 4,
) -> None:
    """Fill in a sheet in the standard traffic-engineering "Turning Movement
    Count" layout: one L/T/R/U/App column group per approach road, 15-minute
    rows, an Hourly Total row every 4 intervals, and a grand Total + %
    Approach footer -- the same shape produced by professional TMC count
    software."""
    if not leg_order or not interval_labels:
        ws.append(["No through-traffic vehicles detected."])
        return

    header_leg = ["Leg"]
    for leg in leg_order:
        header_leg += [leg, "", "", "", ""]
    header_leg.append("")
    ws.append(header_leg)
    header_sub = ["Time"]
    for _ in leg_order:
        header_sub += ["L", "T", "R", "U", "App"]
    header_sub.append("Int")
    ws.append(header_sub)
    for cell in ws[1]:
        cell.font = bold
    for cell in ws[2]:
        cell.font = bold
    col = 2
    for _ in leg_order:
        ws.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col + 4)
        col += 5

    grand_total: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    hour_buffer: list[list[int]] = []

    def append_hourly_total() -> None:
        total_row = ["Hourly Total"]
        grand_int = 0
        for leg_idx in range(len(leg_order)):
            base = leg_idx * 4
            vals = [sum(r[base + k] for r in hour_buffer) for k in range(4)]
            app = sum(vals)
            total_row += vals + [app]
            grand_int += app
        total_row.append(grand_int)
        ws.append(total_row)
        for cell in ws[ws.max_row]:
            cell.font = bold

    for i, label in enumerate(interval_labels):
        leg_counts = tmc_counts[i]
        row = [label]
        four_tuples: list[int] = []  # flat L,T,R,U per leg, for the hour buffer
        int_total = 0
        for leg in leg_order:
            counts = leg_counts.get(leg, {})
            l, t, r, u = counts.get("L", 0), counts.get("T", 0), counts.get("R", 0), counts.get("U", 0)
            app = l + t + r + u
            row += [l, t, r, u, app]
            int_total += app
            four_tuples += [l, t, r, u]
            for k, v in zip("LTRU", (l, t, r, u)):
                grand_total[leg][k] += v
        row.append(int_total)
        ws.append(row)
        hour_buffer.append(four_tuples)

        if (i + 1) % hour_group_size == 0 or i == len(interval_labels) - 1:
            append_hourly_total()
            hour_buffer = []

    ws.append([])
    total_row = ["Total"]
    grand_int = 0
    for leg in leg_order:
        l, t, r, u = (grand_total[leg].get(k, 0) for k in "LTRU")
        app = l + t + r + u
        total_row += [l, t, r, u, app]
        grand_int += app
    total_row.append(grand_int)
    ws.append(total_row)
    for cell in ws[ws.max_row]:
        cell.font = bold

    pct_row = ["% Approach"]
    for leg in leg_order:
        l, t, r, u = (grand_total[leg].get(k, 0) for k in "LTRU")
        app = l + t + r + u
        pct_row += [f"{v / app * 100:.1f}%" if app else "-" for v in (l, t, r, u)] + ["-"]
    pct_row.append("-")
    ws.append(pct_row)

    ws.column_dimensions["A"].width = 18
    for i in range(2, 2 + 5 * len(leg_order) + 1):
        ws.column_dimensions[ws.cell(row=2, column=i).column_letter].width = 8


def write_xlsx(
    xlsx_path: str,
    video_name: str,
    total_tracks: int,
    total_detections: int,
    all_counts: Counter,
    moving_counts: Counter,
    min_move_ratio: float,
    min_displacement: float,
    fps: float,
    track_rows: list[tuple],
    movement_rows: list[tuple],
    bucket_rows: list[tuple],
    leg_order: list[str],
    interval_labels: list[str],
    tmc_counts: list[dict[str, dict[str, int]]],
    bucket_uncertain: list[int] | None = None,
    bucket_duplicate: list[int] | None = None,
) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font

    bold = Font(bold=True)
    wb = Workbook()

    # The first tab is the per-15-minute class totals, with a grand total row.
    class_names = sorted({c for row in bucket_rows for c in row[3]})
    summary = wb.active
    summary.title = "Summary"
    # With --total-from-movements, unmatched pieces get their own column,
    # outside the total.
    extras = [
        (name, counts)
        for name, counts in (("Uncertain (not in total)", bucket_uncertain), ("Duplicate (not in total)", bucket_duplicate))
        if counts is not None
    ]
    summary.append(["Interval"] + class_names + ["Total"] + [name for name, _ in extras])
    for cell in summary[1]:
        cell.font = bold
    grand = Counter()
    for i, (label, _start_s, _end_s, class_counts) in enumerate(bucket_rows):
        summary.append(
            [label] + [class_counts.get(c, 0) for c in class_names] + [sum(class_counts.values())]
            + [counts[i] for _, counts in extras]
        )
        grand.update(class_counts)
    summary.append(
        ["Total"] + [grand.get(c, 0) for c in class_names] + [sum(grand.values())]
        + [sum(counts) for _, counts in extras]
    )
    for cell in summary[summary.max_row]:
        cell.font = bold
    summary.column_dimensions["A"].width = 14
    for i in range(2, 2 + len(class_names) + 1):
        summary.column_dimensions[summary.cell(row=1, column=i).column_letter].width = 12

    # Excel caps sheet names at 31 characters.
    tmc = wb.create_sheet("Turning Count 15 min intervals")
    _build_tmc_sheet(tmc, bold, leg_order, interval_labels, tmc_counts)

    overview = wb.create_sheet("Overview")
    overview.append(["Video", video_name])
    overview.append(["Total unique tracked objects", total_tracks])
    overview.append(["Total raw detections", total_detections])
    overview.append([])
    overview.append(["Class", "All tracked (incl. parked/static)", "Through-traffic"])
    for cell in overview[5]:
        cell.font = bold
    all_classes = sorted(set(all_counts) | set(moving_counts), key=lambda c: -all_counts.get(c, 0))
    for cls in all_classes:
        overview.append([cls, all_counts.get(cls, 0), moving_counts.get(cls, "") if cls in VEHICLE_CLASSES else ""])
    overview.append([])
    overview.append([
        f"Through-traffic = moved >= {min_move_ratio:.1f} car-widths "
        f"(~{min_displacement:.0f}px) from where it was first seen"
    ])
    for col, width in zip("ABC", (34, 28, 16)):
        overview.column_dimensions[col].width = width

    details = wb.create_sheet("Track Details")
    header = [
        "Track ID", "Class", "First Frame", "Last Frame", "Duration (s)",
        "Max Displacement (px)", "Through-Traffic", "Entering From", "Exiting To", "Turn",
        "Folded Into / Note",
    ]
    details.append(header)
    for cell in details[1]:
        cell.font = bold
    for row in track_rows:
        details.append(row)
    for col, width in zip("ABCDEFGHIJK", (10, 12, 12, 12, 14, 20, 16, 22, 22, 12, 30)):
        details.column_dimensions[col].width = width

    movements = wb.create_sheet("Turning Movements")
    movements.append(["Entering From", "Exiting To", "Turn", "Count"])
    for cell in movements[1]:
        cell.font = bold
    for row in movement_rows:
        movements.append(row)
    for col, width in zip("ABCD", (22, 22, 12, 8)):
        movements.column_dimensions[col].width = width

    buckets = wb.create_sheet("15-Min Totals")
    buckets.append(["Interval", "Start (s)", "End (s)"] + sorted({c for row in bucket_rows for c in row[3]}) + ["Total"])
    for cell in buckets[1]:
        cell.font = bold
    class_cols = buckets[1][3:-1]
    class_names = [c.value for c in class_cols]
    for label, start_s, end_s, class_counts in bucket_rows:
        row = [label, start_s, end_s] + [class_counts.get(c, 0) for c in class_names] + [sum(class_counts.values())]
        buckets.append(row)
    for col in "ABCDEFGHIJ"[: 3 + len(class_names) + 1]:
        buckets.column_dimensions[col].width = 14

    Path(xlsx_path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ottrk", help="Path to the .ottrk file")
    parser.add_argument(
        "--min-move-ratio",
        type=float,
        default=0.8,
        help=(
            "A track must move at least this many car-widths from where it "
            "was first seen to count as through-traffic, instead of a "
            "parked/stationary vehicle (default: 0.8)"
        ),
    )
    parser.add_argument(
        "--edge-labels",
        default=None,
        help=(
            "Rename the frame edges used for turning-movement direction, e.g. "
            "'Top=North,Right=East,Bottom=South,Left=West' if you know the "
            "camera's real-world orientation. Default: Top/Right/Bottom/Left."
        ),
    )
    parser.add_argument(
        "--gates",
        default=None,
        help=(
            "Path to a gates JSON file (named lines marking each road, drawn "
            "via the GUI's 'Mark Roads' tool). When given, turning movements "
            "are classified against these named roads instead of the "
            "frame-edge heuristic, and --edge-labels is ignored."
        ),
    )
    parser.add_argument(
        "--min-turn-move-ratio",
        type=float,
        default=2.5,
        help=(
            "A track must travel at least this many car-widths (its peak "
            "displacement, not just its entry-to-exit distance) to trust a "
            "turning-movement classification for it -- separate from, and "
            "stricter than, --min-move-ratio's general through-traffic cutoff. "
            "A vehicle idling/creeping in place, or a track cut short right "
            "after it starts moving, can clear the general through-traffic bar "
            "while still being nowhere near a real road-to-road crossing; "
            "genuine crossings in practice travel many car-widths, so this can "
            "sit well above --min-move-ratio without excluding real turns. "
            "Excluded vehicles still count toward totals, just not a specific "
            "turn. Default: 2.5"
        ),
    )
    parser.add_argument(
        "--max-gate-distance-ratio",
        type=float,
        default=2.5,
        help=(
            "With --gates: a track's entry/exit point must be within this "
            "many car-widths of a gate to be matched to it; otherwise it's "
            "left unclassified rather than guessed (avoids false U-turns "
            "from tracks cut short mid-road). Default: 2.5"
        ),
    )
    parser.add_argument(
        "--uturn-min-heading",
        type=float,
        default=135.0,
        help=(
            "With --gates: a U-turn is kept only if the vehicle's heading "
            "changes by at least this many degrees between the start and end "
            "of its track; otherwise it's left unclassified. Default: 135"
        ),
    )
    parser.add_argument(
        "--max-step-px",
        type=float,
        default=100.0,
        help=(
            "With --gates: a U-turn is kept only if the track never jumps "
            "more than this many px per frame between detections (a bigger "
            "jump means the tracker swapped IDs); otherwise it's left "
            "unclassified. Default: 100"
        ),
    )
    parser.add_argument(
        "--split-min-heading",
        type=float,
        default=90.0,
        help=(
            "A track is only split at an ID jump or gap (as two different "
            "vehicles) if the heading changes by at least this many degrees "
            "across it; a smaller change means the same vehicle carried on "
            "after being briefly hidden. Default: 90"
        ),
    )
    parser.add_argument(
        "--appearance-video",
        default=None,
        help=(
            "Opt-in: path to the source video of this .ottrk. When given, each "
            "vehicle's look (box colors weighted toward the roof, plus a small "
            "roof template) is read from sharp, unoccluded frames and used to "
            "rejoin a car lost behind another one for up to "
            "--appearance-join-gap frames, and to decide ID jumps by whether "
            "the car looks the same rather than only by heading. Off by default."
        ),
    )
    parser.add_argument(
        "--appearance-join-gap",
        type=int,
        default=90,
        help="With --appearance-video: longest gap in frames to rejoin across. Default: 90",
    )
    parser.add_argument(
        "--appearance-join-min",
        type=float,
        default=0.70,
        help="With --appearance-video: similarity (0-1) needed to rejoin two tracks. Default: 0.70",
    )
    parser.add_argument(
        "--appearance-split-below",
        type=float,
        default=0.55,
        help=(
            "With --appearance-video: at an ID jump, a similarity below this "
            "means a different car (split even if the heading barely changed). "
            "Default: 0.55"
        ),
    )
    parser.add_argument(
        "--appearance-same-above",
        type=float,
        default=0.75,
        help=(
            "With --appearance-video: at an ID jump, a similarity at or above "
            "this means the same car (kept as one even if the heading changed). "
            "Default: 0.75"
        ),
    )
    parser.add_argument(
        "--appearance-color-weight",
        type=float,
        default=0.5,
        help="With --appearance-video: weight of color vs. roof template in the similarity. Default: 0.5",
    )
    parser.add_argument(
        "--total-from-movements",
        action="store_true",
        help=(
            "Count a vehicle in the through-traffic and 15-minute totals only "
            "when it was matched to a movement (entered and left through the "
            "roads). Moving pieces that couldn't be matched are reported "
            "separately as 'Uncertain' instead of being added to the totals."
        ),
    )
    parser.add_argument(
        "--count-present-at-start",
        action="store_true",
        help=(
            "Also count vehicles that are already in the frame, away from "
            "the road edges, when the video starts (by default they are "
            "left out, as a person counting from that moment would)."
        ),
    )
    parser.add_argument(
        "--no-fragment-dedup",
        action="store_true",
        help=(
            "Count every unclassified track piece in the through-traffic "
            "totals, even one that lines up with a car already counted (by "
            "default such a piece is folded into that car)."
        ),
    )
    parser.add_argument(
        "--xlsx-out",
        default=None,
        help="If given, also write the results to this .xlsx file",
    )
    parser.add_argument(
        "--review",
        default=None,
        help=(
            "Review decisions file made by the GUI's 'Review Flagged' window "
            "(count or don't count a flagged vehicle, or fix its movement). "
            "Default: <xlsx-out name>_review.json next to the spreadsheet, if it exists."
        ),
    )
    parser.add_argument(
        "--no-extras",
        action="store_true",
        help="Don't write the per-vehicle data file or the Peak Hour / Vehicle Class / Flagged tabs.",
    )
    args = parser.parse_args()
    edge_labels = parse_edge_labels(args.edge_labels)
    gates = gates_module.load_gates(args.gates) if args.gates else None
    gate_angles = gates_module.gate_angles(gates) if gates else None
    # Optional "movements" map in the gates file, keyed "Entry gate|Exit gate",
    # e.g. {"approach": "Main St Eastbound", "turn": "Straight"}. Camera
    # perspective can make angles between gates misleading, so when present
    # this table defines each movement instead of gates.classify_turn.
    movements = None
    if args.gates:
        with open(args.gates, "r", encoding="utf-8") as f:
            movements = ujson.load(f).get("movements")
    if movements is not None:
        leg_order = list(dict.fromkeys(m["approach"] for m in movements.values()))
    elif gates is not None:
        leg_order = [g["name"] for g in gates]
    else:
        leg_order = [edge_labels[e] for e in EDGE_ORDER]

    data = load(args.ottrk)
    dets = data["data"]["detections"]
    meta = data["metadata"]["video"]
    fps = meta["recorded_fps"]
    video_name = meta["filename"]
    start_epoch = min((d["occurrence"] for d in dets), default=None)
    start_dt = datetime.fromtimestamp(start_epoch) if start_epoch else None

    by_track: dict[int, list[dict]] = defaultdict(list)
    for d in dets:
        by_track[d["track-id"]].append(d)
    for ds in by_track.values():
        ds.sort(key=lambda x: x["frame"])

    store = None
    appearance_events: list[str] = []
    if args.appearance_video:
        import time

        import appearance

        t0 = time.time()
        store = appearance.build_store(
            args.appearance_video, dets, VEHICLE_CLASSES, (meta["width"], meta["height"]),
            stride=5, color_weight=args.appearance_color_weight,
        )
        print(f"Appearance mode: {len(store.samples)} samples read from the video in {time.time() - t0:.1f}s")

    track_class_votes: dict[int, Counter] = defaultdict(Counter)
    for d in dets:
        track_class_votes[d["track-id"]][d["class"]] += 1
    final_class = {
        tid: votes.most_common(1)[0][0] for tid, votes in track_class_votes.items()
    }
    counts = Counter(final_class.values())

    print(f"Total unique tracked objects: {len(final_class)}")
    print(f"Total raw detections: {len(dets)}")
    print()
    print("All tracked objects (includes parked/stationary vehicles):")
    for cls, cnt in counts.most_common():
        tag = "" if cls in VEHICLE_CLASSES or cls == "person" else "  (likely static/noise)"
        print(f"  {cls:15s} {cnt:5d}{tag}")

    car_widths = [d["w"] for d in dets if d["class"] == "car"]
    min_displacement = 0.0
    moving_class_counts: Counter = Counter()
    # Keyed by vehicle: the track ID, plus a/b/... when a track is split.
    vehicles: dict[str, list[dict]] = {}
    vehicle_class: dict[str, str] = {}
    not_counted: dict[str, tuple[str, list[dict]]] = {}  # e.g. a bicycle piece of a car's track
    is_through_traffic: dict[str, bool] = {}
    entry_exit: dict[str, tuple[str, str, str]] = {}
    approach: dict[str, str] = {}
    departures: dict[str, int] = {}
    folded_into: dict[str, str] = {}  # unclassified piece -> the counted car it belongs to
    uncertain: set[str] = set()  # with --total-from-movements: moved but not matched, left out of totals
    duplicate_of: dict[str, str] = {}  # uncertain piece that is part of a counted car -> that car
    entry_inferred_from: dict[str, str] = {}  # car that came out beside a counted car -> that car
    present_at_start: set[str] = set()  # already mid-frame when the video starts: not counted
    kept_by_color: dict[str, str] = {}  # piece that lined up with a car but has clearly different colors

    if car_widths:
        median_car_width = statistics.median(car_widths)
        min_displacement = args.min_move_ratio * median_car_width
        max_gate_distance = args.max_gate_distance_ratio * median_car_width
        ray_tolerance = 0.5 * median_car_width

        def match_gate(ds: list[dict], at_start: bool, force_ray: bool = False) -> dict | None:
            """Nearest gate to the track's first/last point when that point is
            close to one; otherwise (a vehicle first seen or lost mid-road)
            the first gate hit by extending its heading at that end. A gate
            the heading actually crosses close by wins over the merely
            nearest one, which matters where two gates meet at a corner."""
            point = pos(ds[0] if at_start else ds[-1])
            dx, dy = direction_vector(ds, from_start=at_start, min_run=min_displacement)
            if at_start:
                dx, dy = -dx, -dy
            if not force_ray:
                crossed = ray_hit_gate(*point, dx, dy, gates, 0.0, max_gate_distance)
                if crossed is not None:
                    return crossed
            gate, dist = gates_module.nearest_gate_with_distance(*point, gates)
            if dist <= max_gate_distance and not force_ray:
                return gate
            return ray_hit_gate(*point, dx, dy, gates, ray_tolerance)

        def is_short_listed_movement(ds: list[dict]) -> bool:
            """A track too short for the usual turn cutoff still counts when
            it starts and ends right at two different gates (within one car
            width) and that pair is a movement listed in the gates file --
            e.g. a tight right turn at the corner of the frame."""
            entry_gate, exit_gate = match_gate(ds, at_start=True), match_gate(ds, at_start=False)
            if entry_gate is None or exit_gate is None or entry_gate is exit_gate:
                return False
            if f"{entry_gate['name']}|{exit_gate['name']}" not in movements:
                return False
            return all(
                gates_module._point_to_segment_distance(*pos(d), g["x1"], g["y1"], g["x2"], g["y2"]) <= median_car_width
                for d, g in ((ds[0], entry_gate), (ds[-1], exit_gate))
            )

        split_similarity: dict[int, float] = {}

        def similar_size(a: list[dict], b: list[dict], max_ratio: float = 2.0) -> bool:
            """Box area at the end of a vs. the start of b (median of 5
            detections each) within `max_ratio` of each other."""
            area_a = statistics.median(d["w"] * d["h"] for d in a[-5:])
            area_b = statistics.median(d["w"] * d["h"] for d in b[:5])
            return max(area_a, area_b) <= max_ratio * max(1.0, min(area_a, area_b))

        def appearance_check(before: list[dict], after: list[dict], turned: bool) -> bool | None:
            sim = store.similarity(before, after)
            if sim is None:
                return None
            split_similarity[after[0]["frame"]] = sim
            # Only a box that actually jumped (moved over a car-width, or
            # changed size a lot) can be split on looks alone: a car sitting
            # hidden in place and reappearing there is the same car, even if
            # shade or a partial occlusion changes how it looks.
            jumped = math.dist(pos(before[-1]), pos(after[0])) > median_car_width or not similar_size(before, after)
            if sim < args.appearance_split_below and jumped:
                return True
            if sim >= args.appearance_same_above:
                return False
            return None

        for tid, cls in final_class.items():
            if cls not in VEHICLE_CLASSES:
                continue
            pieces = split_track(
                by_track[tid],
                args.max_step_px,
                args.min_turn_move_ratio * median_car_width,
                min_displacement,
                args.split_min_heading,
                appearance_check if store is not None else None,
            )
            if store is not None:
                default_pieces = split_track(
                    by_track[tid],
                    args.max_step_px,
                    args.min_turn_move_ratio * median_car_width,
                    min_displacement,
                    args.split_min_heading,
                )
                starts = {p[0]["frame"] for p in pieces[1:]}
                default_starts = {p[0]["frame"] for p in default_pieces[1:]}
                for frame in sorted(starts ^ default_starts):
                    sim = split_similarity.get(frame)
                    appearance_events.append(
                        f"{'split' if frame in starts else 'kept as one car'} track {tid} at frame {frame}"
                        + (f" (similarity {sim:.2f})" if sim is not None else "")
                    )
            for n, piece in enumerate(pieces):
                key = str(tid) if len(pieces) == 1 else f"{tid}{'abcdefghijklmnopqrstuvwxyz'[n]}"
                # Majority class within this piece, not the whole track: an ID
                # that hops from a bicycle to a car keeps each one's own class,
                # and the non-vehicle piece is left out of the counts.
                piece_class = Counter(d["class"] for d in piece).most_common(1)[0][0]
                if piece_class not in VEHICLE_CLASSES:
                    not_counted[key] = (piece_class, piece)
                    continue
                vehicles[key] = piece
                vehicle_class[key] = piece_class

        def is_moving(ds: list[dict]) -> bool:
            return track_max_displacement(ds) >= min_displacement

        def near_boundary(point: tuple[float, float]) -> bool:
            """At a gate (with --gates) or the frame border -- where a car
            really enters or leaves, rather than being lost mid-road."""
            if gates is not None:
                return gates_module.nearest_gate_with_distance(*point, gates)[1] <= median_car_width
            x, y = point
            return min(x, y, meta["width"] - x, meta["height"] - y) <= median_car_width

        def short_gap_join_ok(a: list[dict], b: list[dict]) -> bool:
            """The original occlusion rejoin: within 30 frames, within 3
            car-widths, roughly straight ahead along a's final heading."""
            gap = b[0]["frame"] - a[-1]["frame"]
            if not 0 < gap <= 30:
                return False
            a_end, b_start = pos(a[-1]), pos(b[0])
            jump = (b_start[0] - a_end[0], b_start[1] - a_end[1])
            hx, hy = direction_vector(a, from_start=False, min_run=min_displacement)
            if math.hypot(*jump) > 3 * median_car_width or math.hypot(hx, hy) == 0:
                return False
            cos = (jump[0] * hx + jump[1] * hy) / (math.hypot(*jump) * math.hypot(hx, hy) or 1)
            return cos >= math.cos(math.radians(30))

        def long_gap_motion_ok(a: list[dict], b: list[dict]) -> bool:
            """A longer occlusion (up to --appearance-join-gap frames): b must
            start where a, carrying on at its last speed (or stopped, in a
            queue), could plausibly be, and head roughly the same way."""
            gap = b[0]["frame"] - a[-1]["frame"]
            if not 0 < gap <= args.appearance_join_gap:
                return False
            a_end, b_start = pos(a[-1]), pos(b[0])
            hx, hy = direction_vector(a, from_start=False, min_run=min_displacement)
            speed = math.hypot(hx, hy)
            jump = math.dist(a_end, b_start)
            if jump > 1.5 * speed * gap + 1.5 * median_car_width:
                return False
            if jump > median_car_width and speed > 0:
                cos = ((b_start[0] - a_end[0]) * hx + (b_start[1] - a_end[1]) * hy) / (jump * speed)
                if cos < math.cos(math.radians(45)):
                    return False
            return split_heading_change(a, b, min_displacement) < args.split_min_heading

        if store is not None:
            # Appearance mode: the original short-gap rejoin (with gates), plus
            # a longer one: a vehicle lost behind another one for up to
            # --appearance-join-gap frames, when the motion is plausible, the
            # box size is similar AND it looks like the same car. Neither end
            # of a longer join may sit at a gate/frame border, and the two
            # pieces never overlap in time (b starts after a ends).
            for b_key in sorted(vehicles, key=lambda k: vehicles[k][0]["frame"]):
                b = vehicles.get(b_key)
                if b is None or not is_moving(b) or near_boundary(pos(b[0])):
                    continue
                best = None
                for a_key, a in vehicles.items():
                    if a_key == b_key or not is_moving(a) or a[-1]["frame"] >= b[0]["frame"]:
                        continue
                    short_ok = gates is not None and short_gap_join_ok(a, b)
                    if not (short_ok or (not near_boundary(pos(a[-1])) and long_gap_motion_ok(a, b))):
                        continue
                    sim = store.similarity(a, b)
                    if short_ok:
                        # The original rule's joins stand as they are: on a
                        # partly hidden car the look is often unreliable, and
                        # vetoing them added cars on a 4K test clip.
                        score = 2.0
                    elif not similar_size(a, b, 3.0) or sim is None or sim < args.appearance_join_min:
                        continue
                    else:
                        score = sim
                    if best is None or score > best[0]:
                        best = (score, a_key, sim, short_ok)
                if best is None:
                    continue
                _, a_key, sim, short_ok = best
                a = vehicles[a_key]
                if not short_ok:
                    appearance_events.append(
                        f"joined {a_key} -> {b_key} (gap {b[0]['frame'] - a[-1]['frame']} frames, "
                        f"similarity {sim:.2f}; frames {a[-1]['frame']}-{b[0]['frame']})"
                    )
                joined_key = f"{a_key}+{b_key}"
                vehicles[joined_key] = a + b
                vehicle_class[joined_key] = vehicle_class[a_key]
                del vehicles[a_key], vehicles[b_key]
        elif gates is not None:
            # Rejoin a vehicle the tracker lost behind another one (occlusion)
            # and then picked up again under a new ID: a track that first
            # appears mid-road (not at a gate), within 30 frames after another
            # moving track ended, within 3 car-widths of where that one
            # ended, and roughly straight ahead along its final heading.
            def is_moving(ds: list[dict]) -> bool:
                return track_max_displacement(ds) >= min_displacement

            for b_key in sorted(vehicles, key=lambda k: vehicles[k][0]["frame"]):
                b = vehicles.get(b_key)
                if b is None or not is_moving(b):
                    continue
                b_start = pos(b[0])
                if gates_module.nearest_gate_with_distance(*b_start, gates)[1] <= median_car_width:
                    continue
                for a_key, a in list(vehicles.items()):
                    if a_key == b_key or not is_moving(a):
                        continue
                    gap = b[0]["frame"] - a[-1]["frame"]
                    if not 0 < gap <= 30:
                        continue
                    a_end = pos(a[-1])
                    jump = (b_start[0] - a_end[0], b_start[1] - a_end[1])
                    hx, hy = direction_vector(a, from_start=False, min_run=min_displacement)
                    if math.hypot(*jump) > 3 * median_car_width or math.hypot(hx, hy) == 0:
                        continue
                    cos = (jump[0] * hx + jump[1] * hy) / (math.hypot(*jump) * math.hypot(hx, hy) or 1)
                    if cos < math.cos(math.radians(30)):
                        continue
                    joined_key = f"{a_key}+{b_key}"
                    vehicles[joined_key] = a + b
                    vehicle_class[joined_key] = vehicle_class[a_key]
                    del vehicles[a_key], vehicles[b_key]
                    break

        for tid, ds in vehicles.items():
            cls = vehicle_class[tid]
            moving = track_max_displacement(ds) >= min_displacement
            is_through_traffic[tid] = moving
            if moving:
                moving_class_counts[cls] += 1
                if track_max_displacement(ds) < args.min_turn_move_ratio * median_car_width and not (
                    movements is not None and is_short_listed_movement(ds)
                ):
                    # Cleared the general through-traffic bar but never
                    # traveled far enough to trust as a real road-to-road
                    # crossing (idling/creeping in place, or a track cut
                    # short right after it started moving). Still counted
                    # as through-traffic; just not assigned a turn.
                    entry_exit[tid] = ("Unclassified", "Unclassified", "Unclassified")
                elif is_likely_merged_track(ds):
                    # Start and end sit close together despite the track
                    # having traveled far from there at some point -- almost
                    # certainly two separate real appearances bridged into
                    # one track ID by the lenient tracker settings, not a
                    # genuine round trip. Don't guess a turn from it.
                    entry_exit[tid] = ("Unclassified", "Unclassified", "Unclassified")
                elif gates is not None and movements is not None:
                    entry_gate = match_gate(ds, at_start=True)
                    exit_gate = match_gate(ds, at_start=False)
                    movement = None
                    if entry_gate is not None and exit_gate is not None:
                        movement = movements.get(f"{entry_gate['name']}|{exit_gate['name']}")
                        if movement is None:
                            # Not a movement this intersection has -- the last
                            # point probably sits near the wrong gate (lost
                            # mid-road beside another road's gate), so retry
                            # the exit along the vehicle's final heading.
                            exit_gate = match_gate(ds, at_start=False, force_ray=True)
                            if exit_gate is not None:
                                movement = movements.get(f"{entry_gate['name']}|{exit_gate['name']}")
                    if movement is None:
                        entry_exit[tid] = ("Unclassified", "Unclassified", "Unclassified")
                    else:
                        entry_exit[tid] = (entry_gate["name"], exit_gate["name"], movement["turn"])
                        approach[tid] = movement["approach"]
                elif gates is not None:
                    entry_gate, entry_dist = gates_module.nearest_gate_with_distance(*pos(ds[0]), gates)
                    exit_gate, exit_dist = gates_module.nearest_gate_with_distance(*pos(ds[-1]), gates)
                    if entry_dist > max_gate_distance or exit_dist > max_gate_distance:
                        # Neither/either endpoint is actually close to a gate --
                        # likely a track cut short mid-road (occlusion, a brief
                        # tracking loss), not a real entry or exit. Forcing a
                        # match to whichever gate is least-far-away tends to
                        # produce false U-turns, so leave this one unclassified
                        # instead of guessing.
                        entry_exit[tid] = ("Unclassified", "Unclassified", "Unclassified")
                    else:
                        turn = gates_module.classify_turn(entry_gate["name"], exit_gate["name"], gate_angles)
                        if turn == "U-turn" and (
                            heading_change_degrees(ds) < args.uturn_min_heading
                            or max_step_per_frame(ds) > args.max_step_px
                        ):
                            # Same entry and exit road, but the vehicle never
                            # actually reversed direction, or the track jumps
                            # too far in one step (an ID switch) -- not a
                            # trustworthy U-turn.
                            entry_exit[tid] = ("Unclassified", "Unclassified", "Unclassified")
                        else:
                            entry_exit[tid] = (entry_gate["name"], exit_gate["name"], turn)
                else:
                    in_dx, in_dy = direction_vector(ds, from_start=True, min_run=min_displacement)
                    out_dx, out_dy = direction_vector(ds, from_start=False, min_run=min_displacement)
                    entry_edge = classify_direction(-in_dx, -in_dy)
                    exit_edge = classify_direction(out_dx, out_dy)
                    turn = classify_turn(entry_edge, exit_edge)
                    entry_exit[tid] = (edge_labels[entry_edge], edge_labels[exit_edge], turn)
                departures[tid] = departure_frame(ds, min_displacement)

        if not args.no_fragment_dedup:
            # An unclassified piece is often the same car as one already
            # counted: the tracker lost it mid-road (e.g. behind a parked
            # truck) and started a new ID, or put a second box on it. Such a
            # piece is folded into that car so it isn't counted twice. But a
            # car can also be hidden behind a counted one and then come out
            # beside it; that is a real car, and it is presumed to have come
            # in through the same entrance as the car it came out from.
            #
            # A piece is checked against counted cars (distances scale with
            # the counted car's own box, so small far-away cars aren't lumped
            # together; heading and box size must match):
            #  - a second box on the same car (half a box-width apart while
            #    both are visible), or a continuation (its mid-road end lines
            #    up end-to-start or start-to-end within FRAGMENT_GAP frames
            #    and one box-width); a partial box lying within the car's box
            #    (part of the car hidden, e.g. by a sign; within 15 frames and
            #    not tiny next to it) needs no heading or size match: folded,
            #    unless --appearance-video shows clearly different colors;
            #  - coming out beside the car (first seen mid-road within 1.5
            #    box-widths of it, same heading): a real car if it then goes
            #    its own way to a gate, or if --appearance-video shows clearly
            #    different colors -- it gets the car's entry ("entry inferred
            #    from"); with clearly the same colors it is folded; otherwise
            #    (no video, or colors in between -- dark cars often look
            #    alike) it is left as it was.
            FRAGMENT_GAP = 60

            def at_frame(ds: list[dict], frame: int) -> dict:
                return min(ds, key=lambda d: abs(d["frame"] - frame))

            def heading_at(ds: list[dict], frame: int) -> tuple[float, float]:
                a, b = at_frame(ds, frame - 10), at_frame(ds, frame + 10)
                return (pos(b)[0] - pos(a)[0], pos(b)[1] - pos(a)[1])

            def same_heading(u: tuple[float, float], v: tuple[float, float]) -> bool:
                nu, nv = math.hypot(*u), math.hypot(*v)
                if nu < 0.1 * median_car_width or nv < 0.1 * median_car_width:
                    return True  # (nearly) standing still: no heading to compare
                return (u[0] * v[0] + u[1] * v[1]) / (nu * nv) >= math.cos(math.radians(45))

            def color_match(f: list[dict], v: list[dict]) -> str | None:
                """'differ', 'same' (clearly), or None (no video, no clean
                frames, or in between)."""
                if store is None:
                    return None
                near = [d for d in v if f[0]["frame"] - 30 <= d["frame"] <= f[-1]["frame"] + 30] or v
                sim = store.similarity(near, f)
                if sim is None:
                    return None
                if sim < args.appearance_split_below:
                    return "differ"
                return "same" if sim >= args.appearance_same_above else None

            def inside(a: dict, b: dict) -> float:
                """Share of box a that lies within box b."""
                iw = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                ih = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
                return max(0.0, iw) * max(0.0, ih) / max(1.0, a["w"] * a["h"])

            def relation(f: list[dict], v: list[dict]) -> tuple[str, float] | None:
                """('same', distance) for a second box / continuation,
                ('beside', distance) for coming out beside v, or None;
                distance in box-widths, to pick the closest counted car."""
                v_frames = {d["frame"]: d for d in v}
                shared = [(d, v_frames[d["frame"]]) for d in f if d["frame"] in v_frames]
                if len(shared) >= 5:
                    spread = statistics.median(
                        math.dist(pos(a), pos(b)) / max(1.0, min(a["w"], b["w"])) for a, b in shared
                    )
                    if spread <= 0.5 and similar_size([a for a, _ in shared], [b for _, b in shared]):
                        return ("same", spread)
                    # A partial box (part of the car hidden, e.g. by a sign)
                    # sitting within the counted car's box.
                    if statistics.median(inside(a, b) for a, b in shared) >= 0.8:
                        return ("same", spread)
                for a, b, gap in (
                    (f[-1], v[0], v[0]["frame"] - f[-1]["frame"]),
                    (f[0], v[-1], f[0]["frame"] - v[-1]["frame"]),
                ):
                    if (
                        0 <= gap <= FRAGMENT_GAP
                        and not near_boundary(pos(a))
                        and math.dist(pos(a), pos(b)) <= b["w"]
                        and (
                            (gap <= 15 and inside(a, b) >= 0.8 and a["w"] * a["h"] >= 0.15 * b["w"] * b["h"])
                            or (
                                similar_size([a], [b])
                                and same_heading(heading_at(f, a["frame"]), heading_at(v, b["frame"]))
                            )
                        )
                    ):
                        return ("same", math.dist(pos(a), pos(b)) / max(1.0, b["w"]))
                first = f[0]
                if v[0]["frame"] <= first["frame"] <= v[-1]["frame"] and not near_boundary(pos(first)):
                    b = at_frame(v, first["frame"])
                    if (
                        abs(b["frame"] - first["frame"]) <= 5
                        and math.dist(pos(first), pos(b)) <= 1.5 * b["w"]
                        and same_heading(heading_at(f, first["frame"]), heading_at(v, first["frame"]))
                    ):
                        return ("beside", 10 + math.dist(pos(first), pos(b)) / max(1.0, b["w"]))
                return None

            gate_by_name = {g["name"]: g for g in gates} if gates is not None else {}

            def inherit_entry(key: str, host: str) -> bool:
                """Classify `key` with `host`'s entry gate and its own exit."""
                entry_gate = gate_by_name.get(entry_exit[host][0])
                if entry_gate is None or movements is None:
                    return False
                ds = vehicles[key]
                for force_ray in (False, True):
                    exit_gate = match_gate(ds, at_start=False, force_ray=force_ray)
                    movement = exit_gate and movements.get(f"{entry_gate['name']}|{exit_gate['name']}")
                    if movement:
                        entry_exit[key] = (entry_gate["name"], exit_gate["name"], movement["turn"])
                        approach[key] = movement["approach"]
                        entry_inferred_from[key] = host
                        return True
                return False

            def goes_own_way(f: list[dict], v: list[dict]) -> bool:
                """Ends at a gate, away from where v is at that time."""
                last = f[-1]
                return near_boundary(pos(last)) and math.dist(pos(last), pos(at_frame(v, last["frame"]))) > 1.5 * last["w"]

            counted = [k for k, v in entry_exit.items() if v[2] != "Unclassified"]
            for key in [k for k, v in entry_exit.items() if v[2] == "Unclassified"]:
                f = vehicles[key]
                found = [(r[1], r[0], c) for c in counted if (r := relation(f, vehicles[c])) is not None]
                for _, rel, host in sorted(found)[:1]:
                    color = color_match(f, vehicles[host])
                    if rel == "same":
                        if color == "differ":
                            kept_by_color[key] = host
                        else:
                            folded_into[key] = host
                    elif goes_own_way(f, vehicles[host]) or color == "differ":
                        inherit_entry(key, host)
                    elif color == "same":
                        folded_into[key] = host
                if key in folded_into:
                    moving_class_counts[vehicle_class[key]] -= 1
                    del entry_exit[key], departures[key]
            moving_class_counts = +moving_class_counts

        if not args.count_present_at_start:
            # A vehicle already in the picture when the video starts, and
            # not at a road edge, was never seen coming in: a person counting
            # from that moment wouldn't count it.
            start_window = max(1, round(fps))  # first second
            first_frame_of_video = min((ds[0]["frame"] for ds in vehicles.values()), default=1)
            for key in list(entry_exit):
                ds = vehicles[key]
                if ds[0]["frame"] - first_frame_of_video < start_window and not near_boundary(pos(ds[0])):
                    present_at_start.add(key)
                    moving_class_counts[vehicle_class[key]] -= 1
                    del entry_exit[key]
                    departures.pop(key, None)
            moving_class_counts = +moving_class_counts

        if store is not None:
            print()
            print(f"Appearance decisions that differ from the default rules ({len(appearance_events)}):")
            for event in appearance_events:
                print(f"  {event}")

        if args.total_from_movements:
            uncertain = {k for k, v in entry_exit.items() if v[2] == "Unclassified"}
            for key in uncertain:
                moving_class_counts[vehicle_class[key]] -= 1
            moving_class_counts = +moving_class_counts

            # Label (not count) the uncertain pieces that are really part of
            # a car already counted: a box mostly inside that car's box while
            # both are visible (e.g. half a car cut off by a sign), or one
            # that ends/starts inside its box within DUPLICATE_GAP frames.
            # A piece that is a duplicate of another duplicate points to the
            # same counted car.
            DUPLICATE_GAP = 45

            def within(a: dict, b: dict) -> float:
                """Share of piece box a inside counted box b; 0 if b is over
                3x bigger (a small far-away car behind a big near one)."""
                if b["w"] * b["h"] > 3 * max(1.0, a["w"] * a["h"]):
                    return 0.0
                return box_inside(a, b)

            def overlap_score(f: list[dict], v: list[dict]) -> float:
                """How surely piece f is part of counted car v (0 = not)."""
                v_frames = {d["frame"]: d for d in v}
                shared = [within(d, v_frames[d["frame"]]) for d in f if d["frame"] in v_frames]
                if len(shared) >= 3 and statistics.median(shared) >= 0.7:
                    return statistics.median(shared)
                first, last = f[0], f[-1]
                if statistics.median(d["w"] for d in f) < median_car_width:
                    return 0.0  # small far-away boxes: lining up end-to-start is too ambiguous
                # Lining up end-to-start is weaker evidence than being seen
                # together, so it scores lower when both kinds match.
                return 0.5 * max(
                    [
                        within(p, d)
                        for p, d in [(last, d) for d in v if 0 <= d["frame"] - last["frame"] <= DUPLICATE_GAP]
                        + [(first, d) for d in v if 0 <= first["frame"] - d["frame"] <= DUPLICATE_GAP]
                        if within(p, d) >= 0.85
                    ],
                    default=0.0,
                )

            hosts = {k: vehicles[k] for k, v in entry_exit.items() if v[2] != "Unclassified"}
            for piece, host in folded_into.items():
                hosts[host] = sorted(hosts[host] + vehicles[piece], key=lambda d: d["frame"])
            found = True
            while found:
                found = False
                for key in sorted(uncertain - duplicate_of.keys()):
                    scores = [(overlap_score(vehicles[key], ds), h) for h, ds in hosts.items()]
                    scores += [(overlap_score(vehicles[key], vehicles[d]), duplicate_of[d]) for d in duplicate_of]
                    best = max(scores, default=(0.0, None))
                    if best[0] > 0:
                        duplicate_of[key] = best[1]
                        found = True

        # Remember why each vehicle deserves a second look, then apply any
        # choices made in the GUI's review window.
        review_flags = report_extras.snapshot_flags(
            vehicles, entry_exit, departures, uncertain, duplicate_of, folded_into,
            entry_inferred_from, kept_by_color, is_through_traffic, present_at_start,
        )
        review_file = args.review or (
            str(report_extras.review_path_for(args.xlsx_out)) if args.xlsx_out else None
        )
        review_decisions = report_extras.load_review(review_file)
        if review_decisions:
            review_notes = report_extras.apply_review(
                review_decisions, vehicles, vehicle_class, entry_exit, approach, departures,
                uncertain, duplicate_of, folded_into, moving_class_counts,
                lambda ds: departure_frame(ds, min_displacement),
            )
            print()
            print(f"Review decisions applied from {Path(review_file).name}:")
            for note in review_notes:
                print(f"  {note}")

        print()
        print(
            f"Through-traffic only (moved >= {args.min_move_ratio:.1f} car-widths "
            f"~= {min_displacement:.0f}px; excludes parked/stationary vehicles):"
        )
        for cls, cnt in moving_class_counts.most_common():
            print(f"  {cls:15s} {cnt:5d}")
        if uncertain:
            print(
                f"  ({len(uncertain) - len(duplicate_of)} uncertain: moved, but not matched to a "
                "movement -- not in this total)"
            )
        if duplicate_of:
            print(f"  ({len(duplicate_of)} duplicate(s): part of a car already counted -- not in this total)")

        movement_counts: Counter = Counter(entry_exit.values())
        print()
        source = "named roads from gates file" if gates is not None else "frame-edge heuristic"
        print(f"Turning movements (through-traffic only; using {source}):")
        for (frm, to, turn), cnt in movement_counts.most_common():
            print(f"  {frm:12s} -> {to:12s}  {turn:11s} {cnt:5d}")
        unclassified = sum(1 for v in entry_exit.values() if v[2] == "Unclassified")
        if unclassified:
            print(
                f"  ({unclassified} vehicle(s) could not be matched to a movement -- too "
                "short, too far from any gate, or not a movement in the gates file)"
            )
        if present_at_start:
            print(
                f"  ({len(present_at_start)} vehicle(s) already in the frame away from the road edges "
                "when the video started -- not counted)"
            )
        if folded_into:
            print(
                f"  ({len(folded_into)} more unclassified piece(s) lined up with a car already "
                "counted and were folded into it, not counted again)"
            )
        if entry_inferred_from:
            print(
                f"  ({len(entry_inferred_from)} car(s) first seen coming out beside a counted car "
                "were given that car's entry)"
            )
        if kept_by_color:
            print(f"  ({len(kept_by_color)} piece(s) kept as separate cars because their colors clearly differ)")

        video_duration_s = meta["number_of_frames"] / fps
        num_buckets = max(1, int(video_duration_s // BUCKET_SECONDS) + 1)
        bucket_class_counts = [Counter() for _ in range(num_buckets)]
        bucket_uncertain = [0] * num_buckets
        bucket_duplicate = [0] * num_buckets
        tmc_counts: list[dict[str, dict[str, int]]] = [defaultdict(lambda: defaultdict(int)) for _ in range(num_buckets)]
        for tid, frame in departures.items():
            bucket_idx = int((frame / fps) // BUCKET_SECONDS)
            bucket_idx = min(bucket_idx, num_buckets - 1)
            if tid in duplicate_of:
                bucket_duplicate[bucket_idx] += 1
                continue
            if tid in uncertain:
                bucket_uncertain[bucket_idx] += 1
                continue
            bucket_class_counts[bucket_idx][vehicle_class[tid]] += 1
            entry_leg, _exit_leg, turn = entry_exit[tid]
            if turn in TURN_SHORT:
                tmc_counts[bucket_idx][approach.get(tid, entry_leg)][TURN_SHORT[turn]] += 1

        print()
        print("Through-traffic totals per 15-minute interval:")
        bucket_rows = []
        interval_labels = []
        for i, class_counts in enumerate(bucket_class_counts):
            start_s = i * BUCKET_SECONDS
            end_s = min((i + 1) * BUCKET_SECONDS, video_duration_s)
            if start_dt is not None:
                label = (start_dt + timedelta(seconds=start_s)).strftime("%-I:%M%p")
            else:
                label = f"{i * 15}-{min((i + 1) * 15, video_duration_s / 60):.0f} min"
            interval_labels.append(label)
            total = sum(class_counts.values())
            breakdown = ", ".join(f"{c}={n}" for c, n in class_counts.most_common())
            print(
                f"  {label:15s} total={total:4d}"
                + (f"  ({breakdown})" if breakdown else "")
                + (f"  uncertain={bucket_uncertain[i]}" if uncertain else "")
                + (f"  duplicate={bucket_duplicate[i]}" if duplicate_of else "")
            )
            bucket_rows.append((label, round(start_s), round(end_s), class_counts))

    if args.xlsx_out:
        track_rows = []
        def track_ids_in(key: str) -> list[str]:
            # "12+15b" = track 12 rejoined with piece b of 15; "12*2" = a
            # second car merged into 12 (added in review).
            return [part.rstrip("abcdefghijklmnopqrstuvwxyz") for part in key.split("*")[0].split("+")]

        covered = {t for k in vehicles for t in track_ids_in(k)}
        rows_source = []
        for track_id, track_ds in sorted(by_track.items()):
            keys = sorted(k for k in list(vehicles) + list(not_counted) if track_ids_in(k)[0] == str(track_id))
            if keys:
                rows_source += [
                    (k, vehicle_class[k], vehicles[k]) if k in vehicles else (k, not_counted[k][0], not_counted[k][1])
                    for k in keys
                ]
            elif str(track_id) in covered:
                continue  # rejoined onto an earlier vehicle's row
            else:
                rows_source.append((str(track_id), final_class[track_id], track_ds))
        for tid, cls, ds in rows_source:
            first_frame, last_frame = ds[0]["frame"], ds[-1]["frame"]
            duration_s = (last_frame - first_frame) / fps
            max_disp = track_max_displacement(ds)
            through = is_through_traffic.get(tid.split("*")[0], "")
            if tid in folded_into:
                through = "Piece of another"
            elif tid in duplicate_of:
                through = "Duplicate"
            elif tid in uncertain:
                through = "Uncertain"
            elif through != "":
                through = "Yes" if through else "No"
            elif tid in not_counted:
                through = "Not counted"
            frm, to, turn = entry_exit.get(tid, ("", "", ""))
            track_rows.append((
                tid, cls, first_frame, last_frame, round(duration_s, 1),
                round(max_disp, 1), through, frm, to, turn,
                folded_into.get(tid, "")
                or (f"entry inferred from car {entry_inferred_from[tid]}" if tid in entry_inferred_from else "")
                or (f"kept apart from car {kept_by_color[tid]} (colors differ)" if tid in kept_by_color else "")
                or (f"duplicate of car {duplicate_of[tid]}" if tid in duplicate_of else "")
                or (f"another vehicle merged into car {tid.split('*')[0]} (your review)" if "*" in tid else ""),
            ))

        movement_rows = [
            (frm, to, turn, cnt) for (frm, to, turn), cnt in
            Counter(entry_exit.values()).most_common()
        ]

        write_xlsx(
            args.xlsx_out, video_name, len(final_class), len(dets), counts,
            moving_class_counts, args.min_move_ratio, min_displacement, fps,
            track_rows, movement_rows, bucket_rows if car_widths else [],
            leg_order if car_widths else [],
            interval_labels if car_widths else [],
            tmc_counts if car_widths else [],
            bucket_uncertain if car_widths and args.total_from_movements else None,
            bucket_duplicate if car_widths and args.total_from_movements else None,
        )
        if car_widths and not args.no_extras:
            import sys

            extras_data = report_extras.build_data(
                ottrk=args.ottrk, xlsx=args.xlsx_out, argv=sys.argv[1:], meta=meta, fps=fps,
                start_dt=start_dt, bucket_seconds=BUCKET_SECONDS, interval_labels=interval_labels,
                leg_order=leg_order, gates=gates, movements=movements, vehicles=vehicles,
                vehicle_class=vehicle_class, entry_exit=entry_exit, approach=approach,
                departures=departures, uncertain=uncertain, duplicate_of=duplicate_of,
                folded_into=folded_into, flags=review_flags, decisions=review_decisions,
                other_users=report_extras.other_road_users(
                    by_track, final_class, min_displacement, fps,
                    lambda ds: departure_frame(ds, min_displacement),
                ),
                min_displacement=min_displacement,
            )
            data_file = report_extras.data_path_for(args.xlsx_out)
            report_extras.write_data(data_file, extras_data)
            report_extras.add_report_sheets(args.xlsx_out, extras_data)
            n_flagged = sum(1 for r in extras_data["records"] if r["flags"])
            print(f"{n_flagged} vehicle(s) flagged for review (see the 'Flagged for Review' tab)")
            print(f"Wrote vehicle data to {data_file}")
        print()
        print(f"Wrote spreadsheet to {args.xlsx_out}")


if __name__ == "__main__":
    main()
