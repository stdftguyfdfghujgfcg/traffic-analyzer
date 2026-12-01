"""Shared helpers for user-drawn intersection "gates" (named boundary lines
marking where each road enters/exits the camera's frame).

A gates file is JSON:
{
  "gates": [
    {"name": "Main St (North)", "x1": 400, "y1": 0, "x2": 520, "y2": 0},
    ...
  ]
}

Each gate should be a SHORT line drawn right where a road crosses the edge
of the visible area -- not a long line traced along the road's length. A
long gate line stays "nearest" to a vehicle for most of its journey down
that road, so a track that gets cut short mid-drive (occlusion, a brief
tracking loss) can end up with both its entry and exit point still nearest
to the same long gate, producing a false U-turn.

Each through-traffic vehicle is assigned the gate nearest to where it was
first seen (entry) and the gate nearest to where it was last seen (exit),
but only when that point is actually close to a gate (see
`nearest_gate_with_distance`) -- otherwise the point is likely somewhere in
the middle of the road, not a real entry/exit, and shouldn't be force-
matched to whichever gate happens to be least far away.
Turn direction (Straight/Left/Right/U-turn) is derived from how far around
the intersection, angularly, the exit gate is from the entry gate -- this
works for any number of gates, not just a clean 4-way cross street.
"""

import json
import math
from pathlib import Path


def load_gates(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    gates = data["gates"]
    if len(gates) < 2:
        raise ValueError("A gates file needs at least 2 named roads")
    return gates


def save_gates(path: str, gates: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"gates": gates}, f, indent=2)


def _midpoint(gate: dict) -> tuple[float, float]:
    return ((gate["x1"] + gate["x2"]) / 2, (gate["y1"] + gate["y2"]) / 2)


def _point_to_segment_distance(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    cx, cy = x1 + t * dx, y1 + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def nearest_gate(x: float, y: float, gates: list[dict]) -> dict:
    return min(gates, key=lambda g: _point_to_segment_distance(x, y, g["x1"], g["y1"], g["x2"], g["y2"]))


def _endpoint_distance(px: float, py: float, gate: dict) -> float:
    d1 = ((px - gate["x1"]) ** 2 + (py - gate["y1"]) ** 2) ** 0.5
    d2 = ((px - gate["x2"]) ** 2 + (py - gate["y2"]) ** 2) ** 0.5
    return min(d1, d2)


def nearest_gate_with_distance(x: float, y: float, gates: list[dict]) -> tuple[dict, float]:
    """Find the nearest gate, and how confidently this point sits at its
    boundary crossing rather than somewhere along the middle of a road.

    The gate itself is still chosen by perpendicular distance to the whole
    line (the right road, even if the point is further along it). But the
    confidence distance returned is to the gate's *nearest endpoint*, not
    the whole segment: a properly short gate has both endpoints close to
    any real crossing point on it, but a gate mistakenly drawn along a
    road's length (rather than across it, right at the frame edge) has
    points in the middle sitting almost exactly on the line while still
    being far from either endpoint -- exactly the case that should be
    treated as an unreliable match.
    """
    gate = nearest_gate(x, y, gates)
    return gate, _endpoint_distance(x, y, gate)


def gate_angles(gates: list[dict]) -> dict[str, float]:
    """Angle (degrees) of each gate's midpoint around the intersection's
    centroid, in image coordinates (y increases downward)."""
    midpoints = [_midpoint(g) for g in gates]
    cx = sum(p[0] for p in midpoints) / len(midpoints)
    cy = sum(p[1] for p in midpoints) / len(midpoints)
    angles = {}
    for g, (mx, my) in zip(gates, midpoints):
        angles[g["name"]] = math.degrees(math.atan2(my - cy, mx - cx))
    return angles


def classify_turn(entry_name: str, exit_name: str, angles: dict[str, float]) -> str:
    """Straight/Left turn/Right turn/U-turn from the angular gap between the
    entry and exit gates.

    A U-turn is reported only when the vehicle exits via the same named road
    it entered from -- never just because the exit gate happens to sit at a
    similar angle to a *different* road. Otherwise, ascending angle (in this
    image-coordinate atan2 convention) runs clockwise as seen on screen,
    which corresponds to a LEFT turn in real-world driving terms (verified
    against worked examples -- e.g. entering from the Top edge, heading
    down/south, and exiting the Right edge, heading east, is a left turn for
    that driver); roughly opposite gates (~180 degrees apart) mean Straight.
    """
    if entry_name == exit_name:
        return "U-turn"
    diff = (angles[exit_name] - angles[entry_name] + 180) % 360 - 180
    if abs(diff) > 135:
        return "Straight"
    return "Left turn" if diff > 0 else "Right turn"
