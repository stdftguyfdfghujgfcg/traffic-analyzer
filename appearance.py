"""Appearance signatures for vehicle tracks, used by summarize_tracks.py's
opt-in --appearance-video mode to tell the same car from a different one
when the tracker loses it behind another vehicle.

For each vehicle track a handful of frames are sampled. Samples where the
box overlaps another vehicle's box, touches the frame border or is blurry
are skipped. Each kept sample stores:
 - an HSV color histogram of the box, weighted toward its top part (the
   roof, from an elevated camera), and
 - a small grayscale template of the roof area.
Two sets of samples are compared by the median similarity over their pairs.
"""

import math
from collections import defaultdict

import cv2
import numpy as np

HIST_BINS = (12, 4, 4)  # H, S, V
ROOF_FRACTION = 0.45
ROOF_WEIGHT = 3.0
TEMPLATE_SIZE = (32, 16)  # w, h
MIN_BOX_PX = 24
MAX_OVERLAP = 0.10  # share of the box covered by another vehicle box
EDGE_MARGIN = 4


def _pos_box(d: dict) -> tuple[float, float, float, float]:
    return d["x"], d["y"], d["x"] + d["w"], d["y"] + d["h"]


def _overlap_share(box, others) -> float:
    x1, y1, x2, y2 = box
    area = max(1.0, (x2 - x1) * (y2 - y1))
    worst = 0.0
    for ox1, oy1, ox2, oy2 in others:
        iw = min(x2, ox2) - max(x1, ox1)
        ih = min(y2, oy2) - max(y1, oy1)
        if iw > 0 and ih > 0:
            worst = max(worst, iw * ih / area)
    return worst


def _features(frame: np.ndarray, box) -> dict | None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w_img, x2), min(h_img, y2)
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return None
    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Ignore a thin border (road showing around the car) and weight the roof.
    crop64 = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop64, cv2.COLOR_BGR2HSV)
    mask = np.zeros((64, 64), np.float32)
    mask[4:60, 6:58] = 1.0
    mask[4 : int(64 * ROOF_FRACTION), 6:58] = ROOF_WEIGHT
    h_idx = (hsv[..., 0].astype(np.int32) * HIST_BINS[0]) // 180
    s_idx = (hsv[..., 1].astype(np.int32) * HIST_BINS[1]) // 256
    v_idx = (hsv[..., 2].astype(np.int32) * HIST_BINS[2]) // 256
    flat = (h_idx * HIST_BINS[1] + s_idx) * HIST_BINS[2] + v_idx
    hist = np.bincount(flat.ravel(), weights=mask.ravel(), minlength=int(np.prod(HIST_BINS))).astype(np.float32)
    hist /= max(1e-6, hist.sum())

    roof = gray[: max(2, int((y2 - y1) * ROOF_FRACTION)), :]
    template = cv2.resize(roof, TEMPLATE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    return {"hist": hist, "template": template, "sharpness": sharpness}


def _hist_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # 1 - Bhattacharyya distance: 1 for identical histograms, 0 for disjoint.
    return 1.0 - float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def _template_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # Normalized correlation allowing a couple of px of shift; mapped to 0..1.
    inner = a[2:-2, 3:-3]
    score = float(cv2.matchTemplate(b, inner, cv2.TM_CCOEFF_NORMED).max())
    if not math.isfinite(score):
        return 0.5
    return (score + 1.0) / 2.0


def sample_similarity(a: dict, b: dict, color_weight: float) -> float:
    return color_weight * _hist_similarity(a["hist"], b["hist"]) + (1 - color_weight) * _template_similarity(
        a["template"], b["template"]
    )


class AppearanceStore:
    """Per-(track, frame) appearance samples read from the source video."""

    def __init__(self, samples: dict[tuple[int, int], dict], color_weight: float, per_side: int):
        self.samples = samples
        self.color_weight = color_weight
        self.per_side = per_side
        self.by_track: dict[int, list[int]] = defaultdict(list)
        for tid, frame in sorted(samples):
            self.by_track[tid].append(frame)

    def _pick(self, ds: list[dict], from_end: bool) -> list[dict]:
        """The sharpest few usable samples within these detections, taken
        from the end of the segment nearest the point being compared."""
        frames = {(d["track-id"], d["frame"]) for d in ds}
        found = [self.samples[k] | {"frame": k[1]} for k in frames if k in self.samples]
        if not found:
            return []
        found.sort(key=lambda s: s["frame"], reverse=from_end)
        window = found[: max(self.per_side * 3, 1)]
        window.sort(key=lambda s: -s["sharpness"])
        return window[: self.per_side]

    def similarity(self, before: list[dict], after: list[dict]) -> float | None:
        """Median similarity between the end of `before` and the start of
        `after`; None when either side has no usable (unoccluded) sample."""
        a = self._pick(before, from_end=True)
        b = self._pick(after, from_end=False)
        if not a or not b:
            return None
        return float(np.median([sample_similarity(x, y, self.color_weight) for x in a for y in b]))


def plan_samples(dets: list[dict], vehicle_classes: set[str], stride: int, edge_frames: int, frame_size) -> dict:
    """Which (track, frame) boxes to sample: every `stride`-th detection of
    each vehicle track plus every other one of its first and last
    `edge_frames`, skipping interpolated, occluded or edge-cut boxes."""
    w_img, h_img = frame_size
    by_frame: dict[int, list[dict]] = defaultdict(list)
    by_track: dict[int, list[dict]] = defaultdict(list)
    for d in dets:
        if d["class"] in vehicle_classes:
            by_frame[d["frame"]].append(d)
            by_track[d["track-id"]].append(d)

    wanted: dict[int, list[dict]] = defaultdict(list)
    for tid, ds in by_track.items():
        ds.sort(key=lambda x: x["frame"])
        n = len(ds)
        idx = set(range(0, n, stride)) | set(range(0, min(n, edge_frames), 2)) | set(range(max(0, n - edge_frames), n, 2))
        for i in sorted(idx):
            d = ds[i]
            if d.get("interpolated-detection"):
                continue
            box = _pos_box(d)
            if box[0] < EDGE_MARGIN or box[1] < EDGE_MARGIN or box[2] > w_img - EDGE_MARGIN or box[3] > h_img - EDGE_MARGIN:
                continue
            others = [_pos_box(o) for o in by_frame[d["frame"]] if o["track-id"] != tid]
            if _overlap_share(box, others) > MAX_OVERLAP:
                continue
            wanted[d["frame"]].append(d)
    return wanted


def build_store(
    video_path: str,
    dets: list[dict],
    vehicle_classes: set[str],
    frame_size,
    stride: int = 10,
    edge_frames: int = 20,
    color_weight: float = 0.6,
    per_side: int = 3,
    min_sharpness: float = 15.0,
) -> AppearanceStore:
    """Read the video once, front to back (frame numbers start at 1, as in
    OTVision's detector), decoding only the frames that have boxes to sample."""
    wanted = plan_samples(dets, vehicle_classes, stride, edge_frames, frame_size)
    samples: dict[tuple[int, int], dict] = {}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"Could not open video {video_path}")
    last = max(wanted, default=0)
    frame_num = 0
    while frame_num < last:
        if not cap.grab():
            break
        frame_num += 1
        if frame_num not in wanted:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        for d in wanted[frame_num]:
            feats = _features(frame, _pos_box(d))
            if feats is not None and feats["sharpness"] >= min_sharpness:
                samples[(d["track-id"], frame_num)] = feats
    cap.release()
    return AppearanceStore(samples, color_weight, per_side)
