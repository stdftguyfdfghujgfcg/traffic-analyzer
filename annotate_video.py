"""Draw OTVision detection boxes onto a copy of the source video.

OTVision's own --write-video option re-encodes frames without drawing boxes,
so this script reads the .ottrk detections and draws them with OpenCV instead.

Vehicles that never move far from where they were first seen (parked cars,
vehicles stuck in a queue the whole clip) are drawn in gray and labeled
"parked", to match how summarize_tracks.py's through-traffic count works.
"""

import argparse
import bz2
import statistics
from collections import defaultdict

import cv2
import ujson

import gates as gates_module

GATE_COLORS = [
    (75, 25, 230), (60, 176, 60), (216, 99, 67), (49, 130, 245),
    (180, 30, 145), (240, 240, 70), (230, 50, 240), (60, 245, 210),
]

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle", "person"}
MOVING_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}

COLORS = {
    "car": (0, 200, 0),
    "truck": (0, 128, 255),
    "person": (255, 0, 255),
    "bicycle": (255, 200, 0),
    "motorcycle": (0, 255, 255),
    "bus": (0, 100, 255),
}
DEFAULT_COLOR = (128, 128, 128)
STATIONARY_COLOR = (140, 140, 140)


def load(path: str) -> dict:
    try:
        with bz2.open(path, "rt", encoding="utf-8") as f:
            return ujson.load(f)
    except OSError:
        with open(path, "r", encoding="utf-8") as f:
            return ujson.load(f)


def track_max_displacement(detections: list[dict]) -> float:
    x0, y0 = detections[0]["x"], detections[0]["y"]
    return max(((d["x"] - x0) ** 2 + (d["y"] - y0) ** 2) ** 0.5 for d in detections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to the source video")
    parser.add_argument("--ottrk", required=True, help="Path to the .ottrk file")
    parser.add_argument("--out", required=True, help="Path for the annotated output video")
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Draw every detected class, not just vehicles/people",
    )
    parser.add_argument(
        "--min-move-ratio",
        type=float,
        default=0.8,
        help="Car-widths of movement required to be drawn as through-traffic (default: 0.8)",
    )
    parser.add_argument(
        "--hide-parked",
        action="store_true",
        help="Don't draw parked/stationary vehicles at all, instead of graying them out",
    )
    parser.add_argument(
        "--gates",
        default=None,
        help="Path to a gates JSON file; if given, the named road lines are drawn on every frame",
    )
    args = parser.parse_args()
    gates = gates_module.load_gates(args.gates) if args.gates else None

    data = load(args.ottrk)
    dets = data["data"]["detections"]

    by_track: dict[int, list[dict]] = defaultdict(list)
    for d in dets:
        by_track[d["track-id"]].append(d)

    car_widths = [d["w"] for d in dets if d["class"] == "car"]
    min_displacement = args.min_move_ratio * statistics.median(car_widths) if car_widths else 0.0
    track_displacement = {
        tid: track_max_displacement(ds) for tid, ds in by_track.items()
    }

    def is_stationary(d: dict) -> bool:
        return (
            d["class"] in MOVING_VEHICLE_CLASSES
            and track_displacement[d["track-id"]] < min_displacement
        )

    by_frame = defaultdict(list)
    for d in dets:
        if args.all_classes or d["class"] in VEHICLE_CLASSES:
            if args.hide_parked and is_stationary(d):
                continue
            by_frame[d["frame"]].append(d)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(args.out, fourcc, fps, (w, h))

    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1
        for d in by_frame.get(frame_num, []):
            stationary = is_stationary(d)
            x, y, bw, bh = d["x"], d["y"], d["w"], d["h"]
            # OTVision stores x,y as the box's top-left corner, not its center
            # (despite the Detection class docstring claiming "center").
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + bw), int(y + bh)
            color = STATIONARY_COLOR if stationary else COLORS.get(d["class"], DEFAULT_COLOR)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            suffix = " (parked)" if stationary else ""
            label = f"{d['class']} #{d['track-id']} {d['confidence']:.2f}{suffix}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                frame, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
            )
        if gates is not None:
            for i, g in enumerate(gates):
                color = GATE_COLORS[i % len(GATE_COLORS)]
                gx1, gy1, gx2, gy2 = int(g["x1"]), int(g["y1"]), int(g["x2"]), int(g["y2"])
                cv2.line(frame, (gx1, gy1), (gx2, gy2), color, 3)
                mx, my = (gx1 + gx2) // 2, (gy1 + gy2) // 2
                cv2.putText(
                    frame, g["name"], (mx, max(0, my - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
                )
        writer.write(frame)
        if frame_num % 500 == 0:
            print(f"  annotating frame {frame_num}/{total}", flush=True)

    cap.release()
    writer.release()
    print(f"Wrote annotated video to {args.out}")


if __name__ == "__main__":
    main()
