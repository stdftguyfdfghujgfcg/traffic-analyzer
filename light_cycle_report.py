"""Report through-traffic car counts per traffic-light green cycle.

Automated color-reading isn't reliable on typical dashcam/pole-camera footage
(the light is too small/low-res, and can be confused with pedestrian signals).
Instead: watch the video once, note when a specific light turns green (its
first green-start time and how long it stays green), and this script
extrapolates the repeating cycle across the whole video and counts
through-traffic cars (see summarize_tracks.py) that departed during each
green window.
"""

import argparse
import bz2
import statistics
from collections import defaultdict

import ujson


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


def departure_frame(detections: list[dict], min_displacement: float) -> int | None:
    x0, y0 = detections[0]["x"], detections[0]["y"]
    for d in detections:
        disp = ((d["x"] - x0) ** 2 + (d["y"] - y0) ** 2) ** 0.5
        if disp >= min_displacement:
            return d["frame"]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ottrk", help="Path to the .ottrk file")
    parser.add_argument(
        "--green-start", type=float, required=True,
        help="Seconds into the video when this light first turns green",
    )
    parser.add_argument(
        "--green-duration", type=float, required=True,
        help="How many seconds the light stays green each cycle",
    )
    parser.add_argument(
        "--cycle-length", type=float, required=True,
        help="Total cycle length in seconds (green-start of one cycle to the next)",
    )
    parser.add_argument(
        "--label", default="light",
        help="Name for this light/direction, used in the report",
    )
    parser.add_argument(
        "--min-move-ratio", type=float, default=0.8,
        help="Car-widths of movement required to count as through-traffic (default: 0.8)",
    )
    args = parser.parse_args()

    data = load(args.ottrk)
    dets = data["data"]["detections"]
    meta = data["metadata"]["video"]
    fps = meta["recorded_fps"]
    num_frames = meta["number_of_frames"]
    video_duration = num_frames / fps

    by_track: dict[int, list[dict]] = defaultdict(list)
    for d in dets:
        by_track[d["track-id"]].append(d)
    for ds in by_track.values():
        ds.sort(key=lambda x: x["frame"])

    track_class_votes: dict[int, dict] = defaultdict(lambda: defaultdict(int))
    for d in dets:
        track_class_votes[d["track-id"]][d["class"]] += 1
    final_class = {
        tid: max(votes, key=votes.get) for tid, votes in track_class_votes.items()
    }

    car_widths = [d["w"] for d in dets if d["class"] == "car"]
    if not car_widths:
        print("No cars detected in this file.")
        return
    min_displacement = args.min_move_ratio * statistics.median(car_widths)

    # Build green windows by extrapolating the observed cycle across the video.
    windows = []
    i = 0
    while True:
        start = args.green_start + i * args.cycle_length
        if start >= video_duration:
            break
        end = min(start + args.green_duration, video_duration)
        windows.append((start, end))
        i += 1

    moving_vehicle_classes = {"car", "truck", "bus", "motorcycle", "bicycle"}
    through_traffic = []
    for tid, cls in final_class.items():
        if cls not in moving_vehicle_classes:
            continue
        ds = by_track[tid]
        if track_max_displacement(ds) < min_displacement:
            continue
        dep = departure_frame(ds, min_displacement)
        through_traffic.append((tid, cls, dep, dep / fps))

    print(f"Light/direction: {args.label}")
    print(f"Video duration: {video_duration:.1f}s ({num_frames} frames @ {fps:.1f}fps)")
    print(
        f"Cycle: green at {args.green_start:.0f}s for {args.green_duration:.0f}s, "
        f"repeating every {args.cycle_length:.0f}s -> {len(windows)} green window(s) in this video"
    )
    print()

    total_in_window = 0
    for idx, (start, end) in enumerate(windows, start=1):
        in_window = [
            (tid, cls) for tid, cls, dep, dep_s in through_traffic
            if start <= dep_s <= end
        ]
        total_in_window += len(in_window)
        print(f"Cycle {idx}: green {start:.0f}s-{end:.0f}s -> {len(in_window)} vehicle(s)")
        for tid, cls in in_window:
            print(f"    {cls} #{tid}")

    outside = [
        (tid, cls, dep_s) for tid, cls, dep, dep_s in through_traffic
        if not any(start <= dep_s <= end for start, end in windows)
    ]
    print()
    print(f"Total through-traffic during {args.label} green windows: {total_in_window}")
    print(
        f"Not during a {args.label} green window (other direction, turn phase, "
        f"or transition): {len(outside)}"
    )
    for tid, cls, dep_s in outside:
        print(f"    {cls} #{tid} at {dep_s:.1f}s")


if __name__ == "__main__":
    main()
