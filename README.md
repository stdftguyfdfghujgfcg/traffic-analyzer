# Traffic Analyzer

Counts vehicles and turning movements at an intersection from a video. It
detects vehicles with YOLO, tracks them with OTVision, and writes an Excel
summary of counts by road and movement. A point-and-click app
(`traffic_analyzer_gui.py`) runs the whole pipeline, lets you mark roads,
save intersections, review flagged vehicles and box missed cars for training.

Built on [OTVision](https://github.com/OpenTrafficCam/OTVision) v0.7.2
(OpenTrafficCam, GPL-3.0). The `OTVision/` package here is a modified copy:
batched detection on Apple Silicon (MPS) and hardware video decoding with
AVFoundation on macOS.

Tested on macOS (Apple Silicon). The app uses macOS features (AVFoundation
decoding, notifications, iMessage); detection and tracking also work
elsewhere but that is untested.

## What you need

- macOS with Python 3.12 (`install.command` downloads Python 3.12 for you if
  it is missing).
- Everything else is in this folder, or is installed by the setup step below.

## Setup

Option A, with [uv](https://docs.astral.sh/uv/) (recommended; installs uv if
missing):

```bash
./install.command
```

Option B, with plain pip:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Either way you get a `.venv` folder inside this folder (about 1 GB; it is not
committed to git).

## Running

Start the app (or double-click `run_gui.command` in Finder):

```bash
./run_gui.command
```

Or run one or more videos from the terminal:

```bash
./analyze_traffic.sh "/path/to/video.mov" --gates "/path/to/video_gates.json"
```

Run `./analyze_traffic.sh` without arguments, or read the comment at the top
of it, for all options (`--weights`, `--site`, `--annotate`, `--traffic`, ...).

Results go into an `output` folder next to the video (or next to the
`input_videos` folder if the video is in one).

## Files

| Path | What it is |
| --- | --- |
| `traffic_analyzer_gui.py` | The app |
| `analyze_traffic.sh` | Same pipeline from the command line |
| `detect.py`, `track.py`, `convert.py` | OTVision entry points |
| `summarize_tracks.py`, `gates.py`, `report_extras.py` | Counting, road gates, Excel reports |
| `annotate_video.py` | Optional video with boxes drawn on it |
| `site_profiles.py` | Saved intersections (stored in `site_profiles/`, not committed) |
| `train_detector.py` | Fine-tunes the detector on boxes you drew in the app |
| `appearance.py`, `light_cycle_report.py` | Helpers |
| `OTVision/` | Modified OTVision package |
| `yolov8s.pt` | Default YOLO model weights (Ultralytics, AGPL-3.0) |
| `notifier/` | Small macOS helper that shows notifications with the app's name (Swift source included) |
| `user_config.otvision.yaml` | OTVision default settings |
| `pyproject.toml`, `uv.lock`, `requirements.txt` | Python dependencies |

The other model choices in the app, `yolov8n` and `yolov8m`, download from
Ultralytics automatically the first time you pick them.

## Data stays out of git

`.gitignore` keeps videos, `.otdet`/`.ottrk` files, spreadsheets, your saved
intersections, phone-notification settings, logs and the `.venv` out of the
repository.

## License

GPL-3.0, the same as OTVision (see `LICENSE`). OTVision's original README is
in `README_OTVision.md`. The YOLOv8 weights are by Ultralytics under AGPL-3.0.
