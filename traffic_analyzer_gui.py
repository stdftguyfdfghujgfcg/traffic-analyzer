#!/usr/bin/env python3
"""OTVision Traffic Analyzer - simple point-and-click GUI.

Pick a video, optionally set its recording start time, and run the full
detect -> track -> summarize pipeline with one click.
"""

import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import queue
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from pathlib import Path
from datetime import datetime, timedelta

# When launched by double-clicking a .app bundle (rather than from a
# terminal), macOS gives the process a minimal PATH that won't include
# where `uv` is installed. Make sure it's findable regardless of how this
# GUI was launched.
for _extra_bin in (str(Path.home() / ".local" / "bin"), "/opt/homebrew/bin", "/usr/local/bin"):
    if _extra_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = _extra_bin + os.pathsep + os.environ.get("PATH", "")

SCRIPT_DIR = Path(__file__).resolve().parent
# The pipeline steps run with the same Python that runs this app (the
# project's .venv when started with run_gui.command), so no extra tool is
# needed at run time.
PYTHON_CMD = [sys.executable]
import sys as _sys
if str(SCRIPT_DIR) not in _sys.path:
    _sys.path.insert(0, str(SCRIPT_DIR))
import gates as gates_module
import report_extras
import site_profiles
import train_detector
VALID_NAME_RE = re.compile(r"_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.[^.]+$")
TS_FORMAT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
PROGRESS_HINTS = ("%|", "it/s]", "frames/s")

# ---------------------------------------------------------------------------
# Processing-time estimates
# ---------------------------------------------------------------------------
# Detection (YOLO) is by far the slowest step. Its speed mostly depends on the
# video's resolution. Starting values were fitted to this Mac's earlier runs
# with yolov8s: about 17 frames/s on 1080p clips and about 8 frames/s on 4K.
# After every finished run the real timings are saved to timing_history.json,
# and later estimates are scaled to match how fast this Mac actually was.
TIMING_HISTORY_PATH = SCRIPT_DIR / "timing_history.json"
# Summary data files of the most recent run (one video, or a whole queue in
# order), so "Review Flagged…" opens them even after the app was reopened.
LAST_RUN_PATH = SCRIPT_DIR / "last_run.json"
DETECT_BASE_S = 0.038       # seconds per frame, plus...
DETECT_PER_MP_S = 0.0098    # ...seconds per frame per megapixel
MODEL_SPEED_FACTOR = {"yolov8n": 0.75, "yolov8s": 1.0, "yolov8m": 1.9, "custom": 1.0}
# The detector fine-tuned on your own boxes (see train_detector.py). Same
# size as yolov8s, so the same speed.
CUSTOM_MODEL_PATH = SCRIPT_DIR / "custom_models" / "my_intersections.pt"
CUSTOM_MODEL_CHOICE = "custom (trained on your boxes)"
MODEL_CHOICES = ["yolov8n (fastest)", "yolov8s (balanced)", "yolov8m (most accurate)"]


def model_choices() -> list[str]:
    return MODEL_CHOICES + ([CUSTOM_MODEL_CHOICE] if CUSTOM_MODEL_PATH.exists() else [])


def weights_arg(weights: str) -> str:
    """What detect.py gets for a Model choice's first word."""
    return str(CUSTOM_MODEL_PATH) if weights == "custom" else weights
DEFAULT_BATCH_SIZE = 8
DEFAULT_CONFIDENCE = 0.25
IMAGE_SIZES = ["640 (default)", "960 (slower)", "1280 (much slower)"]
# Detection time relative to one frame at a time, measured on this Mac
# (a 1080p and a 4K clip, Nov 2026). Beyond 8 there was no further gain.
BATCH_SPEED_FACTOR = {1: 1.0, 2: 0.75, 4: 0.6, 8: 0.47}


def batch_speed_factor(batch_size: int) -> float:
    sizes = [b for b in BATCH_SPEED_FACTOR if b <= batch_size]
    return BATCH_SPEED_FACTOR[max(sizes)] if sizes else 1.0
ANNOTATE_BASE_S = 0.004
ANNOTATE_PER_MP_S = 0.003
POST_PER_FRAME_S = 0.0005   # tracking + summary are quick by comparison
POST_MIN_S = 15.0
DETECT_FRAMES_RE = re.compile(r"Detected frames:\s*(\d+)")
ANNOTATE_FRAMES_RE = re.compile(r"annotating frame (\d+)/(\d+)")
STEP_LABELS = {
    "detect": "Step 1/3: Detecting objects",
    "track": "Step 2/3: Tracking objects",
    "summary": "Step 3/3: Summarizing",
    "annotate": "Rendering annotated video",
}


def probe_video(path: str) -> dict | None:
    """Frame count, fps and size of a video, read from its header (fast)."""
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
    except Exception:  # noqa: BLE001 - an estimate is optional, never fatal
        return None
    if frames <= 0 or width <= 0 or height <= 0:
        return None
    return {"frames": frames, "fps": fps, "width": width, "height": height}


def load_timing_history() -> list[dict]:
    try:
        data = json.loads(TIMING_HISTORY_PATH.read_text())
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def save_timing_run(entry: dict) -> None:
    history = load_timing_history()
    history.append(entry)
    try:
        TIMING_HISTORY_PATH.write_text(json.dumps(history[-50:], indent=1))
    except OSError:
        pass


def _speed_ratio(history: list[dict], step: str) -> float:
    """How much slower (>1) or faster (<1) recent runs were than the base
    formula predicts. Median of the last 8 runs, so one odd run (say, the Mac
    went to sleep mid-run) doesn't throw the estimate off."""
    ratios = []
    for e in history[-8:]:
        actual, base = e.get(f"{step}_s"), e.get(f"{step}_base_s")
        if actual and base and actual > 0 and base > 0:
            ratios.append(actual / base)
    if not ratios:
        return 1.0
    return min(max(statistics.median(ratios), 0.25), 6.0)


def base_estimates(info: dict, model: str, annotate: bool,
                   batch_size: int = DEFAULT_BATCH_SIZE, image_size: int = 640,
                   fraction: float = 1.0) -> dict:
    """Uncalibrated per-step estimates in seconds."""
    frames = info["frames"]
    mp = info["width"] * info["height"] / 1e6
    factor = MODEL_SPEED_FACTOR.get(model, 1.0) * batch_speed_factor(batch_size)
    # The model's work grows with its input area; frames outside a chosen
    # start/end range are skipped.
    factor *= (image_size / 640) ** 2 * min(max(fraction, 0.0), 1.0)
    return {
        "detect": frames * (DETECT_BASE_S + DETECT_PER_MP_S * mp) * factor,
        "post": max(POST_MIN_S, frames * POST_PER_FRAME_S),
        "annotate": frames * (ANNOTATE_BASE_S + ANNOTATE_PER_MP_S * mp) if annotate else 0.0,
    }


def estimate_processing(info: dict, model: str, annotate: bool,
                        batch_size: int = DEFAULT_BATCH_SIZE, image_size: int = 640,
                        fraction: float = 1.0) -> dict:
    """Calibrated per-step estimates (seconds) plus the uncalibrated ones."""
    base = base_estimates(info, model, annotate, batch_size, image_size, fraction)
    history = load_timing_history()
    est = {step: secs * _speed_ratio(history, step) for step, secs in base.items()}
    est["total"] = est["detect"] + est["post"] + est["annotate"]
    est["base"] = base
    est["calibrated_runs"] = sum(1 for e in history if e.get("detect_s"))
    return est


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return "<1 min"
    minutes = (seconds + 30) // 60
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def format_clock(dt: datetime) -> str:
    text = dt.strftime("%I:%M %p").lstrip("0")
    if dt.date() != datetime.now().date():
        text = dt.strftime("%a ") + text
    return text


# ---------------------------------------------------------------------------
# Keep the Mac awake while processing
# ---------------------------------------------------------------------------
class KeepAwake:
    """Keeps the Mac from sleeping while a run is going.

    * Always: runs macOS's built-in `caffeinate`, which stops idle sleep for as
      long as this app is running. No password needed. On its own this does
      NOT survive closing the lid (unless the Mac is plugged in and connected
      to an external display).
    * Lid-closed mode: additionally runs `pmset -a disablesleep 1`, which needs
      an administrator password (macOS shows its normal password prompt). A
      small background helper switches it back (`disablesleep 0`) as soon as
      the run ends or this app quits, even if it crashes.
    """

    def __init__(self, log) -> None:
        self._log = log
        self._caffeinate: subprocess.Popen | None = None
        self._flag_path: Path | None = None

    def start(self, lid_closed: bool) -> None:
        if sys.platform != "darwin":
            self._log("Keep-awake only works on macOS; skipping.")
            return
        try:
            self._caffeinate = subprocess.Popen(
                ["caffeinate", "-i", "-m", "-s", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            self._log("Keep-awake: on (the Mac won't go to sleep by itself while this runs).")
        except OSError as exc:
            self._log(f"Keep-awake: couldn't start caffeinate ({exc}).")
        if lid_closed:
            self._start_lid_closed_mode()

    def _start_lid_closed_mode(self) -> None:
        flag_dir = Path(tempfile.mkdtemp(prefix="otvision_keepawake_"))
        self._flag_path = flag_dir / "done"
        flag = shlex.quote(str(self._flag_path))
        pid = os.getpid()
        shell = (
            "pmset -a disablesleep 1; "
            f"( while kill -0 {pid} 2>/dev/null && [ ! -e {flag} ]; do sleep 5; done; "
            "pmset -a disablesleep 0 ) >/dev/null 2>&1 &"
        )
        applescript_str = shell.replace("\\", "\\\\").replace('"', '\\"')
        prompt = "OTVision Traffic Analyzer wants to keep your Mac awake with the lid closed."
        osa = (
            f'do shell script "{applescript_str}" with prompt "{prompt}" '
            "with administrator privileges"
        )
        self._log("Keep-awake: asking for your Mac password to allow running with the lid closed…")
        try:
            result = subprocess.run(
                ["osascript", "-e", osa], capture_output=True, text=True, timeout=600,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            result = None
            self._log(f"Keep-awake: lid-closed mode failed ({exc}).")
        if result is not None and result.returncode == 0:
            self._log("Keep-awake: lid-closed mode on. You can close the lid; normal sleep "
                      "comes back automatically when the run ends.")
            if not on_ac_power():
                self._log("  Note: the Mac is on battery. Plug it in for long videos, and "
                          "don't put it in a bag while it's working (it can get hot).")
        else:
            self._flag_path = None
            if result is not None:
                self._log("Keep-awake: lid-closed mode NOT enabled (password prompt cancelled "
                          "or refused). Keep the lid open; the Mac still won't idle-sleep.")

    def stop(self) -> None:
        if self._caffeinate is not None:
            try:
                self._caffeinate.terminate()
            except OSError:
                pass
            self._caffeinate = None
        if self._flag_path is not None:
            try:
                self._flag_path.touch()
            except OSError:
                pass
            self._flag_path = None


def on_ac_power() -> bool:
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return True
    return "AC Power" in out or "Battery Power" not in out


def sleep_left_disabled() -> bool:
    """True if an earlier run's lid-closed mode was never switched back (for
    example the Mac lost power mid-run)."""
    if sys.platform != "darwin":
        return False
    try:
        out = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(re.search(r"SleepDisabled\s+1", out))

# Tracker leniency presets: (sigma_iou, t_miss_max, sigma_l).
# sigma_iou/t_miss_max control how readily a gap where a vehicle briefly goes
# undetected (occlusion, glare, a missed frame) gets bridged into the same
# track instead of starting a new one (which double-counts the same vehicle).
# sigma_l is the minimum detection confidence considered at all; raising it
# filters out low-confidence blips that would otherwise spawn spurious short
# tracks of their own.
TRAFFIC_PRESETS = {
    "Free-flowing traffic": (0.38, 51, 0.27),
    "Congested / stop-and-go": (0.20, 150, 0.27),
    "Heavy queues / long stops (recommended for intersections)": (0.10, 250, 0.34),
}


NO_SITE = "(none: settings for this video only)"
VIDEO_EXTS = (".mov", ".mp4", ".MOV", ".MP4", ".m4v", ".avi", ".mkv", ".h264")


def load_last_run() -> list[Path]:
    try:
        paths = json.loads(LAST_RUN_PATH.read_text()).get("data_files", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [Path(p) for p in paths if Path(p).exists()]


def save_last_run(paths: list[Path]) -> None:
    try:
        LAST_RUN_PATH.write_text(json.dumps({"data_files": [str(p) for p in paths]}, indent=1))
    except OSError:
        pass


def count_flagged(data_path: Path) -> int:
    """Flagged vehicles you haven't made a call on yet."""
    try:
        data = report_extras.load_data(data_path)
        xlsx = data.get("xlsx") or str(data_path).replace("_data.json", ".xlsx")
        decided = report_extras.load_review(report_extras.review_path_for(xlsx))
    except Exception:  # noqa: BLE001
        return 0
    return sum(1 for r in data["records"] if r["flags"] and not r.get("review") and r["key"] not in decided)


PHONE_SETTINGS_PATH = SCRIPT_DIR / "phone_notifications.json"
PHONE_METHODS = ["Off", "iMessage", "ntfy app"]
NTFY_TOPIC_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def load_phone_settings() -> dict:
    try:
        data = json.loads(PHONE_SETTINGS_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_phone_settings(method: str, target: str) -> None:
    try:
        PHONE_SETTINGS_PATH.write_text(json.dumps({"method": method, "target": target}, indent=1))
    except OSError:
        pass


def notify_phone(title: str, message: str, settings: dict | None = None) -> str | None:
    """Also send the notification to your phone, if that's switched on in
    Advanced settings: by iMessage (to your own number or Apple ID, using the
    Messages app on this Mac) or by the free ntfy app (ntfy.sh, a topic name
    you pick). Returns an error text, or None. Runs in the background."""
    settings = settings if settings is not None else load_phone_settings()
    method, target = settings.get("method", "Off"), (settings.get("target") or "").strip()
    if method == "Off" or not target:
        return None
    if method == "iMessage":
        script = [
            "on run argv",
            'tell application "Messages"',
            "set svc to 1st account whose service type = iMessage",
            "send (item 1 of argv) to participant (item 2 of argv) of svc",
            "end tell",
            "end run",
        ]
        cmd = ["osascript"] + [a for line in script for a in ("-e", line)] + [f"{title}: {message}", target]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return str(exc)
        if proc.returncode != 0:
            return proc.stderr.strip() or "Messages couldn't send it."
        return None
    if method == "ntfy app":
        if not NTFY_TOPIC_RE.match(target):
            return "The ntfy topic can only use letters, numbers, - and _."
        import urllib.request

        request = urllib.request.Request(
            f"https://ntfy.sh/{target}", data=message.encode("utf-8"), method="POST",
            headers={"Title": title.encode("utf-8").decode("latin-1", "ignore"), "Tags": "vertical_traffic_light"},
        )
        try:
            urllib.request.urlopen(request, timeout=20).read()
        except Exception as exc:  # noqa: BLE001
            return str(exc)
    return None


def notify_mac(title: str, message: str) -> None:
    """A macOS notification (top-right of the screen), with a sound, and the
    same message to your phone when that's switched on."""
    threading.Thread(target=notify_phone, args=(title, message), daemon=True).start()
    _notify_mac_only(title, message)


def _notify_mac_only(title: str, message: str) -> None:
    if sys.platform != "darwin":
        return
    # A small helper app with the main app's name and icon posts it, so the
    # notification shows as "OTVision Traffic Analyzer" (plain osascript would
    # say Script Editor). Its source is notifier/notify_source.swift.
    notifier = SCRIPT_DIR / "notifier" / "OTVision Traffic Analyzer.app" / "Contents" / "MacOS" / "notify"
    if notifier.exists():
        try:
            subprocess.Popen([str(notifier), title, message],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except OSError:
            pass
    script = (f"display notification {json.dumps(message)} with title {json.dumps(title)} "
              f'sound name "Glass"')
    try:
        subprocess.Popen(["osascript", "-e", script],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def find_video_for_data(data: dict, data_path: Path) -> Path | None:
    """The source video of a *_summary_data.json: it sits next to the .ottrk
    with the same name (possibly a timestamped link to the original)."""
    ottrk = Path(data.get("ottrk") or "")
    candidates = []
    if ottrk.name:
        candidates += [ottrk.with_suffix(ext) for ext in VIDEO_EXTS]
    for c in candidates:
        if c.exists():
            return c
    return None


class TrafficAnalyzerGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("OTVision Traffic Analyzer")
        root.geometry("820x880")
        root.minsize(680, 560)

        self.video_path = tk.StringVar()
        self.start_time = tk.StringVar()
        self.weights = tk.StringVar()
        self.traffic_type = tk.StringVar()
        self.min_move_ratio = tk.StringVar(value="0.8")
        self.batch_size = tk.StringVar(value=str(DEFAULT_BATCH_SIZE))
        self.show_advanced = tk.BooleanVar(value=False)
        self.confidence = tk.StringVar(value=str(DEFAULT_CONFIDENCE))
        self.image_size = tk.StringVar(value=IMAGE_SIZES[0])
        self.hw_decode = tk.BooleanVar(value=True)
        self.detect_start = tk.StringVar(value="")
        self.detect_end = tk.StringVar(value="")
        phone = load_phone_settings()
        self.phone_method = tk.StringVar(value=phone.get("method", "Off") if phone.get("method") in PHONE_METHODS else "Off")
        self.phone_target = tk.StringVar(value=phone.get("target", ""))
        self.edge_labels = tk.StringVar(value="")
        self.annotate = tk.BooleanVar(value=False)
        self.keep_awake = tk.BooleanVar(value=True)
        self.keep_awake_lid = tk.BooleanVar(value=False)
        self.site = tk.StringVar(value=NO_SITE)
        self.estimate_text = tk.StringVar(value="Pick a video to see how long processing will take.")
        self.status_text = tk.StringVar(value="")
        self._video_info_cache: dict[str, dict | None] = {}
        self.plan: dict | None = None
        self.video_info: dict | None = None
        self.step: str | None = None
        self.step_started = 0.0
        self.run_started = 0.0
        self.post_started = 0.0
        self.detect_rate_start: tuple[float, int] | None = None
        self.detect_done = 0
        self.annotate_done = 0
        self.keep_awake_ctl = KeepAwake(self._log)
        self.running = False
        self.output_dir: Path | None = None
        self.progress_line_active = False
        # Batch queue: each job is a frozen copy of the settings at the time
        # it was added (see _collect_job).
        self.jobs: list[dict] = []
        self.batch_label = ""
        self.batch_after_s = 0.0
        self.last_data_path: Path | None = None
        self.last_run_paths: list[Path] = load_last_run()

        self.log_queue: "queue.Queue[tuple]" = queue.Queue()
        self._build_ui()
        for var in (self.video_path, self.weights, self.annotate, self.batch_size,
                    self.image_size, self.detect_start, self.detect_end):
            var.trace_add("write", lambda *_: self._refresh_estimate())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll_queue)
        self.root.after(1000, self._tick)
        if sleep_left_disabled():
            self._log("Note: sleep is still turned off from an earlier run that didn't finish "
                      "cleanly. To turn normal sleep back on, run this in Terminal:\n"
                      "  sudo pmset -a disablesleep 0")

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}

        site_frm = ttk.LabelFrame(self.root, text="Intersection")
        site_frm.pack(fill="x", padx=8, pady=(8, 2))
        self.site_box = ttk.Combobox(site_frm, textvariable=self.site, state="readonly", width=40)
        self.site_box.pack(side="left", padx=4, pady=4)
        self.site_box.bind("<<ComboboxSelected>>", lambda _e: self._on_site_selected())
        ttk.Button(site_frm, text="Save Settings as Intersection…", command=self._save_site).pack(side="left", padx=4)
        ttk.Button(site_frm, text="Delete", command=self._delete_site).pack(side="left")
        self.site_hint = ttk.Label(
            self.root, foreground="gray",
            text="Pick a saved intersection to reuse its roads and settings. All its videos go into one spreadsheet.",
        )
        self.site_hint.pack(anchor="w", padx=12)
        self._reload_sites()

        frm = ttk.Frame(self.root)
        frm.pack(fill="x", **pad)
        frm.columnconfigure(1, weight=1)

        ttk.Label(frm, text="Video file:").grid(row=0, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.video_path).grid(row=0, column=1, sticky="we", padx=4)
        btn_row = ttk.Frame(frm)
        btn_row.grid(row=0, column=2)
        ttk.Button(btn_row, text="Browse…", command=self._browse).pack(side="left")
        ttk.Button(btn_row, text="Mark Roads…", command=self._open_road_marker).pack(side="left", padx=(4, 0))
        self.gates_status = ttk.Label(frm, text="", foreground="gray")
        self.gates_status.grid(row=1, column=2, sticky="w")

        ttk.Label(frm, text="Recording start time:").grid(row=1, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.start_time, width=28).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(
            frm,
            text="format: YYYY-MM-DD_HH-MM-SS  (auto-filled once you pick a video; edit if wrong)",
            foreground="gray",
        ).grid(row=2, column=1, columnspan=2, sticky="w", padx=4)

        ttk.Label(frm, text="Model:").grid(row=3, column=0, sticky="w")
        self.model_box = ttk.Combobox(
            frm, textvariable=self.weights, state="readonly",
            values=model_choices(),
            width=28,
        )
        self.model_box.current(1)
        self.model_box.grid(row=3, column=1, sticky="w", padx=4)

        ttk.Label(frm, text="Traffic type:").grid(row=4, column=0, sticky="w")
        self.traffic_box = ttk.Combobox(
            frm, textvariable=self.traffic_type, state="readonly",
            values=list(TRAFFIC_PRESETS.keys()),
            width=36,
        )
        self.traffic_box.current(2)
        self.traffic_box.grid(row=4, column=1, sticky="w", padx=4)
        ttk.Label(
            frm,
            text="Controls how readily a briefly-lost vehicle is reconnected to its\n"
                 "same track instead of being counted as a new car. If cars seem\n"
                 "double-counted, try a more lenient setting here.",
            foreground="gray",
        ).grid(row=5, column=1, columnspan=2, sticky="w", padx=4)

        ttk.Label(frm, text="Min. movement to count as traffic:").grid(row=6, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.min_move_ratio, width=8).grid(row=6, column=1, sticky="w", padx=4)
        ttk.Label(
            frm,
            text="in car-widths. Parked cars or vehicles stuck in a queue the whole\n"
                 "clip move less than this and are excluded from the traffic count.",
            foreground="gray",
        ).grid(row=7, column=1, columnspan=2, sticky="w", padx=4)

        ttk.Label(frm, text="Direction labels (optional):").grid(row=8, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.edge_labels, width=44).grid(row=8, column=1, sticky="w", padx=4)
        ttk.Label(
            frm,
            text="Only used when no roads are marked. Renames the frame's Top/Right/Bottom/Left\n"
                 "edges, e.g. Top=North,Right=East,Bottom=South,Left=West",
            foreground="gray",
        ).grid(row=9, column=1, columnspan=2, sticky="w", padx=4)



        ttk.Checkbutton(
            frm, text="Show advanced settings", variable=self.show_advanced,
            command=self._sync_advanced,
        ).grid(row=13, column=1, columnspan=2, sticky="w", padx=4, pady=(4, 0))
        self.advanced_frame = ttk.LabelFrame(frm, text="Advanced settings", padding=6)
        self.advanced_frame.grid(row=14, column=0, columnspan=3, sticky="we", pady=(4, 0))
        ttk.Label(self.advanced_frame, text="Frame batch size:").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(
            self.advanced_frame, textvariable=self.batch_size, from_=1, to=32, width=5,
        ).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(
            self.advanced_frame,
            text=f"Frames sent to the model at once (default {DEFAULT_BATCH_SIZE}). 8 is about twice as fast\n"
                 "as 1 with the same counts; higher uses more memory without being faster.\n"
                 "Use 1 to go back to the old one-frame-at-a-time behaviour.",
            foreground="gray",
        ).grid(row=1, column=0, columnspan=2, sticky="w")

        adv = self.advanced_frame
        ttk.Label(adv, text="Detection confidence:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(adv, textvariable=self.confidence, width=6).grid(row=2, column=1, sticky="w", padx=4, pady=(6, 0))
        ttk.Label(
            adv,
            text=f"0 to 1 (default {DEFAULT_CONFIDENCE}). Lower finds more faint or distant vehicles but also\n"
                 "more false ones; higher only keeps clear detections. Changes counts.",
            foreground="gray",
        ).grid(row=3, column=0, columnspan=2, sticky="w")

        ttk.Label(adv, text="Model input size:").grid(row=4, column=0, sticky="w", pady=(6, 0))
        ttk.Combobox(
            adv, textvariable=self.image_size, values=IMAGE_SIZES, state="readonly", width=18,
        ).grid(row=4, column=1, sticky="w", padx=4, pady=(6, 0))
        ttk.Label(
            adv,
            text="Each frame is shrunk to this many pixels wide for the model. Larger helps with\n"
                 "small, far-away vehicles in 4K footage: 960 takes about 2x as long, 1280 about 4x.\n"
                 "Changes counts.",
            foreground="gray",
        ).grid(row=5, column=0, columnspan=2, sticky="w")

        ttk.Label(adv, text="Only analyze (seconds):").grid(row=6, column=0, sticky="w", pady=(6, 0))
        span = ttk.Frame(adv)
        span.grid(row=6, column=1, sticky="w", padx=4, pady=(6, 0))
        ttk.Label(span, text="from").pack(side="left")
        ttk.Entry(span, textvariable=self.detect_start, width=7).pack(side="left", padx=4)
        ttk.Label(span, text="to").pack(side="left")
        ttk.Entry(span, textvariable=self.detect_end, width=7).pack(side="left", padx=4)
        ttk.Label(
            adv,
            text="Leave blank for the whole video. Handy for a quick test on part of a long clip.",
            foreground="gray",
        ).grid(row=7, column=0, columnspan=2, sticky="w")

        ttk.Checkbutton(
            adv, text="Use the Mac's hardware video decoder", variable=self.hw_decode,
        ).grid(row=8, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(
            adv,
            text="On by default and faster. Turn off only if a video fails to read or looks wrong.",
            foreground="gray",
        ).grid(row=9, column=0, columnspan=2, sticky="w")

        ttk.Checkbutton(
            adv,
            text="Also render a video with detection boxes drawn on it (slower)",
            variable=self.annotate,
        ).grid(row=10, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(
            adv,
            text="Keep this Mac awake while processing",
            variable=self.keep_awake,
            command=self._sync_keep_awake_boxes,
        ).grid(row=11, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.lid_box = ttk.Checkbutton(
            adv,
            text="…even with the lid closed (asks for your Mac password once per run)",
            variable=self.keep_awake_lid,
        )
        self.lid_box.grid(row=12, column=0, columnspan=2, sticky="w", padx=(20, 0))

        ttk.Label(adv, text="Send notifications to my phone:").grid(row=13, column=0, sticky="w", pady=(8, 0))
        phone_row = ttk.Frame(adv)
        phone_row.grid(row=13, column=1, sticky="w", padx=4, pady=(8, 0))
        ttk.Combobox(phone_row, textvariable=self.phone_method, values=PHONE_METHODS,
                     state="readonly", width=10).pack(side="left")
        ttk.Entry(phone_row, textvariable=self.phone_target, width=26).pack(side="left", padx=4)
        ttk.Button(phone_row, text="Send test", command=self._test_phone).pack(side="left")
        self.phone_hint = ttk.Label(adv, foreground="gray", justify="left", text="")
        self.phone_hint.grid(row=14, column=0, columnspan=2, sticky="w")
        for var in (self.phone_method, self.phone_target):
            var.trace_add("write", lambda *_: self._phone_changed())
        self._phone_changed()
        self._sync_advanced()

        ttk.Label(frm, text="Estimated time:").grid(row=15, column=0, sticky="nw", pady=(6, 0))
        ttk.Label(frm, textvariable=self.estimate_text, foreground="#1f5fa8").grid(
            row=15, column=1, columnspan=2, sticky="w", padx=4, pady=(6, 0)
        )

        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(fill="x", **pad)
        self.run_btn = ttk.Button(btn_frame, text="Run Analysis", command=self._on_run)
        self.run_btn.pack(side="left")
        self.add_btn = ttk.Button(btn_frame, text="Add to Queue", command=self._on_add_to_queue)
        self.add_btn.pack(side="left", padx=(8, 0))
        self.run_queue_btn = ttk.Button(btn_frame, text="Run Queue (0)", command=self._on_run_queue, state="disabled")
        self.run_queue_btn.pack(side="left", padx=(4, 0))
        self.review_btn = ttk.Button(btn_frame, text="Review Flagged…", command=self._open_review)
        self.review_btn.pack(side="left", padx=(8, 0))
        self.train_btn = ttk.Button(btn_frame, text="Train Detector…", command=self._open_training)
        self.train_btn.pack(side="left", padx=(4, 0))
        self.open_btn = ttk.Button(
            btn_frame, text="Open Output Folder", command=self._open_output, state="disabled"
        )
        self.open_btn.pack(side="left", padx=8)

        prog_frame = ttk.Frame(self.root)
        prog_frame.pack(fill="x", padx=8, pady=(0, 4))
        self.progress = ttk.Progressbar(prog_frame, mode="determinate", maximum=100)
        self.progress.pack(fill="x")
        ttk.Label(prog_frame, textvariable=self.status_text).pack(anchor="w")

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        log_tab = ttk.Frame(self.tabs)
        self.tabs.add(log_tab, text="Log")
        self.log = scrolledtext.ScrolledText(log_tab, height=12, font=("Menlo", 11), state="disabled")
        self.log.pack(fill="both", expand=True)
        res_tab = ttk.Frame(self.tabs)
        self.tabs.add(res_tab, text="Results")
        self.results = scrolledtext.ScrolledText(res_tab, height=8, font=("Menlo", 12), state="disabled")
        self.results.pack(fill="both", expand=True)
        q_tab = ttk.Frame(self.tabs)
        self.tabs.add(q_tab, text="Queue (0)")
        self.queue_tab = q_tab
        ttk.Label(
            q_tab, foreground="gray",
            text="Videos waiting to run, each with the settings it had when you added it. "
                 "Run Queue processes them one after another (good for overnight).",
            wraplength=740,
        ).pack(anchor="w", pady=(4, 2))
        self.queue_list = tk.Listbox(q_tab, height=8, font=("Menlo", 11))
        self.queue_list.pack(fill="both", expand=True)
        q_btns = ttk.Frame(q_tab)
        q_btns.pack(fill="x", pady=4)
        ttk.Button(q_btns, text="Remove Selected", command=self._queue_remove).pack(side="left")
        ttk.Button(q_btns, text="Move Up", command=lambda: self._queue_move(-1)).pack(side="left", padx=4)
        ttk.Button(q_btns, text="Move Down", command=lambda: self._queue_move(1)).pack(side="left")
        ttk.Button(q_btns, text="Clear", command=self._queue_clear).pack(side="left", padx=4)
        ttk.Button(q_btns, text="Add Several Videos…", command=self._queue_add_many).pack(side="right")

    def _sync_keep_awake_boxes(self) -> None:
        if self.keep_awake.get():
            self.lid_box.state(["!disabled"])
        else:
            self.keep_awake_lid.set(False)
            self.lid_box.state(["disabled"])

    # ------------------------------------------------------- intersections
    def _current_site(self) -> str | None:
        name = self.site.get()
        return None if not name or name == NO_SITE else name

    def _reload_sites(self, select: str | None = None) -> None:
        names = site_profiles.list_sites()
        self.site_box.configure(values=[NO_SITE] + names)
        if select and select in names:
            self.site.set(select)
        elif self.site.get() not in names:
            self.site.set(NO_SITE)

    def _sync_advanced(self) -> None:
        if self.show_advanced.get():
            self.advanced_frame.grid()
        else:
            self.advanced_frame.grid_remove()

    def _phone_changed(self) -> None:
        method = self.phone_method.get()
        save_phone_settings(method, self.phone_target.get().strip())
        self.phone_hint.configure(text={
            "Off": "Pick iMessage or the ntfy app to also get the notifications on your phone.",
            "iMessage": "Type your own phone number or Apple ID email. Sent with the Messages app on this Mac\n"
                        "(the first time, macOS asks to let the analyzer control Messages).",
            "ntfy app": "Install the free ntfy app on your phone, subscribe to a topic name only you know\n"
                        "(e.g. otvision-yourname-7k2p), and type that same name here.",
        }[method])

    def _test_phone(self) -> None:
        settings = {"method": self.phone_method.get(), "target": self.phone_target.get().strip()}
        if settings["method"] == "Off" or not settings["target"]:
            messagebox.showinfo("Phone notifications", "Pick iMessage or ntfy app and fill in the box next to it first.")
            return

        def run() -> None:
            error = notify_phone("OTVision Traffic Analyzer", "Test: phone notifications work.", settings)
            self.root.after(0, lambda: (messagebox.showerror("Couldn't send", error) if error
                                        else messagebox.showinfo("Sent", "Test sent. Check your phone.")))

        threading.Thread(target=run, daemon=True).start()

    def _image_size_value(self) -> int:
        return int(self.image_size.get().split()[0])

    def _detect_range(self) -> tuple[int | None, int | None] | None:
        """(start, end) in whole seconds, None for blank; None if invalid."""
        out = []
        for var in (self.detect_start, self.detect_end):
            text = var.get().strip()
            if not text:
                out.append(None)
                continue
            try:
                value = int(float(text))
            except ValueError:
                return None
            if value < 0:
                return None
            out.append(value)
        if out[0] is not None and out[1] is not None and out[1] <= out[0]:
            return None
        return out[0], out[1]

    def _range_fraction(self, info: dict) -> float:
        rng = self._detect_range()
        if not rng or not info.get("fps"):
            return 1.0
        length = info["frames"] / info["fps"]
        start = rng[0] or 0
        end = min(rng[1], length) if rng[1] is not None else length
        return max(end - start, 0) / length if length else 1.0

    def _batch_size_value(self) -> int | None:
        try:
            value = int(self.batch_size.get().strip())
        except ValueError:
            return None
        return value if 1 <= value <= 64 else None

    def _current_settings(self) -> dict:
        return {
            "model": self.weights.get(),
            "traffic": self.traffic_type.get(),
            "min_move_ratio": self.min_move_ratio.get(),
            "edge_labels": self.edge_labels.get(),
            "annotate": bool(self.annotate.get()),
            "confidence": self.confidence.get(),
            "image_size": self.image_size.get(),
        }

    def _on_site_selected(self) -> None:
        name = self._current_site()
        if name:
            profile = site_profiles.load_site(name) or {}
            s = profile.get("settings", {})
            if s.get("model") in self.model_box.cget("values"):
                self.weights.set(s["model"])
            if s.get("traffic") in TRAFFIC_PRESETS:
                self.traffic_type.set(s["traffic"])
            if s.get("min_move_ratio"):
                self.min_move_ratio.set(s["min_move_ratio"])
            self.edge_labels.set(s.get("edge_labels", ""))
            self.annotate.set(bool(s.get("annotate", False)))
            if self.annotate.get():
                # Don't hide a setting that's switched on.
                self.show_advanced.set(True)
                self._sync_advanced()
            self.confidence.set(s.get("confidence", str(DEFAULT_CONFIDENCE)))
            if s.get("image_size") in IMAGE_SIZES:
                self.image_size.set(s["image_size"])
            else:
                self.image_size.set(IMAGE_SIZES[0])
            self._refresh_site_hint()
        else:
            self.site_hint.configure(
                text="Pick a saved intersection to reuse its roads and settings. All its videos go into one spreadsheet."
            )
        self._update_gates_status()

    def _refresh_site_hint(self) -> None:
        name = self._current_site()
        if not name:
            return
        profile = site_profiles.load_site(name) or {}
        n = len(profile.get("data_files", []))
        wb = profile.get("workbook")
        self.site_hint.configure(
            text=f"Using {name}'s roads and settings. {n} video(s) so far"
                 + (f", in “{Path(wb).name}”." if wb else ".")
        )

    def _save_site(self) -> None:
        from tkinter import simpledialog

        current = self._current_site()
        name = simpledialog.askstring(
            "Save intersection",
            "Name for this intersection (e.g. Main St & 1st Ave):",
            initialvalue=current or "", parent=self.root,
        )
        if not name or not name.strip():
            return
        name = name.strip()
        existing = site_profiles.load_site(name)
        if existing and name != current and not messagebox.askyesno(
            "Replace settings?", f"'{name}' already exists. Replace its settings with the current ones?"
        ):
            return
        video = self.video_path.get().strip()
        gates_src = None
        size = None
        if current and current != name:
            gates_src = site_profiles.gates_path(current)
            size = (site_profiles.load_site(current) or {}).get("video_size")
        elif not existing and video and self._gates_path_for_video(video).exists():
            gates_src = self._gates_path_for_video(video)
            info = self._get_video_info(video)
            size = (info["width"], info["height"]) if info else None
        site_profiles.new_site(name, self._current_settings(), gates_src, size)
        self._reload_sites(select=name)
        self._on_site_selected()
        if not site_profiles.gates_path(name).exists():
            messagebox.showinfo(
                "Saved", f"Saved '{name}'. Use Mark Roads… to draw its roads; they'll be reused for every video here."
            )

    def _delete_site(self) -> None:
        name = self._current_site()
        if not name:
            return
        if messagebox.askyesno(
            "Delete intersection",
            f"Remove '{name}' from the list? Its spreadsheets stay where they are, and its saved roads "
            "are kept in site_profiles/_deleted in case you need them back.",
        ):
            site_profiles.delete_site(name)
            self._reload_sites()
            self._on_site_selected()

    # ----------------------------------------------------------- estimates
    def _get_video_info(self, video: str) -> dict | None:
        if video not in self._video_info_cache:
            self._video_info_cache[video] = probe_video(video) if os.path.isfile(video) else None
        return self._video_info_cache[video]

    def _refresh_estimate(self) -> None:
        if self.running:
            return
        video = self.video_path.get().strip()
        if not video:
            self.estimate_text.set("Pick a video to see how long processing will take.")
            return
        info = self._get_video_info(video)
        if not info:
            self.estimate_text.set("Can't read this video's length, so no estimate.")
            return
        model = (self.weights.get().split() or ["yolov8s"])[0]
        est = estimate_processing(info, model, self.annotate.get(),
                                  self._batch_size_value() or DEFAULT_BATCH_SIZE,
                                  self._image_size_value(), self._range_fraction(info))
        finish = datetime.now() + timedelta(seconds=est["total"])
        clip = f"{info['frames'] / info['fps'] / 60:.1f} min clip, " if info["fps"] else ""
        basis = (f"based on {est['calibrated_runs']} earlier run(s) on this Mac"
                 if est["calibrated_runs"] else "rough guess until the first run finishes")
        self.estimate_text.set(
            f"about {format_duration(est['total'])} (done around {format_clock(finish)} if started now)\n"
            f"{clip}{info['frames']:,} frames at {info['width']}×{info['height']}; {basis}"
        )

    def _on_close(self) -> None:
        if self.running and not messagebox.askyesno(
            "Analysis still running", "An analysis is still running. Quit anyway?"
        ):
            return
        self.keep_awake_ctl.stop()
        self.root.destroy()

    def _remaining_seconds(self, now: float) -> float | None:
        plan = self.plan
        if not plan or not self.step:
            return None
        in_step = now - self.step_started
        frames = self.video_info["frames"] if self.video_info else 0
        if self.step == "detect":
            left = max(plan["detect"] - in_step, 0)
            if self.detect_rate_start and frames:
                t0, f0 = self.detect_rate_start
                if self.detect_done - f0 >= 100 and now - t0 >= 10:
                    rate = (self.detect_done - f0) / (now - t0)
                    left = max(frames - self.detect_done, 0) / rate
            return left + plan["post"] + plan["annotate"]
        if self.step in ("track", "summary"):
            return max(plan["post"] - (now - self.post_started), 3) + plan["annotate"]
        if self.step == "annotate":
            left = max(plan["annotate"] - in_step, 0)
            if self.annotate_done >= 500 and in_step >= 5 and frames:
                rate = self.annotate_done / in_step
                left = max(frames - self.annotate_done, 0) / rate
            return left
        return None

    def _tick(self) -> None:
        if self.running and self.step:
            now = time.monotonic()
            remaining = self._remaining_seconds(now)
            elapsed = now - self.run_started
            label = STEP_LABELS.get(self.step, self.step)
            if self.step == "detect" and self.video_info and self.detect_done:
                pct = min(100, 100 * self.detect_done / self.video_info["frames"])
                label += f" ({pct:.0f}%)"
            parts = [self.batch_label + label if self.batch_label else label]
            if remaining is not None:
                remaining += self.batch_after_s
                finish = datetime.now() + timedelta(seconds=remaining)
                parts.append(f"about {format_duration(remaining)} left, done around {format_clock(finish)}")
                self.progress["value"] = 100 * elapsed / max(elapsed + remaining, 1)
            parts.append(f"{format_duration(elapsed)} elapsed")
            self.status_text.set("  ·  ".join(parts))
        self.root.after(1000, self._tick)

    # --------------------------------------------------------- video/gates
    def _browse(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a traffic video",
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.h264 *.m4v"), ("All files", "*.*")],
        )
        if not path:
            return
        self.video_path.set(path)
        try:
            mtime = os.path.getmtime(path)
            self.start_time.set(datetime.fromtimestamp(mtime).strftime("%Y-%m-%d_%H-%M-%S"))
        except OSError:
            pass
        self._update_gates_status()

    def _gates_path_for_video(self, video: str) -> Path:
        p = Path(video)
        return p.parent / f"{p.stem}_gates.json"

    def _gates_path_for(self, video: str) -> Path:
        """Where Mark Roads saves: the intersection's roads when one is
        picked, otherwise a file next to the video."""
        site = self._current_site()
        if site:
            return site_profiles.gates_path(site)
        return self._gates_path_for_video(video)

    def _resolve_gates(self, video: str, site: str | None) -> str:
        """Gates file to use for a run ('' for none)."""
        if site:
            info = self._get_video_info(video)
            p = site_profiles.gates_for_video(site, (info["width"], info["height"]) if info else None)
            return str(p) if p else ""
        p = self._gates_path_for_video(video)
        return str(p) if p.exists() else ""

    def _update_gates_status(self) -> None:
        video = self.video_path.get().strip()
        site = self._current_site()
        if site:
            text = "Roads from intersection ✓" if site_profiles.gates_path(site).exists() else "Intersection has no roads yet"
        elif video and self._gates_path_for_video(video).exists():
            text = "Roads marked ✓"
        else:
            text = ""
        self.gates_status.configure(text=text)

    def _open_road_marker(self) -> None:
        video = self.video_path.get().strip()
        if not video:
            messagebox.showerror("Missing video", "Choose a video file first (its picture is used to draw on).")
            return
        if not os.path.isfile(video):
            messagebox.showerror("Not found", f"Can't find file:\n{video}")
            return
        site = self._current_site()
        if site:
            gates_path = site_profiles.gates_for_video(site, None) or site_profiles.gates_path(site)
            info = self._get_video_info(video)
            drawn = (site_profiles.load_site(site) or {}).get("video_size")
            if info and drawn and list(drawn) != [info["width"], info["height"]]:
                messagebox.showinfo(
                    "Different video size",
                    f"{site}'s roads were drawn on a {drawn[0]}×{drawn[1]} video and this one is "
                    f"{info['width']}×{info['height']}. If you edit them here, they'll be saved for this size.",
                )
                scaled = site_profiles.gates_for_video(site, (info["width"], info["height"]))
                if scaled:
                    gates_path = scaled

            def saved() -> None:
                if Path(gates_path) != site_profiles.gates_path(site):
                    site_profiles.gates_path(site).write_text(Path(gates_path).read_text(encoding="utf-8"), encoding="utf-8")
                if info:
                    site_profiles.set_gates_video_size(site, (info["width"], info["height"]))
                self._update_gates_status()

            RoadMarkerWindow(self.root, video, Path(gates_path), on_saved=saved,
                             save_to=site_profiles.gates_path(site), title=f"Mark Roads: {site}")
        else:
            RoadMarkerWindow(self.root, video, self._gates_path_for_video(video), on_saved=self._update_gates_status)

    def _open_output(self) -> None:
        if self.output_dir:
            subprocess.run(["open", str(self.output_dir)])

    def _open_review(self) -> None:
        """Open the flagged vehicles of the most recent run: the last video,
        or every video of the last queue in queue order. Only if there has
        never been a run does it ask for a file."""
        paths = [p for p in self.last_run_paths if p.exists()] or load_last_run()
        if not paths:
            chosen = filedialog.askopenfilename(
                title="No recent run found. Choose a summary's data file (…_summary_data.json in the output folder)",
                filetypes=[("Summary data", "*_data.json"), ("All files", "*.*")],
            )
            if not chosen:
                return
            paths = [Path(chosen)]
        ReviewWindow(self.root, paths, log=self._log)

    def _open_training(self) -> None:
        TrainingWindow(self.root, self)

    # ---------------------------------------------------------------- log
    def _append_log(self, text: str, is_progress: bool) -> None:
        self.log.configure(state="normal")
        if is_progress and self.progress_line_active:
            self.log.delete("end-2l", "end-1l")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")
        self.progress_line_active = is_progress

    def _set_results(self, text: str, append: bool = False) -> None:
        self.results.configure(state="normal")
        if not append:
            self.results.delete("1.0", "end")
        self.results.insert("end", text)
        self.results.configure(state="disabled")

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.log_queue.get_nowait()
                if kind == "log":
                    text, is_progress = payload
                    self._track_progress(text)
                    self._append_log(text, is_progress)
                elif kind == "step":
                    name, started = payload
                    self.step = name
                    self.step_started = started
                    if name == "track":
                        self.post_started = started
                elif kind == "job":
                    # A new video is starting (single run or one of a batch).
                    info, plan, label, after_s = payload
                    self.video_info, self.plan = info, plan
                    self.batch_label, self.batch_after_s = label, after_s
                    self.step = None
                    self.detect_rate_start = None
                    self.detect_done = 0
                    self.annotate_done = 0
                elif kind == "results":
                    self._set_results(payload[0], append=payload[1])
                elif kind == "run-start":
                    self.last_run_paths = []
                    save_last_run(self.last_run_paths)
                elif kind == "data":
                    self.last_data_path = payload
                    self.last_run_paths.append(payload)
                    save_last_run(self.last_run_paths)
                    flagged = count_flagged(payload)
                    if flagged and self.batch_label:  # a single run notifies when it's done
                        video = payload.name.replace("_summary_data.json", "")
                        notify_mac("Frames to check",
                                   f"{flagged} vehicle(s) flagged in {video}. "
                                   "Open the Traffic Analyzer and click Review Flagged.")
                elif kind == "queue-done":
                    self._queue_mark(payload)
                elif kind == "done":
                    self._on_finished(payload)
                elif kind == "error":
                    self._on_error(payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _track_progress(self, text: str) -> None:
        now = time.monotonic()
        if self.step == "detect":
            m = DETECT_FRAMES_RE.search(text)
            if m:
                self.detect_done = int(m.group(1))
                # Measure speed from the first progress line, after the model
                # has loaded, so start-up time doesn't skew it.
                if self.detect_rate_start is None:
                    self.detect_rate_start = (now, self.detect_done)
        elif self.step == "annotate":
            m = ANNOTATE_FRAMES_RE.search(text)
            if m:
                self.annotate_done = int(m.group(1))

    # ----------------------------------------------------------- run setup
    def _collect_job(self, video: str | None = None, start_time: str | None = None) -> dict | None:
        """Freeze the current settings into a job, or show an error and
        return None."""
        video = (video if video is not None else self.video_path.get()).strip()
        start_time = (start_time if start_time is not None else self.start_time.get()).strip()
        if not video:
            messagebox.showerror("Missing video", "Choose a video file first.")
            return None
        if not os.path.isfile(video):
            messagebox.showerror("Not found", f"Can't find file:\n{video}")
            return None
        if start_time and not TS_FORMAT_RE.match(start_time):
            messagebox.showerror(
                "Bad timestamp format",
                "Recording start time must look like:\n2025-03-20_08-00-00",
            )
            return None
        try:
            min_move_ratio = float(self.min_move_ratio.get().strip())
        except ValueError:
            messagebox.showerror("Bad value", "Min. movement to count as traffic must be a number.")
            return None
        batch_size = self._batch_size_value()
        if batch_size is None:
            messagebox.showerror("Bad value", "Frame batch size must be a whole number from 1 to 64.")
            return None
        try:
            confidence = float(self.confidence.get().strip())
            if not 0 < confidence < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Bad value", "Detection confidence must be a number between 0 and 1.")
            return None
        detect_range = self._detect_range()
        if detect_range is None:
            messagebox.showerror(
                "Bad value",
                "'Only analyze' needs whole seconds, with 'to' after 'from' (or leave them blank).",
            )
            return None
        site = self._current_site()
        weights = self.weights.get().split()[0]
        sigma_iou, t_miss_max, sigma_l = TRAFFIC_PRESETS[self.traffic_type.get()]
        info = self._get_video_info(video)
        annotate = bool(self.annotate.get())
        return {
            "video": video,
            "start_time": start_time,
            "weights": weights,
            "sigma_iou": sigma_iou, "t_miss_max": t_miss_max, "sigma_l": sigma_l,
            "min_move_ratio": min_move_ratio,
            "edge_labels": self.edge_labels.get().strip(),
            "gates_path": self._resolve_gates(video, site),
            "annotate": annotate,
            "site": site,
            "info": info,
            "batch_size": batch_size,
            "confidence": confidence,
            "image_size": self._image_size_value(),
            "hw_decode": bool(self.hw_decode.get()),
            "detect_start": detect_range[0],
            "detect_end": detect_range[1],
            "plan": estimate_processing(
                info, weights, annotate, batch_size, self._image_size_value(),
                self._range_fraction(info),
            ) if info else None,
        }

    def _prepare_run_ui(self) -> None:
        self.run_started = time.monotonic()
        self.post_started = self.run_started
        self.progress["value"] = 0
        self.status_text.set("Starting…")
        self.running = True
        for b in (self.run_btn, self.run_queue_btn, self.open_btn):
            b.configure(state="disabled")
        self._set_results("")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.progress_line_active = False
        self.tabs.select(0)

    def _on_run(self) -> None:
        if self.running:
            return
        job = self._collect_job()
        if job is None:
            return
        self._prepare_run_ui()
        threading.Thread(
            target=self._run_jobs, args=([job], self.keep_awake.get(),
                                         self.keep_awake.get() and self.keep_awake_lid.get()),
            daemon=True,
        ).start()

    # --------------------------------------------------------------- queue
    def _queue_text(self, job: dict) -> str:
        est = format_duration(job["plan"]["total"]) if job.get("plan") else "?"
        where = job["site"] or ("roads marked" if job["gates_path"] else "no roads marked")
        state = job.get("state", "waiting")
        return f"[{state}] {Path(job['video']).name}  ·  {where}  ·  {job['weights']}  ·  ~{est}"

    def _queue_refresh(self) -> None:
        self.queue_list.delete(0, "end")
        for job in self.jobs:
            self.queue_list.insert("end", self._queue_text(job))
        waiting = [j for j in self.jobs if j.get("state", "waiting") == "waiting"]
        self.tabs.tab(self.queue_tab, text=f"Queue ({len(waiting)})")
        total = sum(j["plan"]["total"] for j in waiting if j.get("plan"))
        self.run_queue_btn.configure(
            text=f"Run Queue ({len(waiting)})" + (f", ~{format_duration(total)}" if total else ""),
            state="normal" if waiting and not self.running else "disabled",
        )

    def _on_add_to_queue(self) -> None:
        job = self._collect_job()
        if job is None:
            return
        if not job["gates_path"] and not messagebox.askyesno(
            "No roads marked",
            "This video has no roads marked, so turning movements will be guessed from the frame edges. Add it anyway?",
        ):
            return
        self.jobs.append(job)
        self._queue_refresh()
        self.tabs.select(self.queue_tab)
        self.status_text.set(f"Added {Path(job['video']).name} to the queue.")

    def _queue_add_many(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Choose videos to queue (they use the settings shown above)",
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.h264 *.m4v"), ("All files", "*.*")],
        )
        added = 0
        for p in paths:
            try:
                st = datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d_%H-%M-%S")
            except OSError:
                st = ""
            job = self._collect_job(video=p, start_time=st)
            if job is not None:
                self.jobs.append(job)
                added += 1
        self._queue_refresh()
        if added:
            no_roads = sum(1 for j in self.jobs[-added:] if not j["gates_path"])
            msg = f"Added {added} video(s). Start times come from each file's date; check them in the log."
            if no_roads:
                msg += (f"\n\n{no_roads} of them have no roads marked. Pick an intersection first "
                        "so they all use its roads.")
            messagebox.showinfo("Queued", msg)

    def _queue_remove(self) -> None:
        sel = self.queue_list.curselection()
        if sel and self.jobs[sel[0]].get("state", "waiting") != "running":
            del self.jobs[sel[0]]
            self._queue_refresh()

    def _queue_move(self, delta: int) -> None:
        sel = self.queue_list.curselection()
        if not sel:
            return
        i, j = sel[0], sel[0] + delta
        if 0 <= j < len(self.jobs):
            self.jobs[i], self.jobs[j] = self.jobs[j], self.jobs[i]
            self._queue_refresh()
            self.queue_list.selection_set(j)

    def _queue_clear(self) -> None:
        if self.running:
            self.jobs = [j for j in self.jobs if j.get("state") == "running"]
        else:
            self.jobs = []
        self._queue_refresh()

    def _queue_mark(self, payload: tuple) -> None:
        job_id, state = payload
        for j in self.jobs:
            if id(j) == job_id:
                j["state"] = state
        self._queue_refresh()

    def _on_run_queue(self) -> None:
        if self.running:
            return
        waiting = [j for j in self.jobs if j.get("state", "waiting") == "waiting"]
        if not waiting:
            return
        self._prepare_run_ui()
        threading.Thread(
            target=self._run_jobs, args=(waiting, self.keep_awake.get(),
                                         self.keep_awake.get() and self.keep_awake_lid.get()),
            daemon=True,
        ).start()

    # ------------------------------------------------------------ pipeline
    def _log(self, text: str) -> None:
        is_progress = any(h in text for h in PROGRESS_HINTS)
        self.log_queue.put(("log", (text, is_progress)))

    def _run(self, cmd: list[str], cwd: Path, env: dict | None = None) -> str:
        prefix = "".join(f"{k}={v} " for k, v in (env or {}).items())
        self._log(f"$ {prefix}{' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env={**os.environ, **env} if env else None,
        )
        output_lines = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            output_lines.append(line)
            self._log(line)
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
        return "\n".join(output_lines)

    def _run_jobs(self, jobs: list[dict], keep_awake: bool, keep_awake_lid: bool) -> None:
        """Run one or more videos in a row (worker thread)."""
        batch = len(jobs) > 1
        failures: list[str] = []
        done_data: list[tuple[dict, Path]] = []
        output_dir: Path | None = None
        self.log_queue.put(("run-start", None))
        try:
            if keep_awake:
                self.keep_awake_ctl.start(lid_closed=keep_awake_lid)
            total = sum(j["plan"]["total"] for j in jobs if j.get("plan"))
            if total:
                finish = datetime.now() + timedelta(seconds=total)
                self._log(f"Estimated processing time: about {format_duration(total)} "
                          f"(done around {format_clock(finish)}).")
            for n, job in enumerate(jobs):
                job["keep_awake"] = keep_awake
                after = sum(j["plan"]["total"] for j in jobs[n + 1:] if j.get("plan"))
                label = f"Video {n + 1} of {len(jobs)}: " if batch else ""
                self.log_queue.put(("job", (job.get("info"), job.get("plan"), label, after)))
                if batch:
                    self.log_queue.put(("queue-done", (id(job), "running")))
                    self._log(f"\n######## Video {n + 1} of {len(jobs)}: {Path(job['video']).name} ########")
                try:
                    output_dir, data_path = self._process_video(job, append_results=batch)
                    if data_path is not None:
                        done_data.append((job, data_path))
                        self.log_queue.put(("data", data_path))
                    if batch:
                        self.log_queue.put(("queue-done", (id(job), "done")))
                except Exception as exc:  # noqa: BLE001 - keep going with the next video
                    if not batch:
                        raise
                    failures.append(f"{Path(job['video']).name}: {exc}")
                    self._log(f"\nERROR on {Path(job['video']).name}: {exc}\nGoing on with the next video.")
                    self.log_queue.put(("queue-done", (id(job), "failed")))
            if batch:
                self._combine_batch(done_data)
            if failures:
                self._log("\nThese videos failed:\n  " + "\n  ".join(failures))
            self.log_queue.put(("done", (output_dir, len(jobs), failures)))
        except Exception as exc:  # noqa: BLE001 - surface any failure to the GUI
            self.log_queue.put(("error", str(exc)))
        finally:
            if keep_awake:
                # Stay awake a little longer so the "done" notification can
                # reach your phone before a closed-lid Mac goes to sleep.
                time.sleep(30)
            self.keep_awake_ctl.stop()

    def _combine_batch(self, done_data: list[tuple[dict, Path]]) -> None:
        """After a batch: videos without an intersection that share an output
        folder get one combined workbook. (Intersection videos already went
        into their intersection's workbook as each one finished.)"""
        groups: dict[Path, list[Path]] = {}
        for job, data_path in done_data:
            if not job.get("site"):
                groups.setdefault(data_path.parent, []).append(data_path)
        for out_dir, paths in groups.items():
            if len(paths) < 2:
                continue
            out = out_dir / f"Batch {datetime.now().strftime('%Y-%m-%d %H-%M')} - combined.xlsx"
            try:
                for w in report_extras.combine(paths, out, "Batch run (videos without an intersection)"):
                    self._log(w)
                self._log(f"Combined workbook for this batch: {out}")
            except Exception as exc:  # noqa: BLE001
                self._log(f"Couldn't build the combined workbook: {exc}")

    def _process_video(self, job: dict, append_results: bool = False) -> tuple[Path, Path | None]:
        """detect -> track -> summarize (-> annotate) for one video.
        Returns (output folder, per-vehicle data file or None)."""
        timings: dict[str, float] = {}
        video, start_time = job["video"], job["start_time"]
        weights, gates_path, annotate = job["weights"], job["gates_path"], job["annotate"]
        min_move_ratio = job["min_move_ratio"]
        video_path = Path(video).resolve()
        directory = video_path.parent
        basename = video_path.name

        if VALID_NAME_RE.search(basename):
            video_to_process = video_path
            self._log(f"Filename already has a valid timestamp: {basename}")
        else:
            if not start_time:
                mtime = os.path.getmtime(video_path)
                start_time = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d_%H-%M-%S")
                self._log(f"No start time given; using the file's modified time: {start_time}")
            stem = video_path.stem
            ext = video_path.suffix
            link_name = f"{stem}_{start_time}{ext}"
            link_path = directory / link_name
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            os.symlink(basename, link_path)
            video_to_process = link_path
            self._log(f"Created symlink: {link_name} -> {basename}")
        if job.get("site"):
            self._log(f"Intersection: {job['site']}" + (f" (roads: {Path(gates_path).name})" if gates_path else " (no roads marked yet)"))

        otdet_path = video_to_process.with_suffix(".otdet")
        ottrk_path = video_to_process.with_suffix(".ottrk")

        # Spreadsheet + rendered video both go into a shared "output"
        # folder. If the video lives in an "input_videos" folder,
        # "output" is created as its sibling; otherwise "output" is
        # created right next to the video.
        if directory.name.lower() == "input_videos":
            output_dir = directory.parent / "output"
        else:
            output_dir = directory / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        xlsx_path = output_dir / f"{video_to_process.stem}_summary.xlsx"

        self._log("\n== Step 1/3: Detecting objects ==")
        t = self._start_step("detect")
        self._run(
            [*PYTHON_CMD, "detect.py", "--paths", str(video_to_process),
             "--weights", weights_arg(weights), "--log-level-console", "INFO",
             "--conf", str(job.get("confidence", DEFAULT_CONFIDENCE)),
             "--imagesize", str(job.get("image_size", 640))]
            + (["--detect-start", str(job["detect_start"])] if job.get("detect_start") is not None else [])
            + (["--detect-end", str(job["detect_end"])] if job.get("detect_end") is not None else []),
            cwd=SCRIPT_DIR,
            env={
                "OTVISION_BATCH": str(job.get("batch_size", DEFAULT_BATCH_SIZE)),
                "OTVISION_DECODER": "avfoundation" if job.get("hw_decode", True) else "pyav",
            },
        )
        timings["detect"] = time.monotonic() - t

        self._log("\n== Step 2/3: Tracking objects ==")
        t = self._start_step("track")
        self._run(
            [*PYTHON_CMD, "track.py", "--paths", str(otdet_path),
             "--sigma-iou", str(job["sigma_iou"]), "--t-miss-max", str(job["t_miss_max"]),
             "--sigma-l", str(job["sigma_l"]), "--log-level-console", "INFO"],
            cwd=SCRIPT_DIR,
        )

        self._log("\n== Step 3/3: Summarizing ==")
        self._start_step("summary")
        summarize_cmd = [
            *PYTHON_CMD, "summarize_tracks.py", str(ottrk_path),
            "--min-move-ratio", str(min_move_ratio), "--xlsx-out", str(xlsx_path),
        ]
        if gates_path:
            summarize_cmd += ["--gates", gates_path]
        elif job["edge_labels"]:
            summarize_cmd += ["--edge-labels", job["edge_labels"]]
        summary = self._run(summarize_cmd, cwd=SCRIPT_DIR)
        timings["post"] = time.monotonic() - t
        header = f"===== {basename} =====\n" if append_results else ""
        self.log_queue.put(("results", (header + summary + "\n\n", append_results)))

        data_path = report_extras.data_path_for(xlsx_path)
        if not data_path.exists():
            data_path = None
        if data_path is not None and job.get("site"):
            try:
                wb, warnings = site_profiles.add_video(job["site"], data_path, output_dir)
                for w in warnings:
                    self._log(w)
                self._log(f"Added to {job['site']}'s spreadsheet: {wb}")
            except Exception as exc:  # noqa: BLE001 - the video's own summary is still fine
                self._log(f"Couldn't update {job['site']}'s spreadsheet: {exc}")

        if annotate:
            annotated_path = output_dir / f"{video_to_process.stem}_annotated.mp4"
            self._log("\n== Optional: rendering annotated video ==")
            t = self._start_step("annotate")
            annotate_cmd = [
                *PYTHON_CMD, "annotate_video.py",
                "--video", str(video_to_process), "--ottrk", str(ottrk_path),
                "--out", str(annotated_path),
                "--min-move-ratio", str(min_move_ratio),
            ]
            if gates_path:
                annotate_cmd += ["--gates", gates_path]
            self._run(annotate_cmd, cwd=SCRIPT_DIR)
            timings["annotate"] = time.monotonic() - t

        self._record_timings(timings, weights, bool(job.get("keep_awake")), job.get("info"), job.get("plan"))
        return output_dir, data_path

    def _start_step(self, name: str) -> float:
        started = time.monotonic()
        self.log_queue.put(("step", (name, started)))
        return started

    def _record_timings(self, timings: dict[str, float], weights: str, keep_awake: bool,
                        info: dict | None, plan: dict | None) -> None:
        """Save how long this run really took, so later estimates get better."""
        total = sum(timings.values())
        if plan:
            self._log(f"\nProcessing time for this video: {format_duration(total)} "
                      f"(estimate was {format_duration(plan['total'])}).")
        if not info or not plan:
            return
        base = plan["base"]
        entry = {
            "date": datetime.now().isoformat(timespec="seconds"),
            "model": weights,
            "frames": info["frames"],
            "width": info["width"],
            "height": info["height"],
            "keep_awake": keep_awake,
        }
        for step in ("detect", "post", "annotate"):
            if step in timings and base.get(step):
                entry[f"{step}_s"] = round(timings[step], 1)
                entry[f"{step}_base_s"] = round(base[step], 1)
        save_timing_run(entry)

    def _finish_ui(self) -> None:
        self.running = False
        self.step = None
        self.batch_label = ""
        self.batch_after_s = 0.0
        self.run_btn.configure(state="normal")
        self._queue_refresh()

    def _on_finished(self, payload: tuple) -> None:
        output_dir, count, failures = payload
        self._finish_ui()
        self.progress["value"] = 100
        self.status_text.set(f"Finished in {format_duration(time.monotonic() - self.run_started)}.")
        self._refresh_estimate()
        if output_dir:
            self.output_dir = output_dir
            self.open_btn.configure(state="normal")
        self._log("\nDone.")
        self._refresh_site_hint()
        self.tabs.select(1)
        if count > 1:
            text = f"Finished {count - len(failures)} of {count} videos."
            if failures:
                text += f"\n\n{len(failures)} failed; see the end of the Log tab."
            flagged = sum(count_flagged(p) for p in self.last_run_paths)
            if flagged:
                text += (f"\n\n{flagged} vehicle(s) across the queue were flagged for a second look. "
                         "Click “Review Flagged…” to go through them in queue order.")
            notify_mac("Queue done", f"Finished {count - len(failures)} of {count} videos"
                       + (f"; {flagged} vehicle(s) to check." if flagged else "."))
            messagebox.showinfo("Queue done", text)
        else:
            flagged = self._flagged_count()
            video = (self.last_data_path.name.replace("_summary_data.json", "")
                     if self.last_data_path else "Your video")
            notify_mac("Analysis done", f"{video} is finished. "
                       + (f"{flagged} vehicle(s) to check." if flagged else "Nothing flagged."))
            extra = (f"\n\n{flagged} vehicle(s) were flagged for a second look. Click “Review Flagged…” to check them."
                     if flagged else "")
            messagebox.showinfo("Done", "Traffic analysis complete. See the Results tab." + extra)

    def _flagged_count(self) -> int:
        try:
            data = report_extras.load_data(self.last_data_path)
        except Exception:  # noqa: BLE001
            return 0
        return sum(1 for r in data["records"] if r["flags"] and not r.get("review"))

    def _on_error(self, message: str) -> None:
        self._finish_ui()
        self.status_text.set("Stopped because of an error (see log).")
        notify_mac("Analysis stopped", "It hit an error. See the Log tab in OTVision Traffic Analyzer.")
        self._log(f"\nERROR: {message}")
        messagebox.showerror("Error", message)


# Vehicle classes offered when labeling, with their COCO ids (the ids the
# YOLO models use), so labeled frames can later be used to fine-tune them.
LABEL_CLASSES = {"car": 2, "truck": 7, "bus": 5, "motorcycle": 3, "bicycle": 1, "person": 0}
LABEL_HANDLE = 7  # px around a box corner that grabs it for resizing

def _iou(a: tuple, b: tuple) -> float:
    """Overlap of two (x, y, w, h) boxes, 0 to 1."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


GATE_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c"]
TURN_CHOICES = ["", "Left turn", "Straight", "Right turn", "U-turn"]


def _read_frame(video_path: str, index: int):
    """One frame (0-based index) as RGB, or None."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    if index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _find_ottrk_for_video(video: str) -> Path | None:
    """An existing .ottrk for this video (same name, or the timestamped copy
    the analyzer makes), used to show where cars enter and leave."""
    p = Path(video)
    direct = p.with_suffix(".ottrk")
    if direct.exists():
        return direct
    matches = sorted(p.parent.glob(f"{p.stem}_*.ottrk"))
    return matches[-1] if matches else None


def _track_endpoints(ottrk: Path) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """(start points, end points) of vehicle tracks that really moved."""
    import bz2

    try:
        with bz2.open(ottrk, "rt", encoding="utf-8") as f:
            data = json.load(f)
    except OSError:
        with open(ottrk, "r", encoding="utf-8") as f:
            data = json.load(f)
    by_track: dict[int, list[dict]] = {}
    for d in data["data"]["detections"]:
        if d["class"] in ("car", "truck", "bus", "motorcycle"):
            by_track.setdefault(d["track-id"], []).append(d)
    widths = sorted(d["w"] for ds in by_track.values() for d in ds)
    min_move = 2 * widths[len(widths) // 2] if widths else 50
    starts, ends = [], []
    for ds in by_track.values():
        ds.sort(key=lambda d: d["frame"])
        a = (ds[0]["x"] + ds[0]["w"] / 2, ds[0]["y"] + ds[0]["h"] / 2)
        b = (ds[-1]["x"] + ds[-1]["w"] / 2, ds[-1]["y"] + ds[-1]["h"] / 2)
        far = max(((d["x"] + d["w"] / 2 - a[0]) ** 2 + (d["y"] + d["h"] / 2 - a[1]) ** 2) ** 0.5 for d in ds)
        if far >= min_move:
            starts.append(a)
            ends.append(b)
    return starts, ends


class RoadMarkerWindow(tk.Toplevel):
    """Shows a frame of the video and lets the user draw, adjust and name a
    line for each road entering the intersection, plus the table saying which
    entry/exit pair is which turn. Saved as a gates JSON file used for
    turning-movement classification."""

    HANDLE_R = 6

    def __init__(self, parent: tk.Misc, video_path: str, gates_path: Path, on_saved,
                 save_to: Path | None = None, title: str = "Mark Roads") -> None:
        super().__init__(parent)
        self.title(title)
        self.video_path = video_path
        self.gates_path = gates_path
        self.save_to = save_to or gates_path
        self.on_saved = on_saved
        self.gate_lines: list[dict] = []
        self.movements: dict[str, dict] = {}
        self.extra_keys: dict = {}
        self._drag_start: tuple[float, float] | None = None
        self._drag_line_id: int | None = None
        self._moving: tuple[int, str] | None = None  # (gate index, "1" or "2")
        self._dot_ids: list[int] = []
        self._endpoints: tuple[list, list] | None = None

        import cv2

        cap = cv2.VideoCapture(video_path)
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 30)
        cap.release()
        frame = _read_frame(video_path, 0)
        if frame is None:
            messagebox.showerror("Can't read video", f"Couldn't read a frame from:\n{video_path}")
            self.destroy()
            return

        video_h, video_w = frame.shape[:2]
        self.video_w, self.video_h = video_w, video_h
        max_w, max_h = 1000, 620
        self.scale = min(max_w / video_w, max_h / video_h, 1.0)
        self.disp_w, self.disp_h = int(video_w * self.scale), int(video_h * self.scale)

        ttk.Label(
            self,
            text="Draw a SHORT line straight across each road, right where it meets the edge of the visible\n"
                 "area, like a finish line. Drag a line's end dot to adjust it. Double-click a road in the list\n"
                 "to rename it. Then use “Turns…” to say which entry and exit make a left, straight or right.",
        ).pack(anchor="w", padx=8, pady=(8, 4))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(body)
        left.pack(side="left")
        self.canvas = tk.Canvas(left, width=self.disp_w, height=self.disp_h, cursor="crosshair")
        self.canvas.pack()
        self._image_id = self.canvas.create_image(0, 0, anchor="nw")
        self._show_frame(frame)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        frame_row = ttk.Frame(left)
        frame_row.pack(fill="x", pady=(4, 0))
        ttk.Label(frame_row, text="Picture from:").pack(side="left")
        self.frame_var = tk.DoubleVar(value=0)
        self.frame_label = ttk.Label(frame_row, text="0:00", width=6)
        ttk.Scale(frame_row, from_=0, to=max(1, self.frame_count - 1), variable=self.frame_var,
                  command=lambda _v: self.frame_label.configure(text=self._clock(self.frame_var.get()))
                  ).pack(side="left", fill="x", expand=True, padx=4)
        self.frame_label.pack(side="left")
        ttk.Button(frame_row, text="Show", command=self._load_frame).pack(side="left", padx=(4, 0))
        self.show_dots = tk.BooleanVar(value=False)
        self.dots_box = ttk.Checkbutton(
            frame_row, text="Show where cars appear (green) and disappear (red)",
            variable=self.show_dots, command=self._toggle_dots,
        )
        self.dots_box.pack(side="left", padx=(12, 0))
        self.ottrk = _find_ottrk_for_video(video_path)
        if self.ottrk is None:
            self.dots_box.state(["disabled"])

        side = ttk.Frame(body)
        side.pack(side="left", fill="y", padx=(8, 0))
        ttk.Label(side, text="Roads marked:").pack(anchor="w")
        self.listbox = tk.Listbox(side, width=28, height=18)
        self.listbox.pack(fill="y", expand=True)
        self.listbox.bind("<Double-Button-1>", lambda _e: self._rename_selected())
        ttk.Button(side, text="Rename Selected", command=self._rename_selected).pack(fill="x", pady=(4, 0))
        ttk.Button(side, text="Remove Selected", command=self._remove_selected).pack(fill="x", pady=(4, 0))
        ttk.Button(side, text="Turns…", command=self._edit_movements).pack(fill="x", pady=(12, 0))
        self.movement_status = ttk.Label(side, text="", foreground="gray", wraplength=200)
        self.movement_status.pack(anchor="w", pady=(4, 0))

        btn_row = ttk.Frame(self)
        btn_row.pack(fill="x", padx=8, pady=8)
        ttk.Button(btn_row, text="Cancel", command=self.destroy).pack(side="right")
        ttk.Button(btn_row, text="Save", command=self._save).pack(side="right", padx=(0, 8))

        if gates_path.exists():
            self._load_existing()
        self._update_movement_status()

        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

    # --- picture
    def _clock(self, frame: float) -> str:
        s = int(frame / (self.fps or 30))
        return f"{s // 60}:{s % 60:02d}"

    def _show_frame(self, rgb) -> None:
        from PIL import Image, ImageTk

        img = Image.fromarray(rgb).resize((self.disp_w, self.disp_h))
        self._photo = ImageTk.PhotoImage(img)  # keep a reference, Tk needs it alive
        self.canvas.itemconfigure(self._image_id, image=self._photo)

    def _load_frame(self) -> None:
        rgb = _read_frame(self.video_path, int(self.frame_var.get()))
        if rgb is not None:
            self._show_frame(rgb)

    def _toggle_dots(self) -> None:
        for i in self._dot_ids:
            self.canvas.delete(i)
        self._dot_ids = []
        if not self.show_dots.get() or self.ottrk is None:
            return
        if self._endpoints is None:
            try:
                self._endpoints = _track_endpoints(self.ottrk)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Couldn't read tracks", str(exc), parent=self)
                self.show_dots.set(False)
                return
        r = 3
        for pts, color in ((self._endpoints[0], "#22cc44"), (self._endpoints[1], "#ee3333")):
            for x, y in pts:
                cx, cy = x * self.scale, y * self.scale
                self._dot_ids.append(self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=color, outline=""))
        for g in self.gate_lines:
            self._raise_gate(g)

    # --- drawing
    def _load_existing(self) -> None:
        try:
            with open(self.gates_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            existing = raw["gates"]
        except Exception:  # noqa: BLE001
            return
        self.movements = dict(raw.get("movements") or {})
        self.extra_keys = {k: v for k, v in raw.items() if k not in ("gates", "movements")}
        for g in existing:
            self._add_gate(g["name"], g["x1"], g["y1"], g["x2"], g["y2"])

    def _color(self, i: int) -> str:
        return GATE_COLORS[i % len(GATE_COLORS)]

    def _add_gate(self, name: str, x1: float, y1: float, x2: float, y2: float) -> None:
        g = {"name": name, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
        self.gate_lines.append(g)
        self._draw_gate(len(self.gate_lines) - 1)
        self.listbox.insert("end", name)

    def _draw_gate(self, i: int) -> None:
        g = self.gate_lines[i]
        for key in ("line_id", "text_id", "h1", "h2"):
            if g.get(key):
                self.canvas.delete(g[key])
        color = self._color(i)
        s = self.scale
        cx1, cy1, cx2, cy2 = g["x1"] * s, g["y1"] * s, g["x2"] * s, g["y2"] * s
        g["line_id"] = self.canvas.create_line(cx1, cy1, cx2, cy2, fill=color, width=3)
        g["text_id"] = self.canvas.create_text(
            (cx1 + cx2) / 2, (cy1 + cy2) / 2 - 10, text=g["name"], fill=color, font=("Menlo", 11, "bold"),
        )
        r = self.HANDLE_R
        g["h1"] = self.canvas.create_oval(cx1 - r, cy1 - r, cx1 + r, cy1 + r, fill="white", outline=color, width=2)
        g["h2"] = self.canvas.create_oval(cx2 - r, cy2 - r, cx2 + r, cy2 + r, fill="white", outline=color, width=2)

    def _raise_gate(self, g: dict) -> None:
        for key in ("line_id", "text_id", "h1", "h2"):
            if g.get(key):
                self.canvas.tag_raise(g[key])

    def _redraw_all(self) -> None:
        for i in range(len(self.gate_lines)):
            self._draw_gate(i)

    def _handle_at(self, x: float, y: float) -> tuple[int, str] | None:
        best = None
        for i, g in enumerate(self.gate_lines):
            for end in ("1", "2"):
                d = ((g["x" + end] * self.scale - x) ** 2 + (g["y" + end] * self.scale - y) ** 2) ** 0.5
                if d <= self.HANDLE_R + 3 and (best is None or d < best[0]):
                    best = (d, i, end)
        return (best[1], best[2]) if best else None

    def _on_press(self, event: tk.Event) -> None:
        self._moving = self._handle_at(event.x, event.y)
        if self._moving is not None:
            return
        self._drag_start = (event.x, event.y)
        self._drag_line_id = self.canvas.create_line(
            event.x, event.y, event.x, event.y, fill="white", width=3, dash=(4, 2),
        )

    def _clamp(self, x: float, y: float) -> tuple[float, float]:
        return min(max(x, 0), self.disp_w), min(max(y, 0), self.disp_h)

    def _on_drag(self, event: tk.Event) -> None:
        if self._moving is not None:
            i, end = self._moving
            x, y = self._clamp(event.x, event.y)
            self.gate_lines[i]["x" + end] = x / self.scale
            self.gate_lines[i]["y" + end] = y / self.scale
            self._draw_gate(i)
            return
        if self._drag_line_id is None or self._drag_start is None:
            return
        x0, y0 = self._drag_start
        self.canvas.coords(self._drag_line_id, x0, y0, event.x, event.y)

    def _on_release(self, event: tk.Event) -> None:
        if self._moving is not None:
            self._moving = None
            return
        if self._drag_line_id is None or self._drag_start is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = self._clamp(event.x, event.y)
        self.canvas.delete(self._drag_line_id)
        self._drag_line_id = None
        self._drag_start = None

        if ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 < 10:
            return  # accidental click, not a real drag

        from tkinter import simpledialog
        name = simpledialog.askstring("Name this road", "What is this road called?", parent=self)
        if not name or not name.strip():
            return
        name = name.strip()
        if any(g["name"] == name for g in self.gate_lines):
            messagebox.showerror("Name taken", f"There's already a road called '{name}'.", parent=self)
            return
        self._add_gate(name, x0 / self.scale, y0 / self.scale, x1 / self.scale, y1 / self.scale)
        self._update_movement_status()

    def _rename_selected(self) -> None:
        from tkinter import simpledialog

        sel = self.listbox.curselection()
        if not sel:
            return
        i = sel[0]
        old = self.gate_lines[i]["name"]
        new = simpledialog.askstring("Rename road", "New name:", initialvalue=old, parent=self)
        if not new or not new.strip() or new.strip() == old:
            return
        new = new.strip()
        if any(g["name"] == new for g in self.gate_lines):
            messagebox.showerror("Name taken", f"There's already a road called '{new}'.", parent=self)
            return
        self.gate_lines[i]["name"] = new
        renamed = {}
        for pair, m in self.movements.items():
            a, _, b = pair.partition("|")
            a = new if a == old else a
            b = new if b == old else b
            renamed[f"{a}|{b}"] = m
        self.movements = renamed
        self._draw_gate(i)
        self.listbox.delete(i)
        self.listbox.insert(i, new)

    def _remove_selected(self) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        gate = self.gate_lines.pop(idx)
        for key in ("line_id", "text_id", "h1", "h2"):
            if gate.get(key):
                self.canvas.delete(gate[key])
        self.listbox.delete(idx)
        name = gate["name"]
        self.movements = {p: m for p, m in self.movements.items() if name not in p.split("|")}
        self._redraw_all()
        self._update_movement_status()

    # --- movements
    def _update_movement_status(self) -> None:
        n = len(self.movements)
        self.movement_status.configure(
            text=(f"{n} turn(s) defined." if n else
                  "No turns defined: they'll be worked out from where the roads sit in the picture.")
        )

    def _edit_movements(self) -> None:
        if len(self.gate_lines) < 2:
            messagebox.showerror("Not enough roads", "Mark at least 2 roads first.", parent=self)
            return
        MovementsDialog(self, [g["name"] for g in self.gate_lines], self.gate_lines, self.movements,
                        on_done=self._movements_done)

    def _movements_done(self, movements: dict) -> None:
        self.movements = movements
        self._update_movement_status()

    def _save(self) -> None:
        if len(self.gate_lines) < 2:
            messagebox.showerror(
                "Not enough roads",
                "Mark at least 2 roads (an entry and an exit) before saving.",
                parent=self,
            )
            return
        gates = [
            {"name": g["name"], "x1": round(g["x1"], 2), "y1": round(g["y1"], 2),
             "x2": round(g["x2"], 2), "y2": round(g["y2"], 2)}
            for g in self.gate_lines
        ]
        out = dict(self.extra_keys)
        out["gates"] = gates
        if self.movements:
            out["movements"] = self.movements
        Path(self.save_to).parent.mkdir(parents=True, exist_ok=True)
        if Path(self.save_to).exists():
            try:
                backup = Path(self.save_to).with_suffix(".json.bak")
                backup.write_text(Path(self.save_to).read_text(encoding="utf-8"), encoding="utf-8")
            except OSError:
                pass
        with open(self.save_to, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        if Path(self.gates_path) != Path(self.save_to):
            with open(self.gates_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)
        self.on_saved()
        self.destroy()


class MovementsDialog(tk.Toplevel):
    """Table of every entry -> exit road pair: which turn it is and which
    approach it's reported under. Blank = not a real movement (such tracks
    are left unclassified)."""

    def __init__(self, parent: tk.Misc, names: list[str], gates: list[dict], movements: dict, on_done) -> None:
        super().__init__(parent)
        self.title("Turns")
        self.names = names
        self.gates = gates
        self.on_done = on_done
        self.rows: list[tuple[str, str, tk.StringVar, tk.StringVar]] = []

        ttk.Label(
            self,
            text="For each way a car can go, pick the turn it is (as the driver sees it) and the approach\n"
                 "name used in the spreadsheet. Leave the turn blank for impossible ones.",
        ).pack(anchor="w", padx=8, pady=(8, 4))

        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True, padx=8)
        canvas = tk.Canvas(outer, width=720, height=min(420, 30 * len(names) ** 2 + 30), highlightthickness=0)
        scroll = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        for c, text in enumerate(("Enters from", "Leaves by", "Turn", "Approach (spreadsheet)")):
            ttk.Label(inner, text=text, font=("TkDefaultFont", 11, "bold")).grid(row=0, column=c, sticky="w", padx=4)
        default_approach = {}
        for pair, m in movements.items():
            default_approach.setdefault(pair.split("|")[0], m.get("approach"))
        r = 1
        for a in names:
            for b in names:
                m = movements.get(f"{a}|{b}", {})
                turn = tk.StringVar(value=m.get("turn", ""))
                appr = tk.StringVar(value=m.get("approach") or default_approach.get(a) or a)
                ttk.Label(inner, text=a).grid(row=r, column=0, sticky="w", padx=4)
                ttk.Label(inner, text=b if b != a else f"{b} (same road)").grid(row=r, column=1, sticky="w", padx=4)
                ttk.Combobox(inner, textvariable=turn, values=TURN_CHOICES, state="readonly", width=11).grid(
                    row=r, column=2, padx=4, pady=1)
                ttk.Entry(inner, textvariable=appr, width=24).grid(row=r, column=3, padx=4, pady=1)
                self.rows.append((a, b, turn, appr))
                r += 1

        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=8, pady=8)
        ttk.Button(btns, text="Guess From Picture", command=self._guess).pack(side="left")
        ttk.Button(btns, text="Clear All", command=lambda: [t.set("") for _, _, t, _ in self.rows]).pack(side="left", padx=4)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="right")
        ttk.Button(btns, text="OK", command=self._ok).pack(side="right", padx=(0, 8))
        self.transient(parent)
        self.grab_set()

    def _guess(self) -> None:
        """Fill blank turns from where the roads sit around the picture. Camera
        angle can fool this, so check the result."""
        angles = gates_module.gate_angles(self.gates)
        for a, b, turn, _ in self.rows:
            if not turn.get() and a != b:
                turn.set(gates_module.classify_turn(a, b, angles))

    def _ok(self) -> None:
        out = {}
        for a, b, turn, appr in self.rows:
            if turn.get():
                out[f"{a}|{b}"] = {"approach": appr.get().strip() or a, "turn": turn.get()}
        self.on_done(out)
        self.destroy()


class ReviewWindow(tk.Toplevel):
    """Step through vehicles the summary flagged as doubtful (U-turns,
    unmatched, joined/split tracks...), watch each one in the video, and
    count it, drop it, or fix its movement. Choices are saved to
    <summary>_review.json and the spreadsheet is rebuilt with them."""

    MAX_W, MAX_H = 860, 500

    def __init__(self, parent: tk.Misc, data_paths, log=None) -> None:
        super().__init__(parent)
        self.title("Review Flagged Vehicles")
        self.log = log or (lambda _t: None)
        # One "source" per video: a queue run reviews all of its videos in
        # one list, in queue order.
        if isinstance(data_paths, (str, Path)):
            data_paths = [data_paths]
        self.sources: list[dict] = []
        problems = []
        for path in data_paths:
            path = Path(path)
            try:
                data = report_extras.load_data(path)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{path.name}: {exc}")
                continue
            xlsx = data.get("xlsx") or str(path).replace("_data.json", ".xlsx")
            review_path = report_extras.review_path_for(xlsx)
            self.sources.append({
                "data_path": path, "data": data, "review_path": review_path,
                "decisions": report_extras.load_review(review_path),
                "video": find_video_for_data(data, path),
            })
        if not self.sources:
            messagebox.showerror("Can't open", "Couldn't read the results:\n" + "\n".join(problems), parent=parent)
            self.destroy()
            return
        self._src_index = -1
        self._cap = None
        self._set_source_attrs(0)
        self._play_job = None
        self._play_frame = 0
        self._busy = False

        self.show_all = tk.BooleanVar(value=False)
        self.choice = tk.StringVar(value="auto")
        self.movement_var = tk.StringVar()
        self.extra_var = tk.StringVar(value="0")
        self.same_var = tk.StringVar()
        self.extra_car_var = tk.StringVar()
        self.extra_movement_var = tk.StringVar()
        self.info_text = tk.StringVar()

        top = ttk.Frame(self)
        top.pack(fill="both", expand=True, padx=8, pady=8)
        left = ttk.Frame(top)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Vehicles to check:").pack(anchor="w")
        self.listbox = tk.Listbox(left, width=34, height=26, font=("Menlo", 11), exportselection=False)
        self.listbox.pack(fill="y", expand=True)
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self._on_select())
        ttk.Checkbutton(left, text="Show every moving vehicle", variable=self.show_all,
                        command=self._fill_list).pack(anchor="w", pady=(4, 0))

        right = ttk.Frame(top)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        w, h = self.data.get("width") or 1920, self.data.get("height") or 1080
        self.scale = min(self.MAX_W / w, self.MAX_H / h, 1.0)
        self.disp_w, self.disp_h = int(w * self.scale), int(h * self.scale)
        self.canvas = tk.Canvas(right, width=self.disp_w, height=self.disp_h, bg="#222")
        self.canvas.pack()
        self._img_id = self.canvas.create_image(0, 0, anchor="nw")

        # Slider to scrub through the frames around the selected vehicle.
        slide = ttk.Frame(right)
        slide.pack(fill="x", pady=(4, 0))
        self.slider_start = ttk.Label(slide, text="", width=7, foreground="gray")
        self.slider_start.pack(side="left")
        self.frame_var = tk.IntVar(value=1)
        self.slider = ttk.Scale(slide, orient="horizontal", from_=1, to=2,
                                variable=self.frame_var, command=self._on_slide)
        self.slider.pack(side="left", fill="x", expand=True, padx=4)
        self.slider_end = ttk.Label(slide, text="", width=7, foreground="gray")
        self.slider_end.pack(side="left")
        self._slide_job = None
        self._slider_quiet = False
        self.bind("<Left>", lambda _e: self._nudge(-1))
        self.bind("<Right>", lambda _e: self._nudge(1))

        ctl = ttk.Frame(right)
        ctl.pack(fill="x", pady=4)
        self.play_btn = ttk.Button(ctl, text="▶ Play", command=self._toggle_play)
        self.play_btn.pack(side="left")
        ttk.Button(ctl, text="First", command=lambda: self._jump("first")).pack(side="left", padx=(8, 0))
        ttk.Button(ctl, text="Middle", command=lambda: self._jump("mid")).pack(side="left", padx=4)
        ttk.Button(ctl, text="Last", command=lambda: self._jump("last")).pack(side="left")
        ttk.Button(ctl, text="Problem frame", command=lambda: self._jump("problem")).pack(side="left", padx=(8, 0))
        self.label_btn = ttk.Button(ctl, text="✎ Box the cars…", command=self._start_labeling)
        self.label_btn.pack(side="left", padx=(8, 0))
        self.speed = tk.StringVar(value="1×")
        ttk.Combobox(ctl, textvariable=self.speed, values=["0.5×", "1×", "2×", "4×"], width=5,
                     state="readonly").pack(side="left", padx=(8, 0))
        self.time_label = ttk.Label(ctl, text="")
        self.time_label.pack(side="right")

        ttk.Label(right, textvariable=self.info_text, wraplength=self.disp_w, justify="left").pack(anchor="w", pady=(2, 6))

        # Labeling bar: shown instead of "Your call" while boxing cars.
        self.label_bar = ttk.LabelFrame(right, text="Box every vehicle in this frame")
        ttk.Label(
            self.label_bar, foreground="gray", justify="left",
            text="Drag on an empty spot to draw a box. Drag a box to move it, or a corner to resize it.\n"
                 "Click a box to select it; Delete removes it. Boxes start from what the program tracked.",
        ).grid(row=0, column=0, columnspan=6, sticky="w", padx=4)
        ttk.Label(self.label_bar, text="Type:").grid(row=1, column=0, sticky="e", padx=(4, 2), pady=4)
        self.label_class = tk.StringVar(value="car")
        cls_box = ttk.Combobox(self.label_bar, textvariable=self.label_class, values=list(LABEL_CLASSES),
                               state="readonly", width=11)
        cls_box.grid(row=1, column=1, sticky="w", pady=4)
        cls_box.bind("<<ComboboxSelected>>", lambda _e: self._set_selected_class())
        ttk.Button(self.label_bar, text="Delete box", command=self._delete_selected_box).grid(row=1, column=2, padx=4)
        ttk.Button(self.label_bar, text="Clear all", command=self._clear_boxes).grid(row=1, column=3, padx=4)
        ttk.Button(self.label_bar, text="Save boxes", command=self._save_labels).grid(row=1, column=4, padx=(12, 4))
        ttk.Button(self.label_bar, text="Done", command=self._stop_labeling).grid(row=1, column=5, padx=4)
        self.label_status = ttk.Label(self.label_bar, text="", foreground="gray")
        self.label_status.grid(row=2, column=0, columnspan=6, sticky="w", padx=4)
        self.labeling = False
        self.label_boxes: list[dict] = []
        self._label_sel: dict | None = None
        self._label_drag: tuple | None = None
        self._label_frame = 0
        self._label_rgb = None
        self.canvas.bind("<ButtonPress-1>", self._label_press)
        self.canvas.bind("<B1-Motion>", self._label_motion)
        self.canvas.bind("<ButtonRelease-1>", self._label_release)
        self.bind("<Delete>", lambda _e: self._delete_selected_box())
        self.bind("<BackSpace>", lambda _e: self._delete_selected_box())

        dec = ttk.LabelFrame(right, text="Your call")
        dec.pack(fill="x")
        self.decision_frame = dec
        ttk.Radiobutton(dec, text="Leave it as the program decided", value="auto", variable=self.choice,
                        command=self._on_choice).grid(row=0, column=0, sticky="w", padx=4)
        ttk.Radiobutton(dec, text="Count it", value="count", variable=self.choice,
                        command=self._on_choice).grid(row=1, column=0, sticky="w", padx=4)
        ttk.Radiobutton(dec, text="Don't count it (not a real vehicle, or already counted)", value="reject",
                        variable=self.choice, command=self._on_choice).grid(row=2, column=0, sticky="w", padx=4)
        ttk.Label(dec, text="Movement:").grid(row=1, column=1, sticky="e", padx=(16, 4))
        self.movement_options = self._movement_options()
        self.movement_box = ttk.Combobox(dec, textvariable=self.movement_var, values=self.movement_options,
                                         state="readonly", width=46)
        self.movement_box.grid(row=1, column=2, sticky="w")
        self.movement_box.bind("<<ComboboxSelected>>", lambda _e: self._on_choice())
        same = ttk.Frame(dec)
        same.grid(row=3, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(same, text="Same car as car #", value="same_as", variable=self.choice,
                        command=self._on_same).pack(side="left", padx=(4, 0))
        self.same_entry = ttk.Entry(same, textvariable=self.same_var, width=8)
        self.same_entry.pack(side="left", padx=4)
        self.same_entry.bind("<Return>", lambda _e: self._on_same())
        self.same_entry.bind("<FocusOut>", lambda _e: self._on_same() if self.choice.get() == "same_as" else None)
        ttk.Label(same, text="(it split one car in two; they're joined and counted once)",
                  foreground="gray").pack(side="left")
        merged = ttk.Frame(dec)
        merged.grid(row=4, column=0, columnspan=3, sticky="w", padx=4, pady=(6, 2))
        ttk.Label(merged, text="Cars merged into this one (it counted 2 as 1): count").pack(side="left")
        self.extra_box = ttk.Spinbox(merged, from_=0, to=5, width=3, textvariable=self.extra_var,
                                     state="readonly", command=self._on_extra)
        self.extra_box.pack(side="left", padx=4)
        ttk.Label(merged, text="more, going").pack(side="left")
        self.extra_movement_box = ttk.Combobox(merged, textvariable=self.extra_movement_var,
                                               values=self._extra_movement_options(), state="readonly", width=34)
        self.extra_movement_box.pack(side="left", padx=4)
        self.extra_movement_box.bind("<<ComboboxSelected>>", lambda _e: self._on_choice())
        ttk.Label(merged, text="or it's car #").pack(side="left", padx=(4, 0))
        self.extra_car_entry = ttk.Entry(merged, textvariable=self.extra_car_var, width=7)
        self.extra_car_entry.pack(side="left", padx=4)
        self.extra_car_entry.bind("<Return>", lambda _e: self._on_extra_car())
        self.extra_car_entry.bind("<FocusOut>", lambda _e: self._on_extra_car() if self.extra_car_var.get().strip() else None)
        ttk.Label(merged, text="(one you already reviewed: it won't be counted twice)",
                  foreground="gray").pack(side="left")

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=8, pady=(0, 8))
        self.save_btn = ttk.Button(bottom, text="Save & Update Spreadsheet", command=self._save)
        self.save_btn.pack(side="right")
        ttk.Button(bottom, text="Close", command=self._close).pack(side="right", padx=8)
        ttk.Button(bottom, text="Next ▸", command=lambda: self._step(1)).pack(side="left")
        ttk.Button(bottom, text="◂ Previous", command=lambda: self._step(-1)).pack(side="left", padx=4)
        self.status = ttk.Label(bottom, text="", foreground="gray")
        self.status.pack(side="left", padx=8)

        self.protocol("WM_DELETE_WINDOW", self._close)
        if any(src["video"] is None for src in self.sources):
            self.info_text.set("Couldn't find the video next to the tracking file, so there's no picture. "
                               "You can still make your calls from the details.")
        self._fill_list()
        self.transient(parent)

    # --- videos
    def _extra_movement_options(self) -> list[str]:
        return ["(same way as this car)"] + self.movement_options[1:]

    def _same_target(self) -> dict | None:
        r = self._current()
        other = self.same_var.get().strip().lstrip("#").removeprefix("car").strip()
        if r is None or not other or other == str(r["key"]):
            return None
        return next((x for x in self.data["records"] if str(x["key"]) == other), None)

    def _on_same(self) -> None:
        """Pick "Same car as" (or a new car number): suggest the movement
        from where the earlier piece came in to where the later one left."""
        r = self._current()
        if r is None:
            return
        if self.choice.get() != "same_as" and self.same_var.get().strip():
            self.choice.set("same_as")
        o = self._same_target()
        if o is not None:
            first, last = sorted((r, o), key=lambda x: x["first_frame"])
            for m in self.data.get("movements", []):
                if m["entry"] == first["entry"] and m["exit"] == last["exit"]:
                    self.movement_var.set(f"{m['entry']} → {m['exit']}  ({m['turn']})")
                    break
            else:
                self.movement_var.set(self.movement_options[0])
        self._on_choice()

    def _record_by_key(self, text: str) -> dict | None:
        k = text.strip().lstrip("#").removeprefix("car").strip()
        return next((x for x in self.data["records"] if str(x["key"]) == k), None) if k else None

    def _on_extra_car(self) -> None:
        """The merged car is one with its own track: count it once, add no new car."""
        if self.extra_var.get() in ("", "0"):
            self.extra_var.set("1")
        self._on_extra()
        if self.extra_car_var.get().strip() and self._record_by_key(self.extra_car_var.get()) is None:
            self.status.configure(text="That car number isn't in the list, so a new car will be added instead.")

    def _on_extra(self) -> None:
        """A merged car is a real vehicle, so this one gets counted too."""
        if self.extra_var.get() not in ("", "0") and self.choice.get() != "count":
            self.choice.set("count")
        self._on_choice()

    def _movement_options(self) -> list[str]:
        return ["(keep the program's)"] + [
            f"{m['entry']} → {m['exit']}  ({m['turn']})" for m in self.data.get("movements", [])
        ]

    def _set_source_attrs(self, i: int) -> None:
        src = self.sources[i]
        self._src_index = i
        self.data = src["data"]
        self.data_path = src["data_path"]
        self.review_path = src["review_path"]
        self.decisions = src["decisions"]
        self.video = src["video"]
        self.fps = self.data.get("fps") or 30

    def _use_source(self, i: int) -> None:
        """Switch the picture, movements etc. to video i of the list."""
        if i == self._src_index:
            return
        self._stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._set_source_attrs(i)
        w, h = self.data.get("width") or 1920, self.data.get("height") or 1080
        self.scale = min(self.MAX_W / w, self.MAX_H / h, 1.0)
        self.disp_w, self.disp_h = int(w * self.scale), int(h * self.scale)
        self.canvas.configure(width=self.disp_w, height=self.disp_h)
        self.movement_options = self._movement_options()
        self.movement_box.configure(values=self.movement_options)
        self.extra_movement_box.configure(values=self._extra_movement_options())
        if len(self.sources) > 1:
            self.title(f"Review Flagged Vehicles — video {i + 1} of {len(self.sources)}: "
                       f"{Path(self.video or self.data_path).name}")

    def _decisions_for(self, r: dict) -> dict:
        return self.sources[r.get("_src", 0)]["decisions"]

    # --- list
    def _records(self) -> list[dict]:
        out = []
        for i, src in enumerate(self.sources):
            decisions = src["decisions"]
            recs = src["data"]["records"]
            for r in recs:
                r["_src"] = i
            recs = [r for r in recs if "*" not in str(r["key"])]  # extra cars added in review
            if self.show_all.get():
                recs = [r for r in recs if r["status"] != "parked" or r["flags"]]
            else:
                recs = [r for r in recs if r["flags"] or r["key"] in decisions]
            out += sorted(recs, key=lambda r: r["first_frame"])
        return out

    def _list_text(self, r: dict) -> str:
        fps = self.sources[r.get("_src", 0)]["data"].get("fps") or 30
        t = r["first_frame"] / fps
        d = self._decisions_for(r).get(r["key"])
        mark = {"count": "✓", "reject": "✗", "same_as": "="}.get(d["action"], "•") if d else " "
        if d and d.get("extra"):
            mark += f"×{1 + len(d['extra'])}"  # counted as 2+ cars
        if r["turn"] not in ("", "Unclassified"):
            what = r["turn"]
        else:
            what = {"counted": "no movement", "at_start": "in frame at start"}.get(r["orig_status"], r["orig_status"])
        if d and d.get("action") == "same_as":
            what = f"same car as {d.get('other')}"
        video = f"V{r.get('_src', 0) + 1} " if len(self.sources) > 1 else ""
        return f"{mark} {video}{int(t // 60)}:{int(t % 60):02d}  car {r['key']:<7} {what}"

    def _fill_list(self) -> None:
        self.shown = self._records()
        self.listbox.delete(0, "end")
        for r in self.shown:
            self.listbox.insert("end", self._list_text(r))
        reviewed = sum(1 for r in self.shown if r["key"] in self._decisions_for(r))
        self.status.configure(text=f"{reviewed} of {len(self.shown)} reviewed")
        if self.shown:
            self.listbox.selection_set(0)
            self._on_select()

    def _current(self) -> dict | None:
        sel = self.listbox.curselection()
        return self.shown[sel[0]] if sel else None

    def _step(self, delta: int) -> None:
        sel = self.listbox.curselection()
        i = (sel[0] if sel else -1) + delta
        if 0 <= i < len(self.shown):
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(i)
            self.listbox.see(i)
            self._on_select()

    def _on_select(self) -> None:
        r = self._current()
        if r is None:
            return
        self._stop()
        if self.labeling and r.get("_src", 0) != self._src_index:
            self._stop_labeling()
        self._use_source(r.get("_src", 0))
        status = {"counted": "Counted", "uncertain": "Not counted (uncertain)", "duplicate": "Not counted (duplicate)",
                  "folded": "Not counted (merged into another car)", "parked": "Not counted (didn't move enough)",
                  "rejected": "Not counted (your review)",
                  "at_start": "Not counted (already in frame when the video started)"}.get(r["status"], r["status"])
        mv = f"{r['entry']} → {r['exit']} ({r['turn']})" if r["turn"] not in ("", "Unclassified") else "no movement matched"
        flags = "\n".join("• " + f for f in r["flags"]) or "• not flagged"
        where = (f"Video {r.get('_src', 0) + 1} of {len(self.sources)} "
                 f"({Path(self.video or self.data_path).name}). ") if len(self.sources) > 1 else ""
        self.info_text.set(f"{where}Car {r['key']} ({r['class']}): {status}; {mv}.\n{flags}")
        d = self.decisions.get(r["key"])
        self.choice.set(d["action"] if d else "auto")
        if d and d.get("turn"):
            label = f"{d.get('entry')} → {d.get('exit')}  ({d['turn']})"
            self.movement_var.set(label if label in self.movement_options else self.movement_options[0])
        else:
            self.movement_var.set(self.movement_options[0])
        self.same_var.set((d or {}).get("other", "") if (d or {}).get("action") == "same_as" else "")
        extras = (d or {}).get("extra") or []
        self.extra_car_var.set(extras[0].get("car", "") if extras else "")
        extras_mv = [e for e in extras if not e.get("car")]
        self.extra_var.set(str(len(extras)))
        opts = self._extra_movement_options()
        label = (f"{extras_mv[0].get('entry')} → {extras_mv[0].get('exit')}  ({extras_mv[0]['turn']})"
                 if extras_mv and extras_mv[0].get("turn") else opts[0])
        self.extra_movement_var.set(label if label in opts else opts[0])
        self._sync_movement_box()
        if self.labeling:
            self._stop_labeling()
        self._jump("problem" if r["flags"] else "mid")

    def _sync_movement_box(self) -> None:
        self.movement_box.state(["!disabled"] if self.choice.get() in ("count", "same_as") else ["disabled"])
        self.same_entry.state(["!disabled"] if self.choice.get() in ("same_as", "auto") else ["disabled"])
        if self.choice.get() != "count":
            self.extra_var.set("0")
        self.extra_movement_box.state(["!disabled"] if self.extra_var.get() not in ("", "0") else ["disabled"])
        if self.extra_var.get() in ("", "0"):
            self.extra_car_var.set("")

    def _on_choice(self) -> None:
        r = self._current()
        if r is None:
            return
        self._sync_movement_box()
        c = self.choice.get()
        if c == "auto":
            self.decisions.pop(r["key"], None)
        else:
            d = {"action": c, "first_frame": r["first_frame"]}
            if c == "same_as":
                o = self._same_target()
                if o is None:
                    self.decisions.pop(r["key"], None)
                    self._refresh_row(r)
                    self.status.configure(text="Type the other car's number from the list (e.g. 15), then press Return.")
                    return
                d.update(other=str(o["key"]), other_first_frame=o["first_frame"])
                i = self.movement_options.index(self.movement_var.get()) if self.movement_var.get() in self.movement_options else 0
                if i > 0:
                    m = self.data["movements"][i - 1]
                    d.update(entry=m["entry"], exit=m["exit"], turn=m["turn"], approach=m["approach"])
            if c == "count":
                i = self.movement_options.index(self.movement_var.get()) if self.movement_var.get() in self.movement_options else 0
                if i > 0:
                    m = self.data["movements"][i - 1]
                    d.update(entry=m["entry"], exit=m["exit"], turn=m["turn"], approach=m["approach"])
                n = int(self.extra_var.get() or 0)
                if n:
                    opts = self._extra_movement_options()
                    j = opts.index(self.extra_movement_var.get()) if self.extra_movement_var.get() in opts else 0
                    m = self.data["movements"][j - 1] if j > 0 else None
                    one = ({"entry": m["entry"], "exit": m["exit"], "turn": m["turn"], "approach": m["approach"]}
                           if m else {})
                    d["extra"] = [dict(one) for _ in range(n)]
                    o = self._record_by_key(self.extra_car_var.get())
                    if o is not None and str(o["key"]) != str(r["key"]):
                        d["extra"][0] = {"car": str(o["key"]), "car_first_frame": o["first_frame"]}

            self.decisions[r["key"]] = d
        self._refresh_row(r)

    def _refresh_row(self, r: dict) -> None:
        sel = self.listbox.curselection()[0]
        self.listbox.delete(sel)
        self.listbox.insert(sel, self._list_text(r))
        self.listbox.selection_set(sel)
        reviewed = sum(1 for x in self.shown if x["key"] in self._decisions_for(x))
        self.status.configure(text=f"{reviewed} of {len(self.shown)} reviewed (not saved yet)")

    # --- picture
    def _box_at(self, r: dict, frame: int) -> tuple[float, float, float, float] | None:
        """Box (x, y, w, h) at a frame, interpolated between stored points."""
        path = r["path"]
        if not path or frame < path[0][0] - 2 or frame > path[-1][0] + 2:
            return None
        prev = path[0]
        for p in path:
            if p[0] >= frame:
                if p[0] == prev[0]:
                    return tuple(p[1:5])
                t = (frame - prev[0]) / (p[0] - prev[0])
                return tuple(prev[k] + t * (p[k] - prev[k]) for k in range(1, 5))
            prev = p
        return tuple(path[-1][1:5])

    def _draw(self, rgb, r: dict, frame: int) -> None:
        from PIL import Image, ImageDraw, ImageTk

        img = Image.fromarray(rgb).resize((self.disp_w, self.disp_h))
        draw = ImageDraw.Draw(img)
        s = self.scale
        for i, g in enumerate(self.data.get("gates") or []):
            draw.line([(g["x1"] * s, g["y1"] * s), (g["x2"] * s, g["y2"] * s)], fill=GATE_COLORS[i % len(GATE_COLORS)], width=3)
            draw.text(((g["x1"] + g["x2"]) / 2 * s, (g["y1"] + g["y2"]) / 2 * s - 12), g["name"],
                      fill=GATE_COLORS[i % len(GATE_COLORS)])
        pts = [((p[1] + p[3] / 2) * s, (p[2] + p[4] / 2) * s) for p in r["path"]]
        if len(pts) > 1:
            draw.line(pts, fill="#ffd400", width=2)
        if pts:
            draw.ellipse([pts[0][0] - 5, pts[0][1] - 5, pts[0][0] + 5, pts[0][1] + 5], fill="#22cc44")
            draw.ellipse([pts[-1][0] - 5, pts[-1][1] - 5, pts[-1][0] + 5, pts[-1][1] + 5], fill="#ee3333")
        box = self._box_at(r, frame)
        if box:
            x, y, w, h = (v * s for v in box)
            draw.rectangle([x, y, x + w, y + h], outline="#00e5ff", width=3)
            draw.text((x + 2, max(0, y - 12)), f"car {r['key']}", fill="#00e5ff")
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.itemconfigure(self._img_id, image=self._photo)
        t = frame / self.fps
        self.time_label.configure(text=f"{int(t // 60)}:{t % 60:04.1f}  (frame {frame})")
        self._sync_slider(r, frame)

    def _blank(self):
        import numpy as np

        return np.full((self.data.get("height") or 1080, self.data.get("width") or 1920, 3), 40, dtype="uint8")

    def _read(self, frame: int, seek: bool = True):
        if self.video is None:
            return self._blank()
        import cv2

        if self._cap is None:
            self._cap = cv2.VideoCapture(str(self.video))
        if seek:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame - 1))  # OTVision frames start at 1
        ok, bgr = self._cap.read()
        if not ok:
            return self._blank()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _jump(self, where: str) -> None:
        r = self._current()
        if r is None:
            return
        self._stop()
        if where == "problem":
            frame = self._problem_frame(r)
        else:
            frame = {"first": r["first_frame"], "last": r["last_frame"],
                     "mid": (r["first_frame"] + r["last_frame"]) // 2}[where]
        self._play_frame = frame
        self._draw(self._read(frame), r, frame)

    def _toggle_play(self) -> None:
        if self.labeling:
            return
        if self._play_job is not None:
            self._stop()
            return
        r = self._current()
        if r is None:
            return
        lead = int(self.fps)  # a second before and after
        if not (r["first_frame"] - lead <= self._play_frame < r["last_frame"] + lead):
            self._play_frame = max(1, r["first_frame"] - lead)
        self.play_btn.configure(text="❚❚ Pause")
        self._play_step(r, first=True)

    def _play_step(self, r: dict, first: bool = False) -> None:
        speed = float(self.speed.get().rstrip("×") or 1)
        skip = max(1, int(round(speed)))  # at 2× and 4× skip frames rather than rush the display
        frame = self._play_frame
        rgb = self._read(frame, seek=first)
        for _ in range(skip - 1):
            if self._cap is not None:
                self._cap.grab()
        self._draw(rgb, r, frame)
        self._play_frame = frame + skip
        if self._play_frame > r["last_frame"] + int(self.fps):
            self._stop()
            return
        delay = int(1000 / self.fps * skip / speed)
        self._play_job = self.after(max(1, delay), lambda: self._play_step(r))

    def _stop(self) -> None:
        if self._play_job is not None:
            self.after_cancel(self._play_job)
            self._play_job = None
        self.play_btn.configure(text="▶ Play")

    # --- slider
    def _slider_range(self, r: dict) -> tuple[int, int]:
        """The vehicle's frames plus two seconds either side."""
        lead = int(self.fps * 2)
        last = int(self.data.get("frames") or 0) or r["last_frame"] + lead
        return max(1, r["first_frame"] - lead), min(last, r["last_frame"] + lead)

    def _sync_slider(self, r: dict, frame: int) -> None:
        lo, hi = self._slider_range(r)
        self._slider_quiet = True
        self.slider.configure(from_=lo, to=max(hi, lo + 1))
        self.frame_var.set(frame)
        self._slider_quiet = False
        fmt = lambda f: f"{int(f / self.fps // 60)}:{int(f / self.fps % 60):02d}"
        self.slider_start.configure(text=fmt(lo))
        self.slider_end.configure(text=fmt(hi))

    def _on_slide(self, _value: str) -> None:
        if self._slider_quiet or self.labeling:
            return
        self._stop()
        # Wait until the slider rests briefly: seeking a video is slow.
        if self._slide_job is not None:
            self.after_cancel(self._slide_job)
        self._slide_job = self.after(60, self._show_slider_frame)

    def _show_slider_frame(self) -> None:
        self._slide_job = None
        r = self._current()
        if r is None:
            return
        frame = int(round(float(self.slider.get())))
        self._play_frame = frame
        self._draw(self._read(frame), r, frame)

    def _nudge(self, delta: int) -> None:
        """Arrow keys step one frame back or forward."""
        if self.labeling or self._play_job is not None:
            return
        if self.focus_get() is self.listbox:
            return  # arrows there move through the list
        r = self._current()
        if r is None:
            return
        lo, hi = self._slider_range(r)
        frame = min(max(self._play_frame + delta, lo), hi)
        self._play_frame = frame
        self._draw(self._read(frame), r, frame)

    # --- problem frame
    def _problem_frame(self, r: dict) -> int:
        """The frame where the program most likely got confused: the middle
        of the longest stretch where the vehicle wasn't detected; for a
        split-off piece, where it was cut; otherwise the last frame."""
        path = r.get("path") or []
        best_gap, best_frame = 0, None
        for a, b in zip(path, path[1:]):
            if b[0] - a[0] > best_gap:
                best_gap, best_frame = b[0] - a[0], (a[0] + b[0]) // 2
        typical = 5
        if path and len(path) > 2:
            steps = sorted(b[0] - a[0] for a, b in zip(path, path[1:]))
            typical = steps[len(steps) // 2]
        if best_frame is not None and best_gap > 3 * typical:
            return best_frame
        flags = " ".join(r.get("flags") or [])
        key = str(r.get("key", ""))
        if "Split off" in flags and key[-1:].isalpha() and key[-1:] != "a":
            return r["first_frame"]
        return r["last_frame"]

    # --- labeling
    def _labels_dir(self) -> Path:
        xlsx = Path(self.data.get("xlsx") or str(self.data_path).replace("_data.json", ".xlsx"))
        return xlsx.parent / "training_labels"

    def _label_name(self, frame: int) -> str:
        stem = Path(self.video).stem if self.video else Path(self.data_path).stem.replace("_summary_data", "")
        return f"{stem}_f{frame:06d}"

    def _start_labeling(self) -> None:
        if self.video is None:
            messagebox.showinfo("No video", "The video wasn't found, so there's no frame to label.", parent=self)
            return
        if self.labeling:
            return
        self._stop()
        r = self._current()
        frame = self._play_frame or (r["first_frame"] if r else 1)
        self._label_frame = frame
        self._label_rgb = self._read(frame)
        self.labeling = True
        self.decision_frame.pack_forget()
        self.label_bar.pack(fill="x")
        self.label_btn.state(["disabled"])
        self.slider.state(["disabled"])
        self._show_plain(self._label_rgb, frame)
        self.label_boxes = []
        self._label_sel = None
        existing = self._labels_dir() / "labels" / f"{self._label_name(frame)}.txt"
        if existing.exists():
            self._load_label_file(existing)
            self.label_status.configure(text=f"Loaded the boxes you saved earlier for frame {frame}.")
        else:
            for rec in self.data["records"]:
                box = self._box_at(rec, frame)
                if box and box[2] > 2 and box[3] > 2 and not any(
                    _iou(box, (b["x"], b["y"], b["w"], b["h"])) > 0.7 for b in self.label_boxes
                ):  # pieces of one split track share a box at the cut
                    cls = rec.get("class") if rec.get("class") in LABEL_CLASSES else "car"
                    self._add_box(*box, cls)
            self.label_status.configure(
                text=f"Frame {frame}: {len(self.label_boxes)} box(es) from the program. Fix them, then Save boxes.")
        self._redraw_boxes()

    def _stop_labeling(self) -> None:
        if not self.labeling:
            return
        self.labeling = False
        for b in self.label_boxes:
            self.canvas.delete(b["item"])
            self.canvas.delete(b["text"])
        self.label_boxes = []
        self._label_sel = None
        self.label_bar.pack_forget()
        self.decision_frame.pack(fill="x")
        self.label_btn.state(["!disabled"])
        self.slider.state(["!disabled"])
        r = self._current()
        if r is not None:
            self._draw(self._label_rgb if self._label_rgb is not None else self._read(self._label_frame),
                       r, self._label_frame)

    def _show_plain(self, rgb, frame: int) -> None:
        from PIL import Image, ImageTk

        img = Image.fromarray(rgb).resize((self.disp_w, self.disp_h))
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.itemconfigure(self._img_id, image=self._photo)
        t = frame / self.fps
        self.time_label.configure(text=f"{int(t // 60)}:{t % 60:04.1f}  (frame {frame})")

    def _add_box(self, x: float, y: float, w: float, h: float, cls: str) -> dict:
        b = {"x": x, "y": y, "w": w, "h": h, "cls": cls,
             "item": self.canvas.create_rectangle(0, 0, 0, 0, width=2),
             "text": self.canvas.create_text(0, 0, anchor="sw", font=("Helvetica", 10, "bold"))}
        self.label_boxes.append(b)
        return b

    def _redraw_boxes(self) -> None:
        s = self.scale
        for b in self.label_boxes:
            sel = b is self._label_sel
            color = "#ffd400" if sel else "#00e5ff"
            x0, y0 = b["x"] * s, b["y"] * s
            self.canvas.coords(b["item"], x0, y0, x0 + b["w"] * s, y0 + b["h"] * s)
            self.canvas.itemconfigure(b["item"], outline=color, width=3 if sel else 2)
            self.canvas.coords(b["text"], x0 + 2, max(10, y0 - 1))
            self.canvas.itemconfigure(b["text"], text=b["cls"], fill=color)
        n = len(self.label_boxes)
        self.label_status.configure(text=f"Frame {self._label_frame}: {n} box(es)."
                                    + (" Selected box shown in yellow." if self._label_sel else ""))

    def _box_hit(self, cx: float, cy: float) -> tuple[dict, str] | None:
        """The box under the pointer, and whether a corner or the body."""
        s = self.scale
        for b in reversed(self.label_boxes):
            x0, y0, x1, y1 = b["x"] * s, b["y"] * s, (b["x"] + b["w"]) * s, (b["y"] + b["h"]) * s
            for name, (hx, hy) in {"nw": (x0, y0), "ne": (x1, y0), "sw": (x0, y1), "se": (x1, y1)}.items():
                if abs(cx - hx) <= LABEL_HANDLE and abs(cy - hy) <= LABEL_HANDLE:
                    return b, name
        for b in reversed(self.label_boxes):
            x0, y0, x1, y1 = b["x"] * s, b["y"] * s, (b["x"] + b["w"]) * s, (b["y"] + b["h"]) * s
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                return b, "body"
        return None

    def _label_press(self, event: tk.Event) -> None:
        if not self.labeling:
            return
        cx = min(max(event.x, 0), self.disp_w)
        cy = min(max(event.y, 0), self.disp_h)
        hit = self._box_hit(cx, cy)
        if hit:
            b, part = hit
            self._label_sel = b
            self.label_class.set(b["cls"])
            self._label_drag = (part, b, cx, cy, b["x"], b["y"], b["w"], b["h"])
        else:
            s = self.scale
            b = self._add_box(cx / s, cy / s, 0, 0, self.label_class.get())
            self._label_sel = b
            self._label_drag = ("new", b, cx, cy, cx / s, cy / s, 0, 0)
        self._redraw_boxes()

    def _label_motion(self, event: tk.Event) -> None:
        if not self.labeling or not self._label_drag:
            return
        part, b, sx, sy, bx, by, bw, bh = self._label_drag
        s = self.scale
        cx = min(max(event.x, 0), self.disp_w)
        cy = min(max(event.y, 0), self.disp_h)
        dx, dy = (cx - sx) / s, (cy - sy) / s
        W, H = self.disp_w / s, self.disp_h / s
        if part == "body":
            b["x"] = min(max(bx + dx, 0), W - bw)
            b["y"] = min(max(by + dy, 0), H - bh)
        else:
            x0, y0, x1, y1 = bx, by, bx + bw, by + bh
            if part == "new":
                x1, y1 = cx / s, cy / s
            else:
                if "w" in part:
                    x0 = bx + dx
                if "e" in part:
                    x1 = bx + bw + dx
                if "n" in part:
                    y0 = by + dy
                if "s" in part:
                    y1 = by + bh + dy
            b["x"], b["y"] = min(x0, x1), min(y0, y1)
            b["w"], b["h"] = abs(x1 - x0), abs(y1 - y0)
        self._redraw_boxes()

    def _label_release(self, _event: tk.Event) -> None:
        if not self.labeling or not self._label_drag:
            return
        part, b = self._label_drag[0], self._label_drag[1]
        self._label_drag = None
        # A click on an empty spot (or a tiny drag) makes no new box.
        if part == "new" and (b["w"] * self.scale < 4 or b["h"] * self.scale < 4):
            self._remove_box(b)
        self._redraw_boxes()

    def _remove_box(self, b: dict) -> None:
        self.canvas.delete(b["item"])
        self.canvas.delete(b["text"])
        self.label_boxes.remove(b)
        if self._label_sel is b:
            self._label_sel = None

    def _delete_selected_box(self) -> None:
        if self.labeling and self._label_sel is not None:
            self._remove_box(self._label_sel)
            self._redraw_boxes()

    def _clear_boxes(self) -> None:
        for b in list(self.label_boxes):
            self._remove_box(b)
        self._redraw_boxes()

    def _set_selected_class(self) -> None:
        if self._label_sel is not None:
            self._label_sel["cls"] = self.label_class.get()
            self._redraw_boxes()

    def _load_label_file(self, path: Path) -> None:
        W, H = self.data.get("width") or 1920, self.data.get("height") or 1080
        by_id = {v: k for k, v in LABEL_CLASSES.items()}
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cid, xc, yc, w, h = int(parts[0]), *map(float, parts[1:])
            self._add_box((xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H, by_id.get(cid, "car"))

    def _save_labels(self) -> None:
        """Write the frame as a JPEG and the boxes in YOLO format
        (class x_center y_center width height, all 0-1), the layout YOLO
        training expects: training_labels/images and training_labels/labels."""
        import cv2

        root = self._labels_dir()
        (root / "images").mkdir(parents=True, exist_ok=True)
        (root / "labels").mkdir(parents=True, exist_ok=True)
        name = self._label_name(self._label_frame)
        rgb = self._label_rgb
        H, W = rgb.shape[:2]
        cv2.imwrite(str(root / "images" / f"{name}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        for b in self.label_boxes:
            x0, y0 = max(b["x"], 0), max(b["y"], 0)
            x1, y1 = min(b["x"] + b["w"], W), min(b["y"] + b["h"], H)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            lines.append(f"{LABEL_CLASSES[b['cls']]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                         f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (root / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        train_detector.register(root)
        total = train_detector.status()["frames"]
        self.label_status.configure(
            text=f"Saved {len(lines)} box(es) for frame {self._label_frame}. "
                 f"{total} boxed frame(s) so far across all videos (Train Detector… uses them).")
        self.log(f"Saved {len(lines)} labeled box(es) to {root / 'labels' / (name + '.txt')}")

    # --- save
    def _changed_sources(self) -> list[int]:
        return [i for i, src in enumerate(self.sources)
                if report_extras.load_review(src["review_path"]) != src["decisions"]]

    def _save(self) -> None:
        if self._busy:
            return
        changed = self._changed_sources()
        if not changed:
            self.status.configure(text="Nothing new to save.")
            return
        jobs = []
        for i in changed:
            src = self.sources[i]
            report_extras.save_review(src["review_path"], src["decisions"])
            argv = list(src["data"].get("argv") or [])
            if argv:
                jobs.append((i, argv))
        if not jobs:
            messagebox.showinfo("Saved", "Saved your choices. They'll be used next time "
                                "these videos are summarized.", parent=self)
            return
        self._busy = True
        self.save_btn.configure(state="disabled")
        self.status.configure(text="Updating the spreadsheet…")
        self._result_q: "queue.Queue[tuple]" = queue.Queue()
        threading.Thread(target=self._rebuild, args=(jobs,), daemon=True).start()
        self.after(200, self._poll_rebuild)

    def _poll_rebuild(self) -> None:
        try:
            error, notes = self._result_q.get_nowait()
        except queue.Empty:
            self.after(200, self._poll_rebuild)
            return
        self._rebuilt(error, notes)

    def _rebuild(self, jobs: list[tuple[int, list[str]]]) -> None:
        notes: list[str] = []
        try:
            sites: set[str] = set()
            for i, argv in jobs:
                proc = subprocess.run(
                    [*PYTHON_CMD, "summarize_tracks.py"] + argv,
                    cwd=SCRIPT_DIR, capture_output=True, text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(proc.stdout[-1500:] + proc.stderr[-1500:])
                notes += [line.strip() for line in proc.stdout.splitlines() if "skipped review decision" in line]
                sites.update(site_profiles.sites_using(self.sources[i]["data_path"]))
            for site in sorted(sites):
                site_profiles.rebuild(site)
                notes.append(f"Updated {site}'s spreadsheet too.")
            self._result_q.put((None, notes))
        except Exception as exc:  # noqa: BLE001
            self._result_q.put((str(exc), notes))

    def _rebuilt(self, error: str | None, notes: list[str]) -> None:
        self._busy = False
        self.save_btn.configure(state="normal")
        if error:
            self.status.configure(text="Update failed")
            messagebox.showerror("Couldn't update", error, parent=self)
            return
        for i, src in enumerate(self.sources):
            try:
                src["data"] = report_extras.load_data(src["data_path"])
            except Exception:  # noqa: BLE001
                pass
        current = self._src_index
        self._src_index = -1  # reload this video's data on the next select
        self._set_source_attrs(current)
        sel = self.listbox.curselection()
        self._fill_list()
        if sel and sel[0] < len(self.shown):
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(sel[0])
            self._on_select()
        self.status.configure(text="Saved; spreadsheet updated.")
        self.log("Review saved and spreadsheet updated." + ("\n  " + "\n  ".join(notes) if notes else ""))
        messagebox.showinfo("Updated", "Your choices are saved and the spreadsheet is updated."
                            + ("\n\n" + "\n".join(notes) if notes else ""), parent=self)

    def _close(self) -> None:
        self._stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._changed_sources() and not messagebox.askyesno(
            "Unsaved choices", "You have choices that aren't saved. Close anyway?", parent=self
        ):
            return
        self.destroy()


class TrainingWindow(tk.Toplevel):
    """Fine-tune the detector on the frames boxed under "✎ Box the cars…"."""

    def __init__(self, master: tk.Misc, app: "TrafficAnalyzerGUI") -> None:
        super().__init__(master)
        self.app = app
        self.title("Train Detector on Your Boxes")
        self.geometry("620x420")
        self._proc: subprocess.Popen | None = None
        self._q: "queue.Queue[str | None]" = queue.Queue()
        pad = {"padx": 12, "pady": 4}
        ttk.Label(self, wraplength=590, justify="left", text=(
            "Each frame you save under Review Flagged → ✎ Box the cars… is a lesson for the "
            "detector. Box EVERY vehicle in the frame (parked ones too): a vehicle left "
            "unboxed teaches it that this is not a vehicle. Frames where it missed cars "
            "help most.\n\nTraining fine-tunes a copy of yolov8s, then tests it on boxed "
            "frames it didn't learn from. It's only kept if it finds more of your vehicles "
            "than the model you have now. Takes roughly 5–20 minutes; your normal models "
            "are never changed.")).pack(anchor="w", **pad)
        self.status_lbl = ttk.Label(self, wraplength=590, justify="left", font=("Helvetica", 12, "bold"))
        self.status_lbl.pack(anchor="w", **pad)
        row = ttk.Frame(self)
        row.pack(fill="x", **pad)
        self.start_btn = ttk.Button(row, text="Start Training", command=self._start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(row, text="Stop", command=self._cancel, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        ttk.Button(row, text="Close", command=self._close).pack(side="right")
        self.out = scrolledtext.ScrolledText(self, height=10, state="disabled", font=("Menlo", 10))
        self.out.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._refresh()

    def _refresh(self) -> None:
        s = train_detector.status()
        text = train_detector.advice(s)
        if s["has_model"]:
            text += f"\nYou already have a trained model (from {s['trained_on']} frames)."
        self.status_lbl.configure(text=text)
        enough = s["frames"] >= train_detector.MIN_FRAMES
        self.start_btn.state(["!disabled"] if enough else ["disabled"])

    def _write(self, line: str) -> None:
        self.out.configure(state="normal")
        self.out.insert("end", line + "\n")
        self.out.see("end")
        self.out.configure(state="disabled")

    def _start(self) -> None:
        if self.app.running:
            messagebox.showinfo("Busy", "A video is being processed. Train once it's done, "
                                "since both need the graphics chip.", parent=self)
            return
        imgsz = self.app._image_size_value() or 640
        self.start_btn.state(["disabled"])
        self.stop_btn.state(["!disabled"])
        self.app.train_btn.state(["disabled"])
        self._write(f"Starting (image size {imgsz}, same as your processing setting)…")
        self._proc = subprocess.Popen(
            [*PYTHON_CMD, "train_detector.py", "--imgsz", str(imgsz)],
            cwd=SCRIPT_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        self.after(200, self._poll)

    def _pump(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            self._q.put(line.rstrip("\n"))
        self._proc.wait()
        self._q.put(None)

    def _poll(self) -> None:
        try:
            while True:
                line = self._q.get_nowait()
                if line is None:
                    self._finished()
                    return
                # Keep the per-batch progress bars out; show epochs and results.
                if "it/s]" in line or "s/it]" in line:
                    if "100%" not in line:
                        continue
                    line = line.split("\r")[-1]
                self._write(line)
                if line.startswith(("RESULT:", "  ", "Training", "Testing", "You have")):
                    self.app._log("[training] " + line)
        except (queue.Empty, tk.TclError):
            pass
        try:
            if self.winfo_exists():
                self.after(200, self._poll)
        except tk.TclError:
            pass

    def _finished(self) -> None:
        code = self._proc.returncode if self._proc else -1
        self._proc = None
        self.stop_btn.state(["disabled"])
        self.app.train_btn.state(["!disabled"])
        self._write("Done." if code == 0 else f"Stopped (exit {code}).")
        self.app.model_box.configure(values=model_choices())
        self._refresh()

    def _cancel(self) -> None:
        if self._proc is not None:
            self._proc.terminate()

    def _close(self) -> None:
        if self._proc is not None:
            if not messagebox.askyesno("Training running", "Stop training and close?", parent=self):
                return
            self._proc.terminate()
            self.app.train_btn.state(["!disabled"])
        self.destroy()


def main() -> None:
    root = tk.Tk()
    TrafficAnalyzerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
