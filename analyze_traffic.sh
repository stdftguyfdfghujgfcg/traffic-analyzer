#!/usr/bin/env bash
#
# Runs the full OTVision traffic-analysis pipeline on one video:
# detect -> track -> summarize, with an optional annotated-video step.
#
# Usage:
#   ./analyze_traffic.sh "/path/to/video.mp4" [options]
#   ./analyze_traffic.sh video1.mov video2.mov ... [options]   (batch: runs
#        them one after another with the same options, keeps going if one
#        fails, and builds one combined workbook at the end)
#
# Options:
#   --start-time YYYY-MM-DD_HH-MM-SS   Recording start time (default: file's
#                                      modification time)
#   --weights MODEL                    YOLO weights, e.g. yolov8s (default),
#                                      yolov8n (faster), yolov8m (more accurate)
#   --annotate                         Also render a video with detection boxes
#                                      drawn on it (slower, useful for a
#                                      visual sanity check)
#   --traffic free|congested|heavy     How readily to bridge tracking gaps.
#                                      heavy (default) suits stop-and-go
#                                      intersections; use free for uninterrupted
#                                      flowing traffic (fewer false merges) or
#                                      congested as a middle ground.
#   --min-move-ratio N                 A vehicle must move at least N car-widths
#                                      from where it was first seen to count as
#                                      through-traffic; anything less is treated
#                                      as parked/stationary and excluded from the
#                                      through-traffic count (default: 0.8)
#   --edge-labels SPEC                 Rename the frame edges used for turning-
#                                      movement direction, e.g.
#                                      "Top=North,Right=East,Bottom=South,Left=West"
#                                      if you know the camera's real-world
#                                      orientation. Default: Top/Right/Bottom/Left.
#                                      Ignored if a gates file is used (see below).
#   --gates PATH                       Path to a gates JSON file (named road lines,
#                                      drawn via the GUI's "Mark Roads" tool) used
#                                      to classify turning movements by real road
#                                      name instead of frame edges. Default: auto-
#                                      detect "<video>_gates.json" next to the video.
#   --site NAME                        Use a saved intersection (made in the GUI):
#                                      its roads are used unless --gates is
#                                      given, and the results are added to
#                                      "<NAME> - all videos.xlsx".
#   --keep-awake                       Stop the Mac from going to sleep while
#                                      this runs (uses macOS "caffeinate").
#                                      Closing the lid still sleeps the Mac;
#                                      the GUI has a lid-closed option for that.

set -e

SCRIPT_DIR=$(cd -P "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)
cd "$SCRIPT_DIR"
# Run the pipeline with the project's .venv (made by install.command or by
# "python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt");
# fall back to "uv run" if there is no .venv yet.
if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
  PY="$SCRIPT_DIR/.venv/bin/python"
elif command -v uv &>/dev/null; then
  PY="uv run --no-dev python"
else
  PY=""
fi

if [ $# -lt 1 ]; then
  echo "Usage: $0 \"/path/to/video.mp4\" [more videos...] [--start-time YYYY-MM-DD_HH-MM-SS] [--weights yolov8s] [--annotate] [--site NAME]"
  exit 1
fi

VIDEOS=()
while [ $# -gt 0 ] && [[ "$1" != --* ]]; do
  VIDEOS+=("$1")
  shift
done

if [ ${#VIDEOS[@]} -gt 1 ]; then
  # Batch: run this script once per video with the same options.
  BATCH_LIST=$(mktemp)
  FAILED=()
  KEEP=()
  for a in "$@"; do [ "$a" = "--keep-awake" ] && KEEP=(--keep-awake); done
  if [ ${#KEEP[@]} -gt 0 ] && command -v caffeinate &>/dev/null; then
    caffeinate -i -m -s -w $$ &
  fi
  N=0
  for V in "${VIDEOS[@]}"; do
    N=$((N + 1))
    echo
    echo "######## Video $N of ${#VIDEOS[@]}: $(basename "$V") ########"
    if ! OTV_BATCH_LIST="$BATCH_LIST" "$0" "$V" "$@"; then
      FAILED+=("$V")
      echo "ERROR on $V; going on with the next video."
    fi
  done
  SITE_GIVEN=false
  for a in "$@"; do [ "$a" = "--site" ] && SITE_GIVEN=true; done
  DATA_FILES=()
  while IFS= read -r line; do [ -n "$line" ] && DATA_FILES+=("$line"); done < "$BATCH_LIST"
  rm -f "$BATCH_LIST"
  if [ "$SITE_GIVEN" = false ] && [ ${#DATA_FILES[@]} -gt 1 ]; then
    COMBINED="$(dirname "${DATA_FILES[0]}")/Batch $(date "+%Y-%m-%d %H-%M") - combined.xlsx"
    $PY report_extras.py "${DATA_FILES[@]}" --out "$COMBINED" --title "Batch run"
  fi
  echo
  echo "Batch finished: $(( ${#VIDEOS[@]} - ${#FAILED[@]} )) of ${#VIDEOS[@]} videos done."
  for F in "${FAILED[@]}"; do echo "  failed: $F"; done
  [ ${#FAILED[@]} -eq 0 ]
  exit $?
fi

INPUT_VIDEO=${VIDEOS[0]}

START_TIME=""
WEIGHTS="yolov8s"
ANNOTATE=false
TRAFFIC="heavy"
MIN_MOVE_RATIO="0.8"
EDGE_LABELS=""
GATES_PATH=""
KEEP_AWAKE=false
SITE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --start-time)
      START_TIME="$2"
      shift 2
      ;;
    --weights)
      WEIGHTS="$2"
      shift 2
      ;;
    --annotate)
      ANNOTATE=true
      shift
      ;;
    --traffic)
      TRAFFIC="$2"
      shift 2
      ;;
    --min-move-ratio)
      MIN_MOVE_RATIO="$2"
      shift 2
      ;;
    --edge-labels)
      EDGE_LABELS="$2"
      shift 2
      ;;
    --gates)
      GATES_PATH="$2"
      shift 2
      ;;
    --keep-awake)
      KEEP_AWAKE=true
      shift
      ;;
    --site)
      SITE="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

case "$TRAFFIC" in
  free)
    SIGMA_IOU=0.38
    T_MISS_MAX=51
    SIGMA_L=0.27
    ;;
  congested)
    SIGMA_IOU=0.20
    T_MISS_MAX=150
    SIGMA_L=0.27
    ;;
  heavy)
    SIGMA_IOU=0.10
    T_MISS_MAX=250
    SIGMA_L=0.34
    ;;
  *)
    echo "Unknown --traffic value: $TRAFFIC (expected free, congested, or heavy)"
    exit 1
    ;;
esac

if [ ! -f "$INPUT_VIDEO" ]; then
  echo "Error: video not found: $INPUT_VIDEO"
  exit 1
fi

if [ -z "$PY" ]; then
  echo "Error: no Python environment found. Run ./install.command first (see README.md)."
  exit 1
fi

if [ "$KEEP_AWAKE" = true ]; then
  if command -v caffeinate &>/dev/null; then
    # -w $$ ends caffeinate automatically when this script exits.
    caffeinate -i -m -s -w $$ &
    echo "Keep-awake: on (the Mac won't go to sleep by itself while this runs)."
  else
    echo "Keep-awake: 'caffeinate' not found (macOS only); continuing without it."
  fi
fi

DIR=$(cd -P "$(dirname "$INPUT_VIDEO")" >/dev/null 2>&1 && pwd)
BASENAME=$(basename "$INPUT_VIDEO")
STEM="${BASENAME%.*}"
EXT="${BASENAME##*.}"

if [ -z "$GATES_PATH" ] && [ -n "$SITE" ]; then
  GATES_PATH=$($PY site_profiles.py gates "$SITE" "$INPUT_VIDEO")
  if [ -n "$GATES_PATH" ]; then
    echo "Using roads from intersection '$SITE': $GATES_PATH"
  else
    echo "Intersection '$SITE' has no roads marked yet; turning movements will use the frame edges."
  fi
fi

if [ -z "$GATES_PATH" ] && [ -f "$DIR/${STEM}_gates.json" ]; then
  GATES_PATH="$DIR/${STEM}_gates.json"
  echo "Found gates file: $GATES_PATH"
fi

# OTVision requires the filename to encode <hostname>_YYYY-MM-DD_HH-MM-SS.
# If it doesn't already, create a symlink with a proper timestamp so the
# original file is left untouched.
if [[ "$BASENAME" =~ _[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}\.[^.]+$ ]]; then
  VIDEO_TO_PROCESS="$INPUT_VIDEO"
  echo "Filename already has a valid timestamp: $BASENAME"
else
  if [ -z "$START_TIME" ]; then
    START_TIME=$(date -r "$INPUT_VIDEO" "+%Y-%m-%d_%H-%M-%S")
    echo "No --start-time given; using the file's modification time: $START_TIME"
    echo "(Pass --start-time YYYY-MM-DD_HH-MM-SS if that's wrong.)"
  fi
  LINK_NAME="${STEM}_${START_TIME}.${EXT}"
  LINK_PATH="$DIR/$LINK_NAME"
  ln -sf "$BASENAME" "$LINK_PATH"
  VIDEO_TO_PROCESS="$LINK_PATH"
  echo "Created symlink: $LINK_NAME -> $BASENAME"
fi

OTDET_PATH="${VIDEO_TO_PROCESS%.*}.otdet"
OTTRK_PATH="${VIDEO_TO_PROCESS%.*}.ottrk"

# Spreadsheet + rendered video both go into a shared "output" folder. If the
# video lives in an "input_videos" folder, "output" is created as its sibling
# (e.g. project/input_videos/.. -> project/output); otherwise "output" is created
# right next to the video.
DIR_NAME_LOWER=$(basename "$DIR" | tr '[:upper:]' '[:lower:]')
if [ "$DIR_NAME_LOWER" = "input_videos" ]; then
  OUTPUT_DIR="$(dirname "$DIR")/output"
else
  OUTPUT_DIR="$DIR/output"
fi
mkdir -p "$OUTPUT_DIR"
XLSX_PATH="$OUTPUT_DIR/${STEM}_summary.xlsx"

echo
echo "== Step 1/3: Detecting objects (weights=$WEIGHTS) =="
$PY detect.py --paths "$VIDEO_TO_PROCESS" --weights "$WEIGHTS" --log-level-console INFO

echo
echo "== Step 2/3: Tracking objects (traffic=$TRAFFIC, sigma-iou=$SIGMA_IOU, t-miss-max=$T_MISS_MAX, sigma-l=$SIGMA_L) =="
$PY track.py --paths "$OTDET_PATH" --sigma-iou "$SIGMA_IOU" --t-miss-max "$T_MISS_MAX" --sigma-l "$SIGMA_L" --log-level-console INFO

echo
echo "== Step 3/3: Summary (min-move-ratio=$MIN_MOVE_RATIO) =="
SUMMARIZE_ARGS=("$OTTRK_PATH" --min-move-ratio "$MIN_MOVE_RATIO" --xlsx-out "$XLSX_PATH")
if [ -n "$GATES_PATH" ]; then
  SUMMARIZE_ARGS+=(--gates "$GATES_PATH")
elif [ -n "$EDGE_LABELS" ]; then
  SUMMARIZE_ARGS+=(--edge-labels "$EDGE_LABELS")
fi
$PY summarize_tracks.py "${SUMMARIZE_ARGS[@]}"
DATA_PATH="$OUTPUT_DIR/${STEM}_summary_data.json"
if [ -f "$DATA_PATH" ]; then
  [ -n "$OTV_BATCH_LIST" ] && echo "$DATA_PATH" >> "$OTV_BATCH_LIST"
  if [ -n "$SITE" ]; then
    $PY site_profiles.py add "$SITE" "$DATA_PATH" "$OUTPUT_DIR" || echo "Couldn't update the intersection workbook."
  fi
fi

if [ "$ANNOTATE" = true ]; then
  ANNOTATED_PATH="$OUTPUT_DIR/${STEM}_annotated.mp4"
  echo
  echo "== Optional: rendering annotated video =="
  ANNOTATE_ARGS=(--video "$VIDEO_TO_PROCESS" --ottrk "$OTTRK_PATH" --out "$ANNOTATED_PATH" --min-move-ratio "$MIN_MOVE_RATIO")
  if [ -n "$GATES_PATH" ]; then
    ANNOTATE_ARGS+=(--gates "$GATES_PATH")
  fi
  $PY annotate_video.py "${ANNOTATE_ARGS[@]}"
fi

echo
echo "Done."
echo "Output folder: $OUTPUT_DIR"
echo "  ${STEM}_summary.xlsx"
if [ "$ANNOTATE" = true ]; then
  echo "  ${STEM}_annotated.mp4"
fi
echo "Detection/tracking data files (next to the source video):"
echo "  $OTDET_PATH"
echo "  $OTTRK_PATH"
