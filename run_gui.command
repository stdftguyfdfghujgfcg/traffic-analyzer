#!/usr/bin/env bash
DIR=$(cd -P "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)
cd "$DIR" || exit 1
"$DIR/.venv/bin/python" "$DIR/traffic_analyzer_gui.py"
