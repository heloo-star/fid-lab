#!/bin/bash
# Moves the whole FID Lab project (code, .venv, data, results) onto an external drive.
# FID Lab.app in ~/Applications then finds it at /Volumes/<drive>/fid-tester whenever the drive is plugged in.
#
#   tools/move_to_drive.sh /Volumes/MyDrive
#
# The original folder is kept as ~/fid-tester.moved until you delete it yourself.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
VOL="${1:?usage: tools/move_to_drive.sh /Volumes/<drive>}"
VOL="${VOL%/}"
DEST="$VOL/fid-tester"

[ -d "$VOL" ] || { echo "No drive at $VOL. Connected drives:"; ls /Volumes; exit 1; }
case "$SRC" in "$VOL"/*) echo "The project is already on $VOL."; exit 1;; esac
[ -e "$DEST" ] && { echo "$DEST already exists; remove or rename it first."; exit 1; }

# The Python environment (.venv) relies on symlinks, which exFAT/FAT drives cannot store.
FS="$(diskutil info "$VOL" | awk -F': *' '/File System Personality/ {print $2}')"
case "$FS" in
  *APFS*|*HFS*|*"Mac OS"*) ;;
  *) echo "$VOL is formatted as '$FS'. FID Lab needs APFS (or Mac OS Extended)."
     echo "Reformat it in Disk Utility (this erases the drive), then run this again."; exit 1;;
esac

NEED_KB=$(du -sk "$SRC" | cut -f1)
FREE_KB=$(df -k "$VOL" | awk 'NR==2 {print $4}')
echo "Project: $((NEED_KB / 1048576)) GB · free on drive: $((FREE_KB / 1048576)) GB"
[ "$FREE_KB" -gt $((NEED_KB + 1048576)) ] || { echo "Not enough free space on $VOL."; exit 1; }

# Stop the app and its server so nothing writes while copying.
if curl -sf http://127.0.0.1:8765/api/busy | grep -q '"busy": *true'; then
  echo "An evaluation is still running in FID Lab. Let it finish, then run this again."; exit 1
fi
osascript -e 'tell application "FID Lab" to quit' >/dev/null 2>&1 || true
if [ -f "$SRC/data/server.pid" ]; then kill "$(cat "$SRC/data/server.pid")" 2>/dev/null || true; fi
sleep 1

echo "Copying to $DEST (several minutes for ~10 GB)…"
rsync -a --exclude '__pycache__' --exclude 'data/server.pid' "$SRC/" "$DEST/"

echo "Checking the copy…"
A=$(cd "$SRC" && find . -path ./data/server.pid -prune -o -name __pycache__ -prune -o -print | wc -l)
B=$(cd "$DEST" && find . -name __pycache__ -prune -o -print | wc -l)
[ "$A" -eq "$B" ] || { echo "File counts differ ($A vs $B). Original left untouched."; exit 1; }
(cd "$DEST" && .venv/bin/python -I -c "import sys; sys.path.insert(0, '.'); import store, torch; store.init()") \
  || { echo "The copied Python environment does not run. Original left untouched."; exit 1; }

mv "$SRC" "$HOME/fid-tester.moved"
echo
echo "Done. FID Lab now runs from $DEST whenever the drive is connected."
echo "Your old copy is at ~/fid-tester.moved. Once the app works from the drive, delete it to free the space:"
echo "  rm -rf ~/fid-tester.moved"
