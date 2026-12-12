#!/bin/bash
# Install / remove the daily longitudinal panel round as a launchd agent.
#
# The panel is the one measurement in this project that cannot be backfilled,
# so it has to start now and keep running whether or not anyone is watching.
# A round is ~600 read-only requests at 1.5/s, about seven minutes, once a day.
#
#   ./schedule_panel.sh install    register and start the daily round
#   ./schedule_panel.sh status     is it registered, and what has it collected
#   ./schedule_panel.sh remove     unregister it (collected data is kept)

set -u
LABEL="sec27.retraction.panel"
PLIST="$HOME/Library/LaunchAgents/${LABEL}.plist"
CODE="$(cd "$(dirname "$0")" && pwd)"
PY="$(command -v python3)"
LOG="/tmp/${LABEL}.log"

case "${1:-}" in
install)
    mkdir -p "$HOME/Library/LaunchAgents"
    cat > "$PLIST" <<PLIST_EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PY}</string>
    <string>${CODE}/panel.py</string>
  </array>
  <key>WorkingDirectory</key><string>${CODE}</string>
  <key>StandardOutPath</key><string>${LOG}</string>
  <key>StandardErrorPath</key><string>${LOG}</string>
  <key>StartCalendarInterval</key>
  <dict><key>Hour</key><integer>4</integer><key>Minute</key><integer>17</integer></dict>
  <key>RunAtLoad</key><false/>
</dict>
</plist>
PLIST_EOF
    launchctl unload "$PLIST" 2>/dev/null
    launchctl load "$PLIST" && echo "installed: daily round at 04:17"
    echo "  plist: $PLIST"
    echo "  log:   $LOG"
    echo "  stop with: $0 remove"
    ;;
status)
    if launchctl list | grep -q "$LABEL"; then
        echo "registered: yes"
    else
        echo "registered: no"
    fi
    R="${CODE}/../eval/results/panel_rounds.jsonl"
    if [ -f "$R" ]; then
        echo "rounds collected: $(wc -l < "$R" | tr -d ' ')"
        "$PY" - "$R" <<'PYEOF'
import json, sys
rounds=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for r in rounds[-3:]:
    print(f"  {r['round_utc']}  probed={r['probed']}  "
          f"throttles={r['throttles']}  {r['counts']}")
PYEOF
    else
        echo "rounds collected: 0"
    fi
    ;;
remove)
    launchctl unload "$PLIST" 2>/dev/null
    rm -f "$PLIST"
    echo "removed. collected rounds are kept in eval/results/panel_rounds.jsonl"
    ;;
*)
    echo "usage: $0 {install|status|remove}"
    exit 1
    ;;
esac
