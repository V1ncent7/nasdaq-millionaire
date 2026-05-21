#!/bin/bash
# Install macOS LaunchAgents for the always-on operator dashboard +
# daily portfolio signal cron.
#
# Idempotent — safe to re-run after updating the plist templates.
#
# Usage:
#   bash scripts/install_launchd.sh           # install / reload
#   bash scripts/install_launchd.sh status    # show launchctl list entries
#
# After install:
#   - Dashboard at http://127.0.0.1:8060 (auto-restart on crash)
#   - Daily signal runs at 07:30 local time, Mon-Fri
#   - Logs under logs/{dashboard,daily_signal}.{out,err}

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TEMPLATE_DIR="$PROJECT_ROOT/scripts/launchd"
TARGET_DIR="$HOME/Library/LaunchAgents"

COMMAND="${1:-install}"

status() {
    echo "────────── launchctl list ──────────"
    launchctl list | grep nasdaq-millionaire || echo "(no agents loaded)"
    echo ""
    echo "────────── dashboard health ──────────"
    if curl -s -o /dev/null -w "HTTP %{http_code}\n" -m 5 \
        http://127.0.0.1:8060/ 2>/dev/null \
        | grep -q "HTTP 200"; then
        echo "✓ Dashboard responding on http://127.0.0.1:8060"
    else
        echo "✗ Dashboard not responding (may still be booting)"
    fi
    echo ""
    echo "────────── last signal run ──────────"
    if [ -f "$PROJECT_ROOT/data/daily_signal_log.jsonl" ] && \
       [ -s "$PROJECT_ROOT/data/daily_signal_log.jsonl" ]; then
        tail -1 "$PROJECT_ROOT/data/daily_signal_log.jsonl" \
          | python3 -c "
import json, sys, datetime
r = json.loads(sys.stdin.read())
ts = r.get('ts_utc', '?')
print(f\"last run:       {ts}\")
print(f\"regime:         {r['regime']['regime']} × {r['regime']['size_multiplier']}\")
print(f\"actions:        🔴{r['n_stop_loss']} 🟠{r['n_take_profit']} 🔵{r['n_add']} 🟢{r['n_hold']}\")
print(f\"candidates:     {len(r.get('candidates', []))}\")
" 2>/dev/null || echo "(could not parse last record)"
    else
        echo "(no log yet — cron has not run)"
    fi
    echo ""
    if [ -s "$PROJECT_ROOT/logs/dashboard.err" ]; then
        echo "────────── recent dashboard errors ──────────"
        tail -10 "$PROJECT_ROOT/logs/dashboard.err"
    fi
    if [ -s "$PROJECT_ROOT/logs/daily_signal.err" ]; then
        echo "────────── recent signal errors ──────────"
        tail -10 "$PROJECT_ROOT/logs/daily_signal.err"
    fi
}

install_agents() {
    mkdir -p "$PROJECT_ROOT/logs"
    mkdir -p "$TARGET_DIR"

    if [ ! -x "$PROJECT_ROOT/.venv/bin/python" ]; then
        echo "ERROR: $PROJECT_ROOT/.venv/bin/python not found or not executable"
        echo "       run 'python -m venv .venv && .venv/bin/pip install -r requirements.txt' first"
        exit 1
    fi

    for plist in dashboard daily-signal; do
        local src="$TEMPLATE_DIR/com.nasdaq-millionaire.$plist.plist"
        local dst="$TARGET_DIR/com.nasdaq-millionaire.$plist.plist"

        if [ ! -f "$src" ]; then
            echo "ERROR: template $src missing"
            exit 1
        fi

        # Substitute project root
        sed "s|__PROJECT_ROOT__|$PROJECT_ROOT|g" "$src" > "$dst"

        # Idempotent reload
        launchctl unload "$dst" 2>/dev/null || true
        launchctl load "$dst"
        echo "✓ Loaded $plist  → $dst"
    done

    echo ""
    # Give the dashboard a moment to bind the port
    for i in 1 2 3 4 5; do
        if curl -s -o /dev/null -m 2 http://127.0.0.1:8060/ 2>/dev/null; then
            break
        fi
        sleep 1
    done
    status
}

case "$COMMAND" in
    install)
        install_agents
        ;;
    status)
        status
        ;;
    *)
        echo "usage: $0 {install|status}"
        exit 2
        ;;
esac
