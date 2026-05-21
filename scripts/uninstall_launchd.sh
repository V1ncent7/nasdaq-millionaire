#!/bin/bash
# Uninstall macOS LaunchAgents for the operator framework.
# Idempotent — safe to run even if nothing was installed.

set -euo pipefail

TARGET_DIR="$HOME/Library/LaunchAgents"

for plist in dashboard daily-signal; do
    dst="$TARGET_DIR/com.nasdaq-millionaire.$plist.plist"
    if [ -f "$dst" ]; then
        launchctl unload "$dst" 2>/dev/null || true
        rm "$dst"
        echo "✓ Removed $plist"
    else
        echo "- $plist not installed, skipping"
    fi
done

echo ""
remaining="$(launchctl list | grep nasdaq-millionaire || true)"
if [ -z "$remaining" ]; then
    echo "✓ No nasdaq-millionaire agents remain in launchctl list"
else
    echo "⚠  Still loaded:"
    echo "$remaining"
fi
