#!/bin/bash
# Watch two parallel conversions side-by-side
# Usage: ./watch_parallel.sh <output_directory> <log1_pattern> <log2_pattern>

if [ $# -lt 1 ]; then
    echo "Usage: $0 <output_directory> [log1_pattern] [log2_pattern]"
    echo ""
    echo "Examples:"
    echo "  # Watch the two most recent logs"
    echo "  $0 ~/Desktop/elkon_takes"
    echo ""
    echo "  # Watch specific logs"
    echo "  $0 ~/Desktop/elkon_takes '*R01*' '*R02*'"
    exit 1
fi

OUTPUT_DIR="$1"
LOGS_DIR="${OUTPUT_DIR}/.conversion_logs"

if [ ! -d "$LOGS_DIR" ]; then
    echo "Error: Logs directory not found: $LOGS_DIR"
    echo "Make sure parallel conversion is running with --parallel 2"
    exit 1
fi

# Find log files
if [ $# -ge 3 ]; then
    LOG1=$(ls -t "$LOGS_DIR"/$2.log 2>/dev/null | head -1)
    LOG2=$(ls -t "$LOGS_DIR"/$3.log 2>/dev/null | head -1)
else
    # Get two most recently modified log files
    LOGS=($(ls -t "$LOGS_DIR"/*.log 2>/dev/null | head -2))
    LOG1="${LOGS[0]}"
    LOG2="${LOGS[1]}"
fi

if [ -z "$LOG1" ] || [ -z "$LOG2" ]; then
    echo "Error: Could not find two log files in $LOGS_DIR"
    ls -lh "$LOGS_DIR"/*.log 2>/dev/null || echo "No log files found"
    exit 1
fi

echo "Watching parallel conversions:"
echo "  LEFT:  $(basename "$LOG1")"
echo "  RIGHT: $(basename "$LOG2")"
echo ""
echo "Press Ctrl+C to exit"
echo ""

# Use multitail if available, otherwise fall back to simple tail
if command -v multitail &> /dev/null; then
    multitail -s 2 "$LOG1" "$LOG2"
elif command -v tmux &> /dev/null; then
    # Use tmux to split screen
    tmux new-session \; \
        split-window -h \; \
        send-keys "tail -f '$LOG1'" C-m \; \
        select-pane -t 0 \; \
        send-keys "tail -f '$LOG2'" C-m
else
    # Fallback: tail both with filenames
    echo "TIP: Install 'multitail' or 'tmux' for split-screen view"
    echo ""
    tail -f "$LOG1" "$LOG2"
fi
