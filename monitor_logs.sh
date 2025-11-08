#!/bin/bash
# Monitor conversion logs in real-time
# Usage: ./monitor_logs.sh <output_directory>

if [ $# -eq 0 ]; then
    echo "Usage: $0 <output_directory>"
    echo "Example: $0 ~/Desktop/elkon_takes"
    exit 1
fi

OUTPUT_DIR="$1"
LOGS_DIR="${OUTPUT_DIR}/.conversion_logs"

if [ ! -d "$LOGS_DIR" ]; then
    echo "Error: Logs directory not found: $LOGS_DIR"
    echo "Make sure parallel conversion is running with --parallel 2"
    exit 1
fi

echo "Monitoring logs in: $LOGS_DIR"
echo "Press Ctrl+C to exit"
echo ""

# Find all log files and tail them with filenames
tail -f "$LOGS_DIR"/*.log
