#!/bin/bash
# Bash script to run the query simulation pipeline in order
# Usage: ./run_pipeline.sh

set -e  # Exit on any error

echo "========================================"
echo "Starting Query Simulation Pipeline"
echo "========================================"
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "✗ Error: Python is not installed or not in PATH"
    exit 1
fi

# Use python3 if available, otherwise python
if command -v python3 &> /dev/null; then
    PYTHON_CMD=python3
else
    PYTHON_CMD=python
fi

PYTHON_VERSION=$($PYTHON_CMD --version 2>&1)
echo "✓ Python found: $PYTHON_VERSION"
echo ""

# Change to the script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Step 1: Run span_flow_extraction.py
echo ""
echo "Step 1/4: Running span_flow_extraction.py..."
echo "----------------------------------------"
if $PYTHON_CMD "1.span_flow_extraction.py"; then
    echo "✓ Step 1 completed successfully"
else
    echo "✗ Step 1 failed"
    exit 1
fi

# Step 2: Run top_10.py
echo ""
echo "Step 2/4: Running top_10.py..."
echo "----------------------------------------"
if $PYTHON_CMD "2.top_10.py"; then
    echo "✓ Step 2 completed successfully"
else
    echo "✗ Step 2 failed"
    exit 1
fi

# Step 3: Run generatequeries.py
echo ""
echo "Step 3/4: Running generatequeries.py..."
echo "----------------------------------------"
if $PYTHON_CMD "3.generatequeries.py"; then
    echo "✓ Step 3 completed successfully"
else
    echo "✗ Step 3 failed"
    exit 1
fi

# Step 4: Run create_csv.py
echo ""
echo "Step 4/4: Running create_csv.py..."
echo "----------------------------------------"
if $PYTHON_CMD "4.create_csv.py"; then
    echo "✓ Step 4 completed successfully"
else
    echo "✗ Step 4 failed"
    exit 1
fi

# Final summary
echo ""
echo "========================================"
echo "Pipeline completed successfully!"
echo "========================================"
echo ""
echo "Output files generated:"
echo "  - aggregated_output.json"
echo "  - top_10_sequences.json"
echo "  - generated_queries_single_domain.json"
echo "  - queries.csv"
echo ""

