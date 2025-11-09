#!/bin/bash

cd "$(dirname "$0")"

echo "Starting Prompt Comparison App..."
echo "=================================="

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate

echo "Installing dependencies..."
pip install -q -r requirements.txt

echo ""
echo "Checking Ollama..."
python check_ollama.py

echo ""
echo "Starting Flask app on port 5001..."
echo "Open http://localhost:5001 in your browser"
echo ""
echo "Press CTRL+C to stop"
echo ""

python app.py

