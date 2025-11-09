#!/bin/bash

echo "Setting up Prompt Optimization Framework..."
echo "=============================================="

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate

echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "Setup complete!"
echo ""
echo "To run the application:"
echo "  1. Activate virtual environment: source venv/bin/activate"
echo "  2. Run Flask app: python app.py"
echo "  3. Open browser: http://localhost:5000"
echo ""
echo "To test the framework:"
echo "  python test_example.py"
echo ""
