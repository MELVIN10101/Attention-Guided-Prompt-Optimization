# Debug Guide

## Current Status

The app is working but takes time to process. Here's what's happening:

### Fast Mode (Recommended)
- **Time**: ~34 seconds for 1 model
- **What it does**: Skips target word extraction, uses simple prompt optimization
- **Use this for**: Quick testing and faster results

### Full Mode
- **Time**: ~97 seconds for 1 model  
- **What it does**: Full target word extraction and optimization
- **Use this for**: More accurate results

## How to Run

### Option 1: Use the startup script
```bash
./start.sh
```

### Option 2: Manual start
```bash
source venv/bin/activate
python app.py
```

Then open: http://localhost:5001

## Testing

### Quick Test (Fast Mode)
```bash
source venv/bin/activate
python test_simple.py
```

### Test via API
```bash
curl -X POST http://localhost:5001/api/compare-models \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is AI?", "max_models": 1, "fast_mode": true}' \
  --max-time 60
```

## Expected Wait Times

- **Fast mode**: 30-45 seconds per model
- **Full mode**: 60-90 seconds per model

## If It's Still Loading

1. **Check if app is running:**
   ```bash
   ps aux | grep "python.*app.py"
   ```

2. **Check logs:**
   ```bash
   tail -f app.log
   ```

3. **Check Ollama:**
   ```bash
   python check_ollama.py
   ```

4. **Restart the app:**
   ```bash
   pkill -f "python.*app.py"
   ./start.sh
   ```

## Troubleshooting

### "Connection refused"
- App is not running
- Start it: `./start.sh`

### "Model not found"
- Pull the model: `ollama pull llama3.2:1b`

### "Timeout"
- Models are slow (normal)
- Use fast_mode: true
- Use max_models: 1
- Wait 30-60 seconds

### "No response"
- Check app.log for errors
- Make sure Ollama is running: `ollama serve`
- Try fast_mode: true

