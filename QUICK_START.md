# Quick Start Guide

## Current Status

The app is working but models take 30-60 seconds per prompt. This is normal for LLM inference.

## To Run the App

1. **Activate virtual environment:**
   ```bash
   source venv/bin/activate
   ```

2. **Start the Flask app:**
   ```bash
   python app.py
   ```

3. **Open in browser:**
   ```
   http://localhost:5001
   ```

## Expected Wait Times

- **Single model comparison**: 60-90 seconds
- **Multiple models**: 60-90 seconds per model

## Troubleshooting

### If it's stuck loading:

1. **Check if Ollama is running:**
   ```bash
   ollama list
   ```

2. **Check Flask logs:**
   ```bash
   tail -f app.log
   ```

3. **Test with a simple prompt:**
   - Use short prompts (1-2 sentences)
   - Start with 1 model (max_models: 1)

### If models are slow:

This is normal! LLM inference takes time:
- Each prompt takes 30-60 seconds to process
- The system needs to:
  1. Extract target words (~30s)
  2. Generate optimized prompt (~30s)
  3. Evaluate both prompts (~60s total)

### To speed up:

1. Use shorter prompts
2. Compare only 1 model at a time
3. Use faster models (smaller models)

## Testing

Run the simple test:
```bash
source venv/bin/activate
python test_simple.py
```

This will test with 1 model and show progress.

