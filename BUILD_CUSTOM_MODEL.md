# Building Custom Model for Prompt Comparison

This guide explains how to build and use a custom model for the prompt comparison system.

## Option 1: Using Ollama Modelfile (Recommended)

### Step 1: Build the Custom Model

```bash
cd /home/redwing/SSD/Projects/prompt-comparison
./models/build_custom_model.sh
```

This will create a custom Ollama model called `prompt-optimizer-custom` based on `llama3:latest` with optimized parameters.

### Step 2: Verify the Model

```bash
ollama list
```

You should see `prompt-optimizer-custom` in the list.

### Step 3: Test the Model

```bash
ollama run prompt-optimizer-custom "Explain quantum computing"
```

## Option 2: Using Custom Model Class (Already Implemented)

The system already includes a `CustomModelExtractor` class that:
- Wraps an existing Ollama model (default: llama3:latest)
- Applies prompt optimization techniques
- Uses enhanced attention computation
- Includes custom system prompts for better responses

This model is automatically included in the comparison as `prompt-optimizer-custom`.

## How It Works

The custom model:
1. **Optimizes prompts** before sending to the base model
2. **Uses custom system prompts** for better response quality
3. **Applies enhanced attention computation** for better metrics
4. **Focuses on key concepts** from the input prompt

## Customization

### Modify the Modelfile

Edit `models/Modelfile.custom` to customize:
- System prompt
- Temperature, top_p, top_k parameters
- Response length (num_predict)

### Modify the Custom Model Class

Edit `src/models/custom_model.py` to:
- Change optimization strategies
- Adjust attention computation
- Modify response processing

## Usage

The custom model is automatically included when you click "Compare Models" in the web interface. It will be compared alongside:
- llama3.2:1b
- deepseek-r1:1.5b
- prompt-optimizer-custom (your custom model)

## Troubleshooting

If the custom model doesn't work:

1. **Make sure Ollama is running:**
   ```bash
   ollama serve
   ```

2. **Make sure base model exists:**
   ```bash
   ollama pull llama3:latest
   ```

3. **Rebuild the custom model:**
   ```bash
   ollama rm prompt-optimizer-custom
   ./models/build_custom_model.sh
   ```

4. **Check if model exists:**
   ```bash
   ollama list | grep prompt-optimizer-custom
   ```

## Advanced: Creating a Fine-tuned Model

For a truly custom model, you can:

1. **Fine-tune a base model** with your own data
2. **Create a Modelfile** with custom parameters
3. **Use the CustomModelExtractor** class to wrap it

The system will automatically detect and use any model named `prompt-optimizer-custom` or ending with `-custom`.

