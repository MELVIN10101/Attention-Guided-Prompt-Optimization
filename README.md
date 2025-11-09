# Attention-Guided Prompt Optimization with Ollama

An automated prompt optimization framework that uses Ollama to generate improved prompts and compare them with the original. The framework identifies key tokens, generates optimized prompt candidates, and provides visualizations for analysis.

## Features

- **Text-Only Optimization**: Works exclusively with text prompts (no image input required)
- **Ollama Integration**: Uses Ollama API for prompt generation and optimization
- **Automatic Target Extraction**: Identifies semantically influential tokens from prompts
- **Prompt Optimization**: Generates improved prompt candidates based on key concepts
- **Alignment Scoring**: Quantifies prompt quality using attention-based metrics
- **Visualization**: Interactive heatmaps and token-level focus visualizations
- **Prompt Comparison**: Compare original and optimized prompts side-by-side

## Prerequisites

1. **Install Ollama**: Download and install from [https://ollama.com](https://ollama.com)

2. **Pull a model**: 
   ```bash
   ollama pull llama3.2
   ```
   Or use any other model you prefer (llama3.1, mistral, etc.)

3. **Start Ollama**: Make sure Ollama is running
   ```bash
   ollama serve
   ```

## Installation

1. Navigate to the project directory:
```bash
cd /home/redwing/SSD/Projects/prompt-comparison
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Web Application

Start the Flask server:
```bash
python app.py
```

Then open your browser and navigate to `http://localhost:5000`

### Using the Python API

```python
from src.core.prompt_optimizer import PromptOptimizer

optimizer = PromptOptimizer(model_name="llama3.2", ollama_url="http://localhost:11434")
result = optimizer.optimize_prompt("Explain quantum computing", num_candidates=5)

print(f"Original alignment score: {result['original_alignment_score']}")
print("Top candidates:")
for candidate in result['candidates']:
    print(f"  - {candidate['prompt']} (score: {candidate['alignment_score']})")
```

### Environment Variables

You can configure Ollama connection via environment variables:

```bash
export OLLAMA_URL=http://localhost:11434
export OLLAMA_MODEL=llama3.2
python app.py
```

## Project Structure

```
prompt-comparison/
├── src/
│   ├── models/
│   │   ├── ollama_extractor.py        # Ollama API integration
│   │   └── target_extractor.py       # Identifies key tokens
│   ├── optimization/
│   │   ├── prompt_repair.py          # Generates prompt candidates
│   │   └── alignment_scorer.py       # Computes alignment scores
│   ├── visualization/
│   │   └── attention_visualizer.py   # Creates visualizations
│   └── core/
│       └── prompt_optimizer.py       # Main optimization framework
├── templates/
│   └── index.html                    # Web interface
├── app.py                            # Flask application
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## How It Works

1. **Input**: User provides a text prompt
2. **Analysis**: The framework sends the prompt to Ollama and analyzes the response
3. **Target Extraction**: Identifies key tokens and concepts from the prompt
4. **Optimization**: Generates multiple improved prompt candidates
5. **Scoring**: Ranks candidates by alignment score
6. **Comparison**: Shows original vs optimized prompts with visualizations

## Alignment Score

The alignment score is computed as:

```
alignment_score = attention_mass / (1 + attention_entropy)
```

Where:
- `attention_mass`: Measures focus on target concepts
- `attention_entropy`: Reflects attention dispersion

## Troubleshooting

### Ollama Connection Error

If you see "Failed to initialize Ollama", make sure:
1. Ollama is installed and running: `ollama serve`
2. The model is pulled: `ollama pull llama3.2`
3. The URL is correct (default: `http://localhost:11434`)

### Model Not Found

If you get a model error, make sure the model is available:
```bash
ollama list
```

If not, pull it:
```bash
ollama pull llama3.2
```

## Requirements

- Python 3.8+
- Ollama installed and running
- Flask 2.3+
- NumPy, Matplotlib, Seaborn
- Requests for Ollama API

## License

This project implements the methodology described in the research paper "Attention-Guided Explainability Framework with Human-in-the-Loop for Automated Prompt Optimization in Text and Multimodal LLMs", adapted for text-only optimization using Ollama.