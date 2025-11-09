from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from src.core.prompt_optimizer import PromptOptimizer
from src.core.multi_model_comparator import MultiModelComparator
import os

app = Flask(__name__)
CORS(app)

ollama_url = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
default_model = os.environ.get('OLLAMA_MODEL', 'llama3.2:1b')

default_models = ['llama3.2:1b', 'deepseek-r1:1.5b']
custom_model = os.environ.get('CUSTOM_MODEL', None)
if custom_model and custom_model not in default_models:
    default_models.append(custom_model)

optimizer = None
comparator = None

def get_optimizer():
    global optimizer
    
    if optimizer is None:
        try:
            optimizer = PromptOptimizer(
                model_name=default_model, 
                ollama_url=ollama_url
            )
        except Exception as e:
            app.logger.error(f"Error initializing Ollama optimizer: {e}")
            raise
    return optimizer

def get_comparator():
    global comparator
    
    if comparator is None:
        try:
            models = default_models.copy()
            comparator = MultiModelComparator(models=models, ollama_url=ollama_url)
        except Exception as e:
            app.logger.error(f"Error initializing model comparator: {e}")
            raise
    return comparator

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    try:
        import requests
        response = requests.get(f"{ollama_url}/api/tags", timeout=5)
        ollama_status = "running" if response.status_code == 200 else "not responding"
    except:
        ollama_status = "not accessible"
    
    return jsonify({
        'status': 'ok',
        'ollama': ollama_status,
        'models': default_models
    })


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/optimize', methods=['POST'])
def optimize():
    try:
        data = request.json
        prompt = data.get('prompt', '')
        num_candidates = data.get('num_candidates', 5)
        
        if not prompt:
            return jsonify({'error': 'Prompt is required'}), 400
        
        try:
            opt = get_optimizer()
        except Exception as e:
            return jsonify({'error': f'Failed to initialize Ollama: {str(e)}. Make sure Ollama is running at {ollama_url}'}), 500
        
        result = opt.optimize_prompt(prompt, num_candidates=num_candidates)
        
        return jsonify({
            'success': True,
            'result': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/compare', methods=['POST'])
def compare():
    try:
        data = request.json
        prompt1 = data.get('prompt1', '')
        prompt2 = data.get('prompt2', '')
        
        if not prompt1 or not prompt2:
            return jsonify({'error': 'Both prompts are required'}), 400
        
        try:
            opt = get_optimizer()
        except Exception as e:
            return jsonify({'error': f'Failed to initialize Ollama: {str(e)}. Make sure Ollama is running at {ollama_url}'}), 500
        
        result = opt.compare_prompts(prompt1, prompt2)
        
        return jsonify({
            'success': True,
            'result': result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/compare-models', methods=['POST'])
def compare_models():
    try:
        data = request.json
        prompt = data.get('prompt', '')
        models = data.get('models', default_models)
        
        if not prompt:
            return jsonify({'error': 'Prompt is required'}), 400
        
        try:
            comp = get_comparator()
        except Exception as e:
            return jsonify({'error': f'Failed to initialize model comparator: {str(e)}. Make sure Ollama is running at {ollama_url}'}), 500
        
        try:
            max_models = data.get('max_models', 1)
            fast_mode = data.get('fast_mode', False)
            
            app.logger.info(f"Starting model comparison for prompt: {prompt[:50]}...")
            app.logger.info(f"Max models: {max_models}, Fast mode: {fast_mode}")
            
            import time
            start_time = time.time()
            
            result = comp.compare_models(prompt, max_models=max_models, fast_mode=fast_mode)
            
            elapsed = time.time() - start_time
            app.logger.info(f"Model comparison completed in {elapsed:.1f} seconds")
            app.logger.info(f"Results: {len(result.get('results', {}))} models compared")
            
        except Exception as e:
            elapsed = time.time() - start_time if 'start_time' in locals() else 0
            app.logger.error(f"Error comparing models after {elapsed:.1f}s: {e}")
            import traceback
            error_trace = traceback.format_exc()
            app.logger.error(error_trace)
            return jsonify({'error': f'Error comparing models: {str(e)}. Check server logs for details.'}), 500
        
        return jsonify({
            'success': True,
            'result': result
        })
    
    except Exception as e:
        app.logger.error(f"Error in compare-models endpoint: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5005))
    print(f"Starting server on port {port}...")
    print(f"Open http://localhost:{port} in your browser")
    app.run(debug=True, host='0.0.0.0', port=port)
