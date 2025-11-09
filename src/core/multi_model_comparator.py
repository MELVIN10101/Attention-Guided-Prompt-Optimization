from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from ..models.ollama_extractor import OllamaExtractor
from ..models.custom_model import CustomModelExtractor
from ..models.target_extractor import TargetExtractor
from ..optimization.prompt_repair import PromptRepair
from ..optimization.alignment_scorer import AlignmentScorer
from ..visualization.attention_visualizer import AttentionVisualizer
import time


def _convert_numpy_to_list(obj: Any) -> Any:
    """Recursively convert numpy arrays to lists for JSON serialization"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {key: _convert_numpy_to_list(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_numpy_to_list(item) for item in obj]
    return obj


class MultiModelComparator:
    def __init__(self, models: List[str], ollama_url: str = "http://localhost:11434"):
        self.models = models
        self.ollama_url = ollama_url
        self.extractors = {}
        self.target_extractor = TargetExtractor()
        self.prompt_repair = PromptRepair()
        self.alignment_scorer = AlignmentScorer()
        self.visualizer = AttentionVisualizer()
        self._initialized = False
    
    def _initialize_models(self):
        """Lazy initialization of models - only when needed"""
        if self._initialized:
            return
        
        print(f"Initializing {len(self.models)} models...", flush=True)
        for model in self.models:
            try:
                print(f"  Initializing {model}...", flush=True)
                if model == "prompt-optimizer-custom" or model.endswith("-custom"):
                    self.extractors[model] = CustomModelExtractor(base_model="llama3:latest", base_url=self.ollama_url)
                else:
                    self.extractors[model] = OllamaExtractor(model_name=model, base_url=self.ollama_url)
                print(f"  ✓ {model} initialized", flush=True)
            except Exception as e:
                print(f"  ✗ Could not initialize model {model}: {e}", flush=True)
        
        if not self.extractors:
            raise RuntimeError("No models could be initialized. Check Ollama connection and model availability.")
        
        self._initialized = True
        print(f"✓ Initialized {len(self.extractors)} models", flush=True)
    
    def extract_target_words(self, prompt: str, model_name: str = None) -> List[Tuple[str, float]]:
        self._initialize_models()
        
        if model_name and model_name in self.extractors:
            extractor = self.extractors[model_name]
        elif self.extractors:
            extractor = list(self.extractors.values())[0]
        else:
            raise RuntimeError("No models available")
        
        result = extractor.extract_attention(prompt)
        tokens = result['tokens']
        attention = result['attention_matrices']
        
        target_tokens = self.target_extractor.extract_targets(tokens, attention)
        return target_tokens
    
    def generate_optimized_prompt(self, original_prompt: str, target_tokens: List[Tuple[str, float]]) -> str:
        candidate_prompts = self.prompt_repair.generate_candidates(original_prompt, target_tokens, num_candidates=3)
        
        if candidate_prompts:
            return candidate_prompts[0]
        return original_prompt
    
    def evaluate_prompt(self, prompt: str, model_name: str) -> Dict:
        self._initialize_models()
        
        if model_name not in self.extractors:
            raise ValueError(f"Model {model_name} not available")
        
        extractor = self.extractors[model_name]
        
        print(f"      Calling Ollama API for {model_name}...", flush=True)
        start_time = time.time()
        try:
            result = extractor.extract_attention(prompt)
            response_time = time.time() - start_time
            print(f"      ✓ API call completed in {response_time:.1f}s", flush=True)
        except Exception as e:
            response_time = time.time() - start_time
            print(f"      ✗ API call failed after {response_time:.1f}s: {e}", flush=True)
            raise
        
        output = result.get('output', '')
        tokens = result['tokens']
        attention = result['attention_matrices']
        
        target_tokens = self.target_extractor.extract_targets(tokens, attention)
        alignment_score = self.alignment_scorer.compute_alignment_score(attention, target_tokens, tokens)
        
        metrics = {
            'response_time': response_time,
            'output_length': len(output),
            'word_count': len(output.split()),
            'alignment_score': float(alignment_score) if isinstance(alignment_score, (np.floating, np.integer)) else alignment_score,
            'target_tokens_count': len(target_tokens),
            'coherence_score': self._compute_coherence(output),
            'relevance_score': self._compute_relevance(prompt, output)
        }
        
        return {
            'model': model_name,
            'prompt': prompt,
            'output': output,
            'metrics': metrics,
            'tokens': tokens,
            'attention': attention,
            'target_tokens': target_tokens
        }
    
    def _compute_coherence(self, text: str) -> float:
        sentences = text.split('.')
        if len(sentences) < 2:
            return 0.5
        
        words = text.lower().split()
        unique_words = set(words)
        if len(words) == 0:
            return 0.0
        
        diversity = len(unique_words) / len(words)
        return float(diversity)
    
    def _compute_relevance(self, prompt: str, output: str) -> float:
        prompt_words = set(prompt.lower().split())
        output_words = set(output.lower().split())
        
        if len(prompt_words) == 0 or len(output_words) == 0:
            return 0.0
        
        common_words = prompt_words.intersection(output_words)
        relevance = len(common_words) / len(prompt_words) if len(prompt_words) > 0 else 0.0
        
        return float(relevance)
    
    def compare_models(self, original_prompt: str, optimized_prompt: str = None, max_models: int = 1, fast_mode: bool = False) -> Dict:
        import sys
        sys.stdout.flush()
        
        print(f"\n=== Starting Model Comparison ===", flush=True)
        print(f"Prompt: {original_prompt[:100]}...", flush=True)
        print(f"Fast mode: {fast_mode}", flush=True)
        
        try:
            self._initialize_models()
        except Exception as e:
            print(f"✗ Failed to initialize models: {e}", flush=True)
            raise
        
        target_tokens = []
        if optimized_prompt is None:
            if not fast_mode:
                print("\n[Step 1/4] Extracting target words...", flush=True)
                try:
                    target_tokens = self.extract_target_words(original_prompt)
                    print(f"✓ Found {len(target_tokens)} target words", flush=True)
                except Exception as e:
                    print(f"✗ Error extracting target words: {e}, using simple optimization", flush=True)
                    target_tokens = []
            else:
                print("\n[Step 1/4] Fast mode - skipping target word extraction", flush=True)
        
        print("\n[Step 2/4] Generating optimized prompt...", flush=True)
        if optimized_prompt is None:
            if target_tokens:
                try:
                    optimized_prompt = self.generate_optimized_prompt(original_prompt, target_tokens)
                    print(f"✓ Optimized prompt: {optimized_prompt[:100]}...", flush=True)
                except Exception as e:
                    print(f"✗ Error generating optimized prompt: {e}, using simple optimization", flush=True)
                    optimized_prompt = f"Task: {original_prompt}. Please provide a detailed and comprehensive response."
            else:
                optimized_prompt = f"Task: {original_prompt}. Please provide a detailed and comprehensive response."
                print(f"✓ Using simple optimized prompt", flush=True)
        
        results = {}
        
        models_to_compare = self.models[:max_models] if max_models else self.models
        print(f"\n[Step 3/4] Comparing {len(models_to_compare)} models: {models_to_compare}", flush=True)
        
        for idx, model_name in enumerate(models_to_compare, 1):
            if model_name not in self.extractors:
                print(f"  ✗ Skipping {model_name} - not initialized", flush=True)
                continue
            
            try:
                print(f"\n  [{idx}/{len(models_to_compare)}] Processing {model_name}...", flush=True)
                print(f"    - Evaluating original prompt...", flush=True)
                original_result = self.evaluate_prompt(original_prompt, model_name)
                print(f"    ✓ Original evaluation complete ({original_result['metrics']['response_time']:.1f}s)", flush=True)
                
                print(f"    - Evaluating optimized prompt...", flush=True)
                optimized_result = self.evaluate_prompt(optimized_prompt, model_name)
                print(f"    ✓ Optimized evaluation complete ({optimized_result['metrics']['response_time']:.1f}s)", flush=True)
                
                results[model_name] = {
                    'original': original_result,
                    'optimized': optimized_result,
                    'improvement': {
                        'alignment_improvement': optimized_result['metrics']['alignment_score'] - original_result['metrics']['alignment_score'],
                        'relevance_improvement': optimized_result['metrics']['relevance_score'] - original_result['metrics']['relevance_score'],
                        'coherence_improvement': optimized_result['metrics']['coherence_score'] - original_result['metrics']['coherence_score'],
                        'response_time_change': optimized_result['metrics']['response_time'] - original_result['metrics']['response_time']
                    }
                }
                print(f"    ✓ {model_name} comparison complete", flush=True)
            except Exception as e:
                print(f"    ✗ Error evaluating model {model_name}: {e}", flush=True)
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\n[Step 4/4] Generating comparison graphs...", flush=True)
        
        try:
            comparison_graphs = self._generate_comparison_graphs(results)
            print(f"✓ Graphs generated", flush=True)
        except Exception as e:
            print(f"✗ Error generating graphs: {e}", flush=True)
            comparison_graphs = {}
        
        try:
            summary = self._compute_summary(results)
            print(f"✓ Summary computed", flush=True)
        except Exception as e:
            print(f"✗ Error computing summary: {e}", flush=True)
            summary = {}
        
        score_calculations = {
            'alignment_score': {
                'formula': 'Alignment Score = Attention Mass / (1 + Attention Entropy)',
                'description': 'Measures how well the model focuses on important tokens',
                'components': {
                    'attention_mass': 'Average attention weight on target tokens (higher = better focus)',
                    'attention_entropy': 'Entropy of attention distribution (lower = more focused)',
                    'interpretation': 'Higher score = better alignment between attention and important tokens'
                }
            },
            'relevance_score': {
                'formula': 'Relevance Score = Common Words / Prompt Words',
                'description': 'Measures how relevant the output is to the input prompt',
                'components': {
                    'common_words': 'Number of words that appear in both prompt and output',
                    'prompt_words': 'Total number of unique words in the prompt',
                    'interpretation': 'Higher score = output is more relevant to the prompt (0.0 to 1.0)'
                }
            },
            'coherence_score': {
                'formula': 'Coherence Score = Unique Words / Total Words',
                'description': 'Measures vocabulary diversity in the output',
                'components': {
                    'unique_words': 'Number of unique words in the output',
                    'total_words': 'Total number of words in the output',
                    'interpretation': 'Higher score = more diverse vocabulary (0.0 to 1.0)'
                }
            },
            'response_time': {
                'formula': 'Response Time = Time to generate output',
                'description': 'Time taken by the model to generate a response',
                'components': {
                    'measurement': 'Time in seconds from API call start to response received',
                    'interpretation': 'Lower time = faster response'
                }
            }
        }
        
        result = {
            'original_prompt': original_prompt,
            'optimized_prompt': optimized_prompt,
            'target_tokens': [(token, float(score) if isinstance(score, (np.floating, np.integer)) else score) 
                             for token, score in target_tokens] if 'target_tokens' in locals() else [],
            'results': results,
            'comparison_graphs': comparison_graphs,
            'summary': summary,
            'score_calculations': score_calculations
        }
        
        print(f"\n=== Comparison Complete ===", flush=True)
        print(f"Compared {len(results)} models successfully", flush=True)
        
        return _convert_numpy_to_list(result)
    
    def _compute_summary(self, results: Dict) -> Dict:
        if not results:
            return {}
        
        summary = {
            'total_models': len(results),
            'best_alignment': None,
            'best_relevance': None,
            'fastest': None,
            'most_improved': None
        }
        
        best_alignment_score = -1
        best_relevance_score = -1
        fastest_time = float('inf')
        most_improvement = -float('inf')
        
        for model_name, result in results.items():
            opt_metrics = result['optimized']['metrics']
            improvement = result['improvement']
            
            if opt_metrics['alignment_score'] > best_alignment_score:
                best_alignment_score = opt_metrics['alignment_score']
                summary['best_alignment'] = model_name
            
            if opt_metrics['relevance_score'] > best_relevance_score:
                best_relevance_score = opt_metrics['relevance_score']
                summary['best_relevance'] = model_name
            
            if opt_metrics['response_time'] < fastest_time:
                fastest_time = opt_metrics['response_time']
                summary['fastest'] = model_name
            
            total_improvement = improvement['alignment_improvement'] + improvement['relevance_improvement']
            if total_improvement > most_improvement:
                most_improvement = total_improvement
                summary['most_improved'] = model_name
        
        return summary
    
    def _generate_comparison_graphs(self, results: Dict) -> Dict:
        graphs = {}
        
        if not results:
            return graphs
        
        model_names = list(results.keys())
        
        alignment_scores_orig = [results[m]['original']['metrics']['alignment_score'] for m in model_names]
        alignment_scores_opt = [results[m]['optimized']['metrics']['alignment_score'] for m in model_names]
        
        relevance_scores_orig = [results[m]['original']['metrics']['relevance_score'] for m in model_names]
        relevance_scores_opt = [results[m]['optimized']['metrics']['relevance_score'] for m in model_names]
        
        response_times_orig = [results[m]['original']['metrics']['response_time'] for m in model_names]
        response_times_opt = [results[m]['optimized']['metrics']['response_time'] for m in model_names]
        
        improvements = [results[m]['improvement']['alignment_improvement'] + results[m]['improvement']['relevance_improvement'] 
                       for m in model_names]
        
        try:
            graphs['alignment_comparison'] = self.visualizer.create_model_comparison_plot(
                model_names, alignment_scores_orig, alignment_scores_opt, 
                "Alignment Score Comparison", "Original", "Optimized"
            )
        except:
            graphs['alignment_comparison'] = ""
        
        try:
            graphs['relevance_comparison'] = self.visualizer.create_model_comparison_plot(
                model_names, relevance_scores_orig, relevance_scores_opt,
                "Relevance Score Comparison", "Original", "Optimized"
            )
        except:
            graphs['relevance_comparison'] = ""
        
        try:
            graphs['response_time_comparison'] = self.visualizer.create_model_comparison_plot(
                model_names, response_times_orig, response_times_opt,
                "Response Time Comparison (seconds)", "Original", "Optimized"
            )
        except:
            graphs['response_time_comparison'] = ""
        
        try:
            graphs['improvement_chart'] = self.visualizer.create_improvement_chart(
                model_names, improvements, "Total Improvement Score"
            )
        except:
            graphs['improvement_chart'] = ""
        
        return graphs
