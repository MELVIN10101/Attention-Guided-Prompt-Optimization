from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from ..models.ollama_extractor import OllamaExtractor
from ..models.target_extractor import TargetExtractor
from ..optimization.prompt_repair import PromptRepair
from ..optimization.alignment_scorer import AlignmentScorer
from ..visualization.attention_visualizer import AttentionVisualizer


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


class PromptOptimizer:
    def __init__(self, model_name: str = "llama3:latest", device: str = "cpu", cache_dir: Optional[str] = None, 
                 ollama_url: str = "http://localhost:11434"):
        self.attention_extractor = OllamaExtractor(model_name=model_name, base_url=ollama_url)
        self.target_extractor = TargetExtractor()
        self.prompt_repair = PromptRepair()
        self.alignment_scorer = AlignmentScorer()
        self.visualizer = AttentionVisualizer()
        self.model_name = model_name
    
    def optimize_prompt(self, prompt: str, image: Optional = None, 
                       num_candidates: int = 5) -> Dict:
        if image is not None:
            raise ValueError("This optimizer only supports text input. Please remove image parameter.")
        
        original_result = self.attention_extractor.extract_attention(prompt)
        original_tokens = original_result['tokens']
        original_attention = original_result['attention_matrices']
        original_output = original_result.get('output', '')
        
        target_tokens = self.target_extractor.extract_targets(original_tokens, original_attention)
        
        original_alignment = self.alignment_scorer.compute_alignment_score(
            original_attention, target_tokens, original_tokens
        )
        
        candidate_prompts = self.prompt_repair.generate_candidates(
            prompt, target_tokens, num_candidates
        )
        
        candidate_results = []
        for candidate in candidate_prompts:
            try:
                candidate_result = self.attention_extractor.extract_attention(candidate)
                candidate_attention = candidate_result['attention_matrices']
                candidate_alignment = self.alignment_scorer.compute_alignment_score(
                    candidate_attention, target_tokens, candidate_result['tokens']
                )
                
                candidate_results.append({
                    'prompt': candidate,
                    'alignment_score': float(candidate_alignment) if isinstance(candidate_alignment, (np.floating, np.integer)) else candidate_alignment,
                    'tokens': candidate_result['tokens'],
                    'output': candidate_result.get('output', '')
                })
            except Exception as e:
                continue
        
        if not candidate_results:
            candidate_results.append({
                'prompt': prompt,
                'alignment_score': float(original_alignment) if isinstance(original_alignment, (np.floating, np.integer)) else original_alignment,
                'tokens': original_tokens,
                'output': original_output
            })
        
        ranked_candidates = sorted(
            candidate_results, 
            key=lambda x: x['alignment_score'], 
            reverse=True
        )
        
        heatmap_base64 = self.visualizer.create_heatmap(
            original_attention, original_tokens, "Original Prompt Attention"
        )
        
        token_scores = [score for _, score in target_tokens] if target_tokens else []
        token_focus_base64 = ""
        if token_scores:
            token_focus_base64 = self.visualizer.create_token_focus_plot(
                [token for token, _ in target_tokens], token_scores
            )
        
        result = {
            'original_prompt': prompt,
            'original_output': original_output,
            'original_alignment_score': float(original_alignment) if isinstance(original_alignment, (np.floating, np.integer)) else original_alignment,
            'target_tokens': [(token, float(score) if isinstance(score, (np.floating, np.integer)) else score) for token, score in target_tokens] if target_tokens else [],
            'candidates': ranked_candidates,
            'heatmap': heatmap_base64,
            'token_focus': token_focus_base64,
            'tokens': original_tokens
        }
        
        return _convert_numpy_to_list(result)
    
    def compare_prompts(self, prompt1: str, prompt2: str, image: Optional = None) -> Dict:
        if image is not None:
            raise ValueError("This optimizer only supports text input. Please remove image parameter.")
        
        comparison_result = self.attention_extractor.compare_prompts(prompt1, prompt2)
        
        result1 = self.attention_extractor.extract_attention(prompt1)
        result2 = self.attention_extractor.extract_attention(prompt2)
        
        target_tokens = self.target_extractor.extract_targets(
            result1['tokens'], result1['attention_matrices']
        )
        
        comparison = self.alignment_scorer.compare_prompts(
            result1['attention_matrices'],
            result2['attention_matrices'],
            target_tokens,
            result1['tokens']
        )
        
        comparison['similarity'] = float(comparison_result.get('similarity', 0.0))
        comparison = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v for k, v in comparison.items()}
        
        try:
            attn1_flat = result1['attention_matrices'].flatten()[:len(result1['tokens'])]
            attn2_flat = result2['attention_matrices'].flatten()[:len(result2['tokens'])]
            comparison_plot = self.visualizer.create_comparison_plot(
                attn1_flat.tolist() if isinstance(attn1_flat, np.ndarray) else attn1_flat,
                attn2_flat.tolist() if isinstance(attn2_flat, np.ndarray) else attn2_flat,
                result1['tokens']
            )
        except:
            comparison_plot = ""
        
        result = {
            'prompt1': prompt1,
            'prompt2': prompt2,
            'response1': comparison_result.get('response1', ''),
            'response2': comparison_result.get('response2', ''),
            'comparison': comparison,
            'comparison_plot': comparison_plot
        }
        
        return _convert_numpy_to_list(result)
