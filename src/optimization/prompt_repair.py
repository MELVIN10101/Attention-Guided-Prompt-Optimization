import numpy as np
from typing import List, Dict, Tuple, Optional
import re


class PromptRepair:
    def __init__(self):
        self.repair_strategies = [
            self._token_emphasis,
            self._structural_rewriting,
            self._contextual_augmentation
        ]
    
    def generate_candidates(self, original_prompt: str, target_tokens: List[Tuple[str, float]], 
                           num_candidates: int = 5) -> List[str]:
        candidates = []
        
        for strategy in self.repair_strategies:
            strategy_candidates = strategy(original_prompt, target_tokens)
            candidates.extend(strategy_candidates)
        
        unique_candidates = list(dict.fromkeys(candidates))
        return unique_candidates[:num_candidates]
    
    def _token_emphasis(self, prompt: str, target_tokens: List[Tuple[str, float]]) -> List[str]:
        candidates = []
        top_tokens = [token for token, _ in target_tokens[:3]]
        
        for token in top_tokens:
            if token in prompt:
                emphasized = prompt.replace(token, f"**{token}**")
                candidates.append(emphasized)
                
                emphasized2 = prompt.replace(token, f"[{token}]")
                candidates.append(emphasized2)
        
        return candidates
    
    def _structural_rewriting(self, prompt: str, target_tokens: List[Tuple[str, float]]) -> List[str]:
        candidates = []
        
        if not prompt.strip().endswith('?'):
            candidates.append(f"{prompt} Please provide a detailed response.")
        
        candidates.append(f"Task: {prompt}")
        candidates.append(f"Instruction: {prompt}")
        
        if len(target_tokens) > 0:
            key_concepts = ", ".join([token for token, _ in target_tokens[:3]])
            candidates.append(f"Focus on: {key_concepts}. {prompt}")
        
        return candidates
    
    def _contextual_augmentation(self, prompt: str, target_tokens: List[Tuple[str, float]]) -> List[str]:
        candidates = []
        
        candidates.append(f"{prompt} Be specific and accurate.")
        candidates.append(f"{prompt} Consider all relevant aspects.")
        
        if len(target_tokens) > 0:
            context = " ".join([token for token, _ in target_tokens[:5]])
            candidates.append(f"Context: {context}. {prompt}")
        
        return candidates
    
    def rank_candidates(self, candidates: List[str], alignment_scores: List[float]) -> List[Tuple[str, float]]:
        ranked = sorted(zip(candidates, alignment_scores), key=lambda x: x[1], reverse=True)
        return ranked
