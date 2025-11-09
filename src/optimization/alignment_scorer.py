import numpy as np
from typing import List, Tuple, Dict
from scipy.stats import entropy


class AlignmentScorer:
    def __init__(self):
        pass
    
    def compute_alignment_score(self, attention_matrix: np.ndarray, target_tokens: List[Tuple[str, float]], 
                               tokens: List[str]) -> float:
        if attention_matrix.size == 0 or len(target_tokens) == 0:
            return 0.0
        
        attention_mass = self._compute_attention_mass(attention_matrix, target_tokens, tokens)
        attention_entropy = self._compute_attention_entropy(attention_matrix)
        
        alignment_score = attention_mass / (1 + attention_entropy)
        return float(alignment_score)
    
    def _compute_attention_mass(self, attention_matrix: np.ndarray, 
                               target_tokens: List[Tuple[str, float]], 
                               tokens: List[str]) -> float:
        if attention_matrix.size == 0:
            return 0.0
        
        if len(attention_matrix.shape) == 3:
            attention_matrix = attention_matrix.mean(axis=0)
        
        if len(attention_matrix.shape) == 2:
            attention_matrix = attention_matrix.mean(axis=0)
        
        if len(attention_matrix.shape) == 1:
            attention_matrix = attention_matrix.reshape(1, -1)
        
        target_indices = []
        for token, _ in target_tokens:
            if token in tokens:
                indices = [i for i, t in enumerate(tokens) if t == token]
                target_indices.extend(indices)
        
        if len(target_indices) == 0:
            return 0.0
        
        mass = 0.0
        for idx in target_indices:
            if len(attention_matrix.shape) == 2 and idx < attention_matrix.shape[0]:
                mass += float(np.sum(attention_matrix[idx]))
            elif len(attention_matrix.shape) == 1 and idx < len(attention_matrix):
                mass += float(attention_matrix[idx])
        
        return mass / len(target_indices) if len(target_indices) > 0 else 0.0
    
    def _compute_attention_entropy(self, attention_matrix: np.ndarray) -> float:
        if attention_matrix.size == 0:
            return 1.0
        
        if len(attention_matrix.shape) == 3:
            attention_matrix = attention_matrix.mean(axis=0)
        
        if len(attention_matrix.shape) == 2:
            attention_matrix = attention_matrix.mean(axis=0)
        
        flattened = attention_matrix.flatten()
        flattened = flattened[flattened > 0]
        
        if len(flattened) == 0:
            return 1.0
        
        normalized = flattened / np.sum(flattened)
        ent = entropy(normalized)
        
        return float(ent)
    
    def compare_prompts(self, prompt1_attention: np.ndarray, prompt2_attention: np.ndarray,
                       target_tokens: List[Tuple[str, float]], tokens: List[str]) -> Dict[str, float]:
        score1 = self.compute_alignment_score(prompt1_attention, target_tokens, tokens)
        score2 = self.compute_alignment_score(prompt2_attention, target_tokens, tokens)
        
        return {
            'prompt1_score': score1,
            'prompt2_score': score2,
            'improvement': score2 - score1
        }
