import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional
import io
import base64


class AttentionVisualizer:
    def __init__(self):
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 100
    
    def create_heatmap(self, attention_matrix: np.ndarray, tokens: List[str], 
                      title: str = "Attention Heatmap") -> str:
        if attention_matrix.size == 0:
            return ""
        
        if len(attention_matrix.shape) == 3:
            attention_matrix = attention_matrix.mean(axis=0)
        
        if len(attention_matrix.shape) > 2:
            attention_matrix = attention_matrix.mean(axis=0)
        
        if len(attention_matrix.shape) == 1:
            attention_matrix = attention_matrix.reshape(1, -1)
        
        if len(attention_matrix.shape) == 2:
            min_len = min(len(tokens), attention_matrix.shape[0], attention_matrix.shape[1])
            tokens = tokens[:min_len]
            attention_matrix = attention_matrix[:min_len, :min_len]
        else:
            return ""
        
        fig, ax = plt.subplots(figsize=(max(10, len(tokens) * 0.5), max(8, len(tokens) * 0.5)))
        
        sns.heatmap(attention_matrix, 
                   xticklabels=tokens, 
                   yticklabels=tokens,
                   cmap='YlOrRd',
                   cbar_kws={'label': 'Attention Weight'},
                   ax=ax,
                   square=True)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Token Position', fontsize=12)
        ax.set_ylabel('Token Position', fontsize=12)
        
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode()
        plt.close()
        
        return img_base64
    
    def create_model_comparison_plot(self, model_names: List[str], original_scores: List[float], 
                                     optimized_scores: List[float], title: str, 
                                     original_label: str = "Original", optimized_label: str = "Optimized") -> str:
        if len(model_names) != len(original_scores) or len(model_names) != len(optimized_scores):
            min_len = min(len(model_names), len(original_scores), len(optimized_scores))
            model_names = model_names[:min_len]
            original_scores = original_scores[:min_len]
            optimized_scores = optimized_scores[:min_len]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars1 = ax.bar(x - width/2, original_scores, width, label=original_label, alpha=0.8, color='#667eea')
        bars2 = ax.bar(x + width/2, optimized_scores, width, label=optimized_label, alpha=0.8, color='#764ba2')
        
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        for i, (orig, opt) in enumerate(zip(original_scores, optimized_scores)):
            ax.text(i - width/2, orig + 0.01, f'{orig:.3f}', ha='center', va='bottom', fontsize=9)
            ax.text(i + width/2, opt + 0.01, f'{opt:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode()
        plt.close()
        
        return img_base64
    
    def create_improvement_chart(self, model_names: List[str], improvements: List[float], 
                                 title: str = "Improvement Score") -> str:
        if len(model_names) != len(improvements):
            min_len = min(len(model_names), len(improvements))
            model_names = model_names[:min_len]
            improvements = improvements[:min_len]
        
        colors = ['green' if x > 0 else 'red' for x in improvements]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars = ax.barh(model_names, improvements, color=colors, alpha=0.7)
        
        ax.set_xlabel('Improvement Score', fontsize=12)
        ax.set_ylabel('Models', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        for i, (name, imp) in enumerate(zip(model_names, improvements)):
            ax.text(imp + (0.01 if imp >= 0 else -0.01), i, f'{imp:.3f}', 
                   ha='left' if imp >= 0 else 'right', va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode()
        plt.close()
        
        return img_base64
    
    def create_token_focus_plot(self, tokens: List[str], attention_scores: List[float],
                               top_k: int = 10) -> str:
        if len(tokens) != len(attention_scores):
            min_len = min(len(tokens), len(attention_scores))
            tokens = tokens[:min_len]
            attention_scores = attention_scores[:min_len]
        
        sorted_data = sorted(zip(tokens, attention_scores), key=lambda x: x[1], reverse=True)
        top_tokens, top_scores = zip(*sorted_data[:top_k])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_tokens)))
        bars = ax.barh(range(len(top_tokens)), top_scores, color=colors)
        
        ax.set_yticks(range(len(top_tokens)))
        ax.set_yticklabels(top_tokens)
        ax.set_xlabel('Attention Score', fontsize=12)
        ax.set_title(f'Top {top_k} Tokens by Attention Score', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode()
        plt.close()
        
        return img_base64
    
    def create_model_comparison_plot(self, model_names: List[str], original_scores: List[float], 
                                     optimized_scores: List[float], title: str, 
                                     original_label: str = "Original", optimized_label: str = "Optimized") -> str:
        if len(model_names) != len(original_scores) or len(model_names) != len(optimized_scores):
            min_len = min(len(model_names), len(original_scores), len(optimized_scores))
            model_names = model_names[:min_len]
            original_scores = original_scores[:min_len]
            optimized_scores = optimized_scores[:min_len]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars1 = ax.bar(x - width/2, original_scores, width, label=original_label, alpha=0.8, color='#667eea')
        bars2 = ax.bar(x + width/2, optimized_scores, width, label=optimized_label, alpha=0.8, color='#764ba2')
        
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        for i, (orig, opt) in enumerate(zip(original_scores, optimized_scores)):
            ax.text(i - width/2, orig + 0.01, f'{orig:.3f}', ha='center', va='bottom', fontsize=9)
            ax.text(i + width/2, opt + 0.01, f'{opt:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode()
        plt.close()
        
        return img_base64
    
    def create_improvement_chart(self, model_names: List[str], improvements: List[float], 
                                 title: str = "Improvement Score") -> str:
        if len(model_names) != len(improvements):
            min_len = min(len(model_names), len(improvements))
            model_names = model_names[:min_len]
            improvements = improvements[:min_len]
        
        colors = ['green' if x > 0 else 'red' for x in improvements]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars = ax.barh(model_names, improvements, color=colors, alpha=0.7)
        
        ax.set_xlabel('Improvement Score', fontsize=12)
        ax.set_ylabel('Models', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        for i, (name, imp) in enumerate(zip(model_names, improvements)):
            ax.text(imp + (0.01 if imp >= 0 else -0.01), i, f'{imp:.3f}', 
                   ha='left' if imp >= 0 else 'right', va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode()
        plt.close()
        
        return img_base64
    
    def create_comparison_plot(self, original_scores: List[float], optimized_scores: List[float],
                              tokens: List[str]) -> str:
        if len(original_scores) != len(optimized_scores) or len(original_scores) != len(tokens):
            min_len = min(len(original_scores), len(optimized_scores), len(tokens))
            original_scores = original_scores[:min_len]
            optimized_scores = optimized_scores[:min_len]
            tokens = tokens[:min_len]
        
        x = np.arange(len(tokens))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.bar(x - width/2, original_scores, width, label='Original Prompt', alpha=0.8)
        ax.bar(x + width/2, optimized_scores, width, label='Optimized Prompt', alpha=0.8)
        
        ax.set_xlabel('Tokens', fontsize=12)
        ax.set_ylabel('Attention Score', fontsize=12)
        ax.set_title('Attention Score Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.legend()
        
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode()
        plt.close()
        
        return img_base64
    
    def create_model_comparison_plot(self, model_names: List[str], original_scores: List[float], 
                                     optimized_scores: List[float], title: str, 
                                     original_label: str = "Original", optimized_label: str = "Optimized") -> str:
        if len(model_names) != len(original_scores) or len(model_names) != len(optimized_scores):
            min_len = min(len(model_names), len(original_scores), len(optimized_scores))
            model_names = model_names[:min_len]
            original_scores = original_scores[:min_len]
            optimized_scores = optimized_scores[:min_len]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars1 = ax.bar(x - width/2, original_scores, width, label=original_label, alpha=0.8, color='#667eea')
        bars2 = ax.bar(x + width/2, optimized_scores, width, label=optimized_label, alpha=0.8, color='#764ba2')
        
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        for i, (orig, opt) in enumerate(zip(original_scores, optimized_scores)):
            ax.text(i - width/2, orig + 0.01, f'{orig:.3f}', ha='center', va='bottom', fontsize=9)
            ax.text(i + width/2, opt + 0.01, f'{opt:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode()
        plt.close()
        
        return img_base64
    
    def create_improvement_chart(self, model_names: List[str], improvements: List[float], 
                                 title: str = "Improvement Score") -> str:
        if len(model_names) != len(improvements):
            min_len = min(len(model_names), len(improvements))
            model_names = model_names[:min_len]
            improvements = improvements[:min_len]
        
        colors = ['green' if x > 0 else 'red' for x in improvements]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars = ax.barh(model_names, improvements, color=colors, alpha=0.7)
        
        ax.set_xlabel('Improvement Score', fontsize=12)
        ax.set_ylabel('Models', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        for i, (name, imp) in enumerate(zip(model_names, improvements)):
            ax.text(imp + (0.01 if imp >= 0 else -0.01), i, f'{imp:.3f}', 
                   ha='left' if imp >= 0 else 'right', va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode()
        plt.close()
        
        return img_base64
