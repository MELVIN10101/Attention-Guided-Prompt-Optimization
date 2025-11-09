#!/usr/bin/env python3
"""
Simple test script to verify the prompt optimization framework works with Ollama
"""

from src.core.prompt_optimizer import PromptOptimizer
import os

def test_ollama_optimization():
    print("Testing Ollama prompt optimization...")
    
    ollama_url = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
    model_name = os.environ.get('OLLAMA_MODEL', 'llama3:latest')
    
    print(f"Ollama URL: {ollama_url}")
    print(f"Model: {model_name}")
    
    try:
        optimizer = PromptOptimizer(model_name=model_name, ollama_url=ollama_url)
    except Exception as e:
        print(f"\n✗ Error initializing Ollama: {e}")
        print("\nMake sure:")
        print("  1. Ollama is installed and running: ollama serve")
        print(f"  2. Model is pulled: ollama pull {model_name}")
        return False
    
    test_prompt = "Explain quantum computing in simple terms"
    print(f"\nOriginal prompt: {test_prompt}")
    
    try:
        result = optimizer.optimize_prompt(test_prompt, num_candidates=3)
        
        print(f"\nOriginal alignment score: {result['original_alignment_score']:.4f}")
        if result.get('original_output'):
            print(f"\nOriginal output: {result['original_output'][:200]}...")
        
        if result.get('target_tokens'):
            print(f"\nTarget tokens identified: {len(result['target_tokens'])}")
            for token, score in result['target_tokens'][:5]:
                print(f"  - {token}: {score:.4f}")
        
        print(f"\nTop 3 optimized candidates:")
        for i, candidate in enumerate(result['candidates'][:3], 1):
            print(f"\n  Candidate {i}:")
            print(f"    Prompt: {candidate['prompt']}")
            if candidate.get('alignment_score'):
                print(f"    Alignment Score: {candidate['alignment_score']:.4f}")
            if candidate.get('output'):
                print(f"    Output: {candidate['output'][:150]}...")
        
        print("\n✓ Ollama optimization test passed!")
        return True
        
    except Exception as e:
        print(f"\n✗ Error during optimization: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Prompt Optimization Framework Test (Ollama)")
    print("=" * 60)
    
    success = test_ollama_optimization()
    
    print("\n" + "=" * 60)
    if success:
        print("Test completed successfully!")
    else:
        print("Test failed. Please check the error messages above.")
    print("=" * 60)
