#!/usr/bin/env python3
"""
Simple test script to verify the system works
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.core.multi_model_comparator import MultiModelComparator
import time

def main():
    print("=" * 60)
    print("Simple Model Comparison Test")
    print("=" * 60)
    
    test_prompt = "What is AI?"
    print(f"\nTest prompt: {test_prompt}")
    print("This will test with just one model to keep it fast...")
    
    try:
        comp = MultiModelComparator(['llama3.2:1b'], ollama_url='http://localhost:11434')
        print("\n✓ Comparator initialized")
        
        print("\nStarting comparison (this may take 60-90 seconds)...")
        start = time.time()
        
        result = comp.compare_models(test_prompt, max_models=1)
        
        elapsed = time.time() - start
        print(f"\n✓ Comparison completed in {elapsed:.2f} seconds")
        
        print(f"\nResults:")
        print(f"  Original prompt: {result['original_prompt']}")
        print(f"  Optimized prompt: {result['optimized_prompt']}")
        print(f"  Models compared: {len(result.get('results', {}))}")
        
        if result.get('results'):
            for model_name, model_result in result['results'].items():
                print(f"\n  {model_name}:")
                print(f"    Original alignment: {model_result['original']['metrics']['alignment_score']:.4f}")
                print(f"    Optimized alignment: {model_result['optimized']['metrics']['alignment_score']:.4f}")
                print(f"    Improvement: {model_result['improvement']['alignment_improvement']:.4f}")
        
        print("\n" + "=" * 60)
        print("Test completed successfully!")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

