#!/usr/bin/env python3
"""
Quick script to check if Ollama is running and which models are available
"""

import requests
import sys
import os

def check_ollama(base_url="http://localhost:11434"):
    print("Checking Ollama connection...")
    print(f"URL: {base_url}")
    print("-" * 60)
    
    try:
        tags_url = f"{base_url}/api/tags"
        response = requests.get(tags_url, timeout=5)
        response.raise_for_status()
        
        models = response.json().get('models', [])
        
        if models:
            print(f"✓ Ollama is running!")
            print(f"\nAvailable models ({len(models)}):")
            for model in models:
                name = model.get('name', 'unknown')
                size = model.get('size', 0)
                size_gb = size / (1024**3) if size > 0 else 0
                print(f"  - {name} ({size_gb:.2f} GB)")
        else:
            print("✓ Ollama is running, but no models found.")
            print("\nTo pull a model, run:")
            print("  ollama pull llama3.2")
        
        return True
        
    except requests.exceptions.ConnectionError:
        print("✗ Cannot connect to Ollama")
        print("\nMake sure Ollama is running:")
        print("  ollama serve")
        return False
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

if __name__ == "__main__":
    url = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
    success = check_ollama(url)
    sys.exit(0 if success else 1)
