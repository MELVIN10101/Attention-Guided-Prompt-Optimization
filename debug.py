#!/usr/bin/env python3
"""
Debug script to check dependencies and test the framework
"""

import sys
import os

def check_dependencies():
    """Check if all required dependencies are installed"""
    required = {
        'torch': 'torch',
        'transformers': 'transformers',
        'numpy': 'numpy',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'flask': 'flask',
        'flask_cors': 'flask-cors',
        'PIL': 'pillow',
        'scipy': 'scipy',
        'sklearn': 'scikit-learn'
    }
    
    missing = []
    installed = []
    
    for module, package in required.items():
        try:
            __import__(module)
            installed.append(package)
        except ImportError:
            missing.append(package)
    
    print("=" * 60)
    print("Dependency Check")
    print("=" * 60)
    
    if installed:
        print(f"\n✓ Installed ({len(installed)}):")
        for pkg in installed:
            print(f"  - {pkg}")
    
    if missing:
        print(f"\n✗ Missing ({len(missing)}):")
        for pkg in missing:
            print(f"  - {pkg}")
        print(f"\nTo install missing packages, run:")
        print(f"  pip install {' '.join(missing)}")
        return False
    
    print("\n✓ All dependencies are installed!")
    return True

def check_cache_directory():
    """Check cache directory permissions"""
    cache_dir = os.path.join(os.path.dirname(__file__), '.cache')
    print("\n" + "=" * 60)
    print("Cache Directory Check")
    print("=" * 60)
    
    try:
        os.makedirs(cache_dir, mode=0o755, exist_ok=True)
        print(f"✓ Cache directory: {cache_dir}")
        print(f"✓ Permissions: OK")
        return True
    except Exception as e:
        print(f"✗ Cache directory error: {e}")
        return False

def test_imports():
    """Test importing the framework modules"""
    print("\n" + "=" * 60)
    print("Module Import Test")
    print("=" * 60)
    
    try:
        from src.models.attention_extractor import AttentionExtractor
        print("✓ AttentionExtractor imported")
        
        from src.models.target_extractor import TargetExtractor
        print("✓ TargetExtractor imported")
        
        from src.optimization.prompt_repair import PromptRepair
        print("✓ PromptRepair imported")
        
        from src.optimization.alignment_scorer import AlignmentScorer
        print("✓ AlignmentScorer imported")
        
        from src.visualization.attention_visualizer import AttentionVisualizer
        print("✓ AttentionVisualizer imported")
        
        from src.core.prompt_optimizer import PromptOptimizer
        print("✓ PromptOptimizer imported")
        
        print("\n✓ All modules imported successfully!")
        return True
    except Exception as e:
        print(f"\n✗ Import error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("\nPrompt Optimization Framework - Debug Script\n")
    
    deps_ok = check_dependencies()
    cache_ok = check_cache_directory()
    imports_ok = test_imports()
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    if deps_ok and cache_ok and imports_ok:
        print("\n✓ All checks passed! The framework should work correctly.")
        print("\nTo run the web application:")
        print("  python app.py")
        print("\nTo test the framework:")
        print("  python test_example.py")
    else:
        print("\n✗ Some checks failed. Please fix the issues above.")
        sys.exit(1)
