#!/usr/bin/env python3
"""
Test script to verify installation and dependencies
"""

import sys
import importlib

def test_imports():
    """Test if all required packages can be imported"""
    
    required_packages = [
        'pandas',
        'numpy', 
        'sklearn',
        'tensorflow',
        'keras',
        'openpyxl',
        'matplotlib',
        'seaborn',
        'shap',
        'xgboost',
        'lightgbm'
    ]
    
    print("🔍 Testing package imports...")
    print("-" * 40)
    
    failed_imports = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✅ {package}")
        except ImportError as e:
            print(f"❌ {package}: {e}")
            failed_imports.append(package)
    
    print("-" * 40)
    
    if failed_imports:
        print(f"❌ Failed to import: {', '.join(failed_imports)}")
        print("Please install missing packages using: pip install -r requirements.txt")
        return False
    else:
        print("✅ All packages imported successfully!")
        return True

def test_custom_modules():
    """Test if custom modules can be imported"""
    
    print("\n🔍 Testing custom modules...")
    print("-" * 40)
    
    custom_modules = [
        'data_processor',
        'deep_learning_model', 
        'feature_analyzer',
        'metrics_calculator',
        'excel_generator',
        'main_analysis'
    ]
    
    failed_modules = []
    
    for module in custom_modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {e}")
            failed_modules.append(module)
    
    print("-" * 40)
    
    if failed_modules:
        print(f"❌ Failed to import: {', '.join(failed_modules)}")
        return False
    else:
        print("✅ All custom modules imported successfully!")
        return True

def test_excel_file():
    """Test if Excel file exists and can be read"""
    
    print("\n🔍 Testing Excel file...")
    print("-" * 40)
    
    excel_file = "gilan.m.xlsx"
    
    if not os.path.exists(excel_file):
        print(f"❌ Excel file '{excel_file}' not found!")
        print("Please make sure the Excel file is in the current directory.")
        return False
    
    try:
        import pandas as pd
        excel_file_obj = pd.ExcelFile(excel_file)
        sheet_names = excel_file_obj.sheet_names
        print(f"✅ Excel file found with {len(sheet_names)} sheets")
        print(f"📋 Sheet names: {sheet_names}")
        return True
    except Exception as e:
        print(f"❌ Error reading Excel file: {e}")
        return False

def main():
    """Run all tests"""
    
    print("🧪 River Flow Analysis - Installation Test")
    print("=" * 50)
    
    # Test package imports
    packages_ok = test_imports()
    
    # Test custom modules
    modules_ok = test_custom_modules()
    
    # Test Excel file
    excel_ok = test_excel_file()
    
    print("\n" + "=" * 50)
    
    if packages_ok and modules_ok and excel_ok:
        print("🎉 All tests passed! You're ready to run the analysis.")
        print("Run: python run_analysis.py")
        return True
    else:
        print("💥 Some tests failed. Please fix the issues above.")
        return False

if __name__ == "__main__":
    import os
    success = main()
    sys.exit(0 if success else 1)
