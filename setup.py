#!/usr/bin/env python3
"""
Setup script for River Flow Analysis Project
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    directories = ["results", "models", "logs"]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True

def check_excel_file():
    """Check if Excel file exists"""
    excel_file = "gilan.m.xlsx"
    
    if os.path.exists(excel_file):
        print(f"✅ Excel file found: {excel_file}")
        return True
    else:
        print(f"❌ Excel file not found: {excel_file}")
        print("Please make sure your Excel file is in the current directory.")
        return False

def main():
    """Main setup function"""
    print("🚀 River Flow Analysis Project Setup")
    print("=" * 50)
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Create directories
    if not create_directories():
        return False
    
    # Check Excel file
    if not check_excel_file():
        return False
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run: python test_installation.py")
    print("2. Run: python run_analysis.py")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
