#!/usr/bin/env python3
"""
Simple script to run the river flow analysis
"""

import os
import sys
from main_analysis import RiverFlowAnalysis

def main():
    """Run the river flow analysis"""
    
    # Configuration
    excel_file = "gilan.m.xlsx"
    output_directory = "results"
    
    # Check if Excel file exists
    if not os.path.exists(excel_file):
        print(f"❌ Error: Excel file '{excel_file}' not found!")
        print("Please make sure the Excel file is in the current directory.")
        return False
    
    print("🌊 River Flow Analysis Starting...")
    print(f"📁 Excel file: {excel_file}")
    print(f"📂 Output directory: {output_directory}")
    print("-" * 50)
    
    try:
        # Create analysis instance
        analysis = RiverFlowAnalysis(excel_file, output_directory)
        
        # Run complete analysis
        print("🚀 Running comprehensive analysis...")
        results = analysis.run_complete_analysis()
        
        # Print summary
        analysis.print_analysis_summary()
        
        print("\n✅ Analysis completed successfully!")
        print(f"📊 Results saved to: {output_directory}/")
        print(f"📋 Excel report: {output_directory}/river_flow_analysis_report.xlsx")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 Analysis completed successfully!")
    else:
        print("\n💥 Analysis failed. Please check the error messages above.")
        sys.exit(1)
