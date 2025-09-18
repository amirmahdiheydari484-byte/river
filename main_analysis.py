"""
Main Analysis Script for River Flow Prediction
Integrates all modules to perform comprehensive analysis
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_processor import RiverFlowDataProcessor
from deep_learning_model import RiverFlowDeepLearningModel
from feature_analyzer import FeatureAnalyzer
from metrics_calculator import MetricsCalculator
from excel_generator import ExcelGenerator

class RiverFlowAnalysis:
    """Main class for comprehensive river flow analysis"""
    
    def __init__(self, excel_path: str, output_dir: str = "results"):
        """
        Initialize the analysis
        
        Args:
            excel_path: Path to the Excel file
            output_dir: Directory to save results
        """
        self.excel_path = excel_path
        self.output_dir = output_dir
        self.data_processor = RiverFlowDataProcessor(excel_path)
        self.feature_analyzer = FeatureAnalyzer()
        self.metrics_calculator = MetricsCalculator()
        self.excel_generator = ExcelGenerator()
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Results storage
        self.analysis_results = {
            'sheet_results': {},
            'metrics_results': {},
            'feature_results': {},
            'best_models': {}
        }
    
    def run_complete_analysis(self, model_types: List[str] = None) -> Dict:
        """
        Run complete analysis on all sheets
        
        Args:
            model_types: List of model types to test
            
        Returns:
            Dictionary with complete analysis results
        """
        if model_types is None:
            model_types = ['lstm', 'gru', 'cnn_lstm', 'transformer']
        
        print("Starting comprehensive river flow analysis...")
        print(f"Excel file: {self.excel_path}")
        print(f"Output directory: {self.output_dir}")
        print(f"Model types: {model_types}")
        
        # Step 1: Read and process data
        print("\n=== Step 1: Reading and Processing Data ===")
        self.data_processor.read_excel_sheets()
        self.data_processor.process_all_sheets()
        
        # Get analysis summary
        summary = self.data_processor.get_analysis_summary()
        print(f"Processed {len(summary)} sheets")
        
        # Step 2: Analyze each sheet
        print("\n=== Step 2: Analyzing Each Sheet ===")
        for sheet_name, sheet_data in self.data_processor.processed_data.items():
            print(f"\nAnalyzing sheet: {sheet_name}")
            self.analyze_single_sheet(sheet_name, sheet_data, model_types)
        
        # Step 3: Generate comprehensive results
        print("\n=== Step 3: Generating Comprehensive Results ===")
        self.generate_comprehensive_results()
        
        # Step 4: Create Excel report
        print("\n=== Step 4: Creating Excel Report ===")
        output_path = os.path.join(self.output_dir, "river_flow_analysis_report.xlsx")
        self.excel_generator.create_comprehensive_report(self.analysis_results, output_path)
        
        print(f"\nAnalysis completed! Results saved to: {output_path}")
        return self.analysis_results
    
    def analyze_single_sheet(self, sheet_name: str, sheet_data: Dict, 
                           model_types: List[str]) -> Dict:
        """
        Analyze a single sheet
        
        Args:
            sheet_name: Name of the sheet
            sheet_data: Processed data for the sheet
            model_types: List of model types to test
            
        Returns:
            Dictionary with analysis results for the sheet
        """
        sheet_results = {
            'flow_columns': sheet_data['flow_columns'],
            'feature_columns': sheet_data['feature_columns'],
            'flow_metrics': {},
            'feature_analysis': {},
            'best_model': None
        }
        
        # Get data
        df = sheet_data['original_data']
        flow_columns = sheet_data['flow_columns']
        feature_columns = sheet_data['feature_columns']
        
        if not flow_columns or not feature_columns:
            print(f"  No flow or feature columns found in sheet {sheet_name}")
            return sheet_results
        
        # Analyze each flow column
        for flow_col in flow_columns:
            print(f"  Analyzing flow: {flow_col}")
            
            # Prepare data for this flow
            flow_data = self.prepare_flow_data(df, flow_col, feature_columns)
            
            if flow_data is None:
                continue
            
            # Test different models
            best_model_results = self.test_models_for_flow(
                flow_data, flow_col, model_types
            )
            
            # Store results
            sheet_results['flow_metrics'][flow_col] = best_model_results['metrics']
            sheet_results['best_model'] = best_model_results['model_type']
            
            # Feature analysis for this flow
            feature_analysis = self.analyze_features_for_flow(
                flow_data, flow_col, feature_columns
            )
            sheet_results['feature_analysis'][flow_col] = feature_analysis
        
        # Store sheet results
        self.analysis_results['sheet_results'][sheet_name] = sheet_results
        
        return sheet_results
    
    def prepare_flow_data(self, df: pd.DataFrame, flow_col: str, 
                         feature_columns: List[str]) -> Optional[Dict]:
        """
        Prepare data for a specific flow column
        
        Args:
            df: DataFrame with data
            flow_col: Flow column name
            feature_columns: List of feature column names
            
        Returns:
            Dictionary with prepared data or None if invalid
        """
        try:
            # Check if flow column exists and has valid data
            if flow_col not in df.columns:
                return None
            
            # Remove rows with missing flow data
            valid_rows = df[flow_col].notna()
            if valid_rows.sum() < 10:  # Need at least 10 data points
                return None
            
            df_clean = df[valid_rows].copy()
            
            # Prepare features
            features = df_clean[feature_columns].copy()
            target = df_clean[flow_col].copy()
            
            # Remove rows with missing feature data
            feature_mask = features.notna().all(axis=1)
            features = features[feature_mask]
            target = target[feature_mask]
            
            if len(features) < 10:
                return None
            
            # Handle missing values in features
            features = features.fillna(features.median())
            
            return {
                'features': features,
                'target': target,
                'feature_names': feature_columns
            }
            
        except Exception as e:
            print(f"    Error preparing data for {flow_col}: {e}")
            return None
    
    def test_models_for_flow(self, flow_data: Dict, flow_col: str, 
                           model_types: List[str]) -> Dict:
        """
        Test different models for a specific flow
        
        Args:
            flow_data: Prepared data for the flow
            flow_col: Flow column name
            model_types: List of model types to test
            
        Returns:
            Dictionary with best model results
        """
        features = flow_data['features']
        target = flow_data['target']
        
        best_metrics = None
        best_model_type = None
        
        # Test each model type
        for model_type in model_types:
            try:
                print(f"    Testing {model_type} model...")
                
                # Create and train model
                model = RiverFlowDeepLearningModel(model_type)
                
                # Prepare sequences for time series
                sequence_length = min(12, len(features) // 4)
                if sequence_length < 3:
                    sequence_length = 3
                
                # Convert to numpy arrays
                X = features.values
                y = target.values
                
                # Create sequences
                X_seq, y_seq = model.prepare_sequences(X, y, sequence_length)
                
                if len(X_seq) < 10:
                    continue
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X_seq, y_seq, test_size=0.2, random_state=42
                )
                
                # Train model
                model.train_model(X_train, y_train, X_test, y_test, epochs=50)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                metrics = self.metrics_calculator.calculate_all_metrics(y_test, y_pred)
                
                # Check if this is the best model (using R² as primary metric)
                if best_metrics is None or metrics['R2'] > best_metrics['R2']:
                    best_metrics = metrics
                    best_model_type = model_type
                
                print(f"      {model_type} - R²: {metrics['R2']:.4f}, RMSE: {metrics['RMSE']:.4f}")
                
            except Exception as e:
                print(f"      Error with {model_type}: {e}")
                continue
        
        return {
            'metrics': best_metrics or {},
            'model_type': best_model_type
        }
    
    def analyze_features_for_flow(self, flow_data: Dict, flow_col: str, 
                                feature_columns: List[str]) -> Dict:
        """
        Analyze feature importance for a specific flow
        
        Args:
            flow_data: Prepared data for the flow
            flow_col: Flow column name
            feature_columns: List of feature column names
            
        Returns:
            Dictionary with feature analysis results
        """
        features = flow_data['features']
        target = flow_data['target']
        
        try:
            # Calculate comprehensive feature importance
            importance_scores = self.feature_analyzer.calculate_comprehensive_importance(
                features, target
            )
            
            # Calculate feature effects
            feature_effects = self.feature_analyzer.calculate_feature_effects(
                features, target
            )
            
            # Get feature summary
            feature_summary = self.feature_analyzer.get_feature_summary(
                importance_scores, feature_effects
            )
            
            return feature_summary
            
        except Exception as e:
            print(f"    Error analyzing features for {flow_col}: {e}")
            return {}
    
    def generate_comprehensive_results(self):
        """Generate comprehensive results from all sheet analyses"""
        # Aggregate metrics results
        all_metrics = {}
        for sheet_name, sheet_data in self.analysis_results['sheet_results'].items():
            for flow_name, metrics in sheet_data['flow_metrics'].items():
                flow_key = f"{sheet_name}_{flow_name}"
                all_metrics[flow_key] = metrics
        
        self.analysis_results['metrics_results'] = all_metrics
        
        # Aggregate feature results
        all_feature_results = {}
        for sheet_name, sheet_data in self.analysis_results['sheet_results'].items():
            all_feature_results[sheet_name] = {
                'flow_columns': sheet_data['flow_columns'],
                'feature_columns': sheet_data['feature_columns'],
                'feature_analysis': sheet_data['feature_analysis']
            }
        
        self.analysis_results['feature_results'] = all_feature_results
        
        # Find best models
        best_models = {}
        for metric in ['R2', 'RMSE', 'MAE', 'MBE', 'NSE']:
            best_model, best_value = self.metrics_calculator.get_best_model(
                all_metrics, metric
            )
            if best_model:
                # Extract sheet name from flow key
                sheet_name = best_model.split('_')[0]
                best_models[metric] = {
                    'model': best_model,
                    'value': best_value,
                    'sheet': sheet_name
                }
        
        self.analysis_results['best_models'] = best_models
    
    def print_analysis_summary(self):
        """Print summary of the analysis"""
        print("\n" + "="*60)
        print("ANALYSIS SUMMARY")
        print("="*60)
        
        # Overall statistics
        total_sheets = len(self.analysis_results['sheet_results'])
        total_flows = len(self.analysis_results['metrics_results'])
        
        print(f"Total Sheets Analyzed: {total_sheets}")
        print(f"Total Flow Columns: {total_flows}")
        
        # Best models
        print("\nBest Performing Models:")
        best_models = self.analysis_results['best_models']
        for metric, info in best_models.items():
            print(f"  {metric}: {info['model']} (Value: {info['value']:.4f})")
        
        # Average metrics
        print("\nAverage Metrics Across All Flows:")
        metrics_results = self.analysis_results['metrics_results']
        for metric in ['R2', 'RMSE', 'MAE', 'MBE', 'NSE']:
            values = [metrics[metric] for metrics in metrics_results.values() if metric in metrics]
            if values:
                avg_value = np.mean(values)
                print(f"  {metric}: {avg_value:.4f}")
        
        print("\n" + "="*60)

def main():
    """Main function to run the analysis"""
    # Configuration
    excel_path = "gilan.m.xlsx"  # Update with your Excel file path
    output_dir = "results"
    
    # Model types to test
    model_types = ['lstm', 'gru', 'cnn_lstm', 'transformer']
    
    # Check if Excel file exists
    if not os.path.exists(excel_path):
        print(f"Error: Excel file '{excel_path}' not found!")
        print("Please make sure the Excel file is in the current directory.")
        return
    
    try:
        # Create analysis instance
        analysis = RiverFlowAnalysis(excel_path, output_dir)
        
        # Run complete analysis
        results = analysis.run_complete_analysis(model_types)
        
        # Print summary
        analysis.print_analysis_summary()
        
        print(f"\nAnalysis completed successfully!")
        print(f"Results saved to: {output_dir}/")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
