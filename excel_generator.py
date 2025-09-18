"""
Excel Generator for River Flow Analysis Results
Creates comprehensive Excel reports with matrices and analysis results
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
import warnings
warnings.filterwarnings('ignore')

class ExcelGenerator:
    """Class for generating comprehensive Excel reports"""
    
    def __init__(self):
        """Initialize the Excel generator"""
        self.workbook = None
        self.styles = self._create_styles()
        
    def _create_styles(self) -> Dict:
        """Create styling for Excel sheets"""
        styles = {
            'header': Font(bold=True, color='FFFFFF'),
            'header_fill': PatternFill(start_color='366092', end_color='366092', fill_type='solid'),
            'subheader': Font(bold=True, color='000000'),
            'subheader_fill': PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid'),
            'data': Font(size=10),
            'border': Border(
                left=Side(style='thin'),
                right=Side(style='thin'),
                top=Side(style='thin'),
                bottom=Side(style='thin')
            ),
            'center': Alignment(horizontal='center', vertical='center'),
            'left': Alignment(horizontal='left', vertical='center')
        }
        return styles
    
    def create_summary_sheet(self, analysis_results: Dict) -> None:
        """
        Create summary sheet with overall analysis results
        
        Args:
            analysis_results: Dictionary with analysis results
        """
        ws = self.workbook.create_sheet("Summary", 0)
        
        # Title
        ws['A1'] = "River Flow Analysis - Summary Report"
        ws['A1'].font = Font(bold=True, size=16)
        ws.merge_cells('A1:F1')
        
        row = 3
        
        # Analysis overview
        ws[f'A{row}'] = "Analysis Overview"
        ws[f'A{row}'].font = self.styles['subheader']
        ws[f'A{row}'].fill = self.styles['subheader_fill']
        row += 1
        
        ws[f'A{row}'] = "Total Sheets Analyzed:"
        ws[f'B{row}'] = len(analysis_results.get('sheet_results', {}))
        row += 1
        
        ws[f'A{row}'] = "Total Flow Columns:"
        total_flows = sum(len(sheet['flow_columns']) for sheet in analysis_results.get('sheet_results', {}).values())
        ws[f'B{row}'] = total_flows
        row += 1
        
        ws[f'A{row}'] = "Total Feature Columns:"
        total_features = sum(len(sheet['feature_columns']) for sheet in analysis_results.get('sheet_results', {}).values())
        ws[f'B{row}'] = total_features
        row += 2
        
        # Best performing models
        ws[f'A{row}'] = "Best Performing Models"
        ws[f'A{row}'].font = self.styles['subheader']
        ws[f'A{row}'].fill = self.styles['subheader_fill']
        row += 1
        
        # Headers
        headers = ['Metric', 'Best Model', 'Value', 'Sheet']
        for i, header in enumerate(headers):
            cell = ws.cell(row=row, column=i+1, value=header)
            cell.font = self.styles['header']
            cell.fill = self.styles['header_fill']
            cell.alignment = self.styles['center']
        row += 1
        
        # Best models data
        best_models = analysis_results.get('best_models', {})
        for metric, info in best_models.items():
            ws[f'A{row}'] = metric
            ws[f'B{row}'] = info.get('model', 'N/A')
            ws[f'C{row}'] = info.get('value', 'N/A')
            ws[f'D{row}'] = info.get('sheet', 'N/A')
            row += 1
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    def create_metrics_sheet(self, metrics_results: Dict[str, Dict[str, float]]) -> None:
        """
        Create metrics sheet with all error metrics
        
        Args:
            metrics_results: Dictionary with metrics for each flow
        """
        ws = self.workbook.create_sheet("Error_Metrics")
        
        # Title
        ws['A1'] = "Error Metrics Matrix"
        ws['A1'].font = Font(bold=True, size=14)
        ws.merge_cells('A1:H1')
        
        # Create metrics DataFrame
        df = pd.DataFrame(metrics_results).T
        
        # Add data to worksheet
        for r in dataframe_to_rows(df, index=True, header=True):
            ws.append(r)
        
        # Style the header row
        for cell in ws[2]:
            cell.font = self.styles['header']
            cell.fill = self.styles['header_fill']
            cell.alignment = self.styles['center']
        
        # Style data cells
        for row in ws.iter_rows(min_row=3, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
            for cell in row:
                cell.font = self.styles['data']
                cell.alignment = self.styles['center']
                cell.border = self.styles['border']
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 20)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    def create_feature_importance_sheet(self, feature_results: Dict) -> None:
        """
        Create feature importance sheet
        
        Args:
            feature_results: Dictionary with feature importance results
        """
        ws = self.workbook.create_sheet("Feature_Importance")
        
        # Title
        ws['A1'] = "Feature Importance Analysis"
        ws['A1'].font = Font(bold=True, size=14)
        ws.merge_cells('A1:F1')
        
        row = 3
        
        for sheet_name, sheet_data in feature_results.items():
            # Sheet header
            ws[f'A{row}'] = f"Sheet: {sheet_name}"
            ws[f'A{row}'].font = self.styles['subheader']
            ws[f'A{row}'].fill = self.styles['subheader_fill']
            ws.merge_cells(f'A{row}:F{row}')
            row += 1
            
            # Top 5 features
            ws[f'A{row}'] = "Top 5 Most Important Features:"
            ws[f'A{row}'].font = Font(bold=True)
            row += 1
            
            top_features = sheet_data.get('top_features', {})
            for method, features in top_features.items():
                ws[f'A{row}'] = f"{method}:"
                ws[f'B{row}'] = ", ".join(features[:5])
                row += 1
            
            row += 1
            
            # Most and least important features
            ws[f'A{row}'] = "Most Important Feature:"
            ws[f'B{row}'] = sheet_data.get('most_important_feature', 'N/A')
            row += 1
            
            ws[f'A{row}'] = "Least Important Feature:"
            ws[f'B{row}'] = sheet_data.get('least_important_feature', 'N/A')
            row += 2
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    def create_detailed_analysis_sheet(self, sheet_name: str, sheet_results: Dict) -> None:
        """
        Create detailed analysis sheet for a specific sheet
        
        Args:
            sheet_name: Name of the sheet
            sheet_results: Results for the specific sheet
        """
        ws = self.workbook.create_sheet(f"Analysis_{sheet_name}")
        
        # Title
        ws['A1'] = f"Detailed Analysis - {sheet_name}"
        ws['A1'].font = Font(bold=True, size=14)
        ws.merge_cells('A1:F1')
        
        row = 3
        
        # Flow columns analysis
        ws[f'A{row}'] = "Flow Columns Analysis"
        ws[f'A{row}'].font = self.styles['subheader']
        ws[f'A{row}'].fill = self.styles['subheader_fill']
        ws.merge_cells(f'A{row}:F{row}')
        row += 1
        
        # Headers for flow analysis
        headers = ['Flow Column', 'R²', 'RMSE', 'MAE', 'MBE', 'NSE']
        for i, header in enumerate(headers):
            cell = ws.cell(row=row, column=i+1, value=header)
            cell.font = self.styles['header']
            cell.fill = self.styles['header_fill']
            cell.alignment = self.styles['center']
        row += 1
        
        # Flow metrics data
        flow_metrics = sheet_results.get('flow_metrics', {})
        for flow_name, metrics in flow_metrics.items():
            ws[f'A{row}'] = flow_name
            ws[f'B{row}'] = metrics.get('R2', 'N/A')
            ws[f'C{row}'] = metrics.get('RMSE', 'N/A')
            ws[f'D{row}'] = metrics.get('MAE', 'N/A')
            ws[f'E{row}'] = metrics.get('MBE', 'N/A')
            ws[f'F{row}'] = metrics.get('NSE', 'N/A')
            row += 1
        
        row += 2
        
        # Feature importance matrix
        ws[f'A{row}'] = "Feature Importance Matrix"
        ws[f'A{row}'].font = self.styles['subheader']
        ws[f'A{row}'].fill = self.styles['subheader_fill']
        ws.merge_cells(f'A{row}:F{row}')
        row += 1
        
        # Feature importance data
        feature_matrix = sheet_results.get('feature_matrix')
        if feature_matrix is not None:
            # Add feature matrix data
            for r in dataframe_to_rows(feature_matrix, index=False, header=True):
                ws.append(r)
            
            # Style the header row
            for cell in ws[row]:
                cell.font = self.styles['header']
                cell.fill = self.styles['header_fill']
                cell.alignment = self.styles['center']
            
            # Style data cells
            for row_num in range(row+1, ws.max_row+1):
                for cell in ws[row_num]:
                    cell.font = self.styles['data']
                    cell.alignment = self.styles['center']
                    cell.border = self.styles['border']
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 20)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    def create_comprehensive_report(self, analysis_results: Dict, output_path: str) -> None:
        """
        Create comprehensive Excel report
        
        Args:
            analysis_results: Dictionary with all analysis results
            output_path: Path to save the Excel file
        """
        # Create new workbook
        self.workbook = openpyxl.Workbook()
        
        # Remove default sheet
        if 'Sheet' in self.workbook.sheetnames:
            self.workbook.remove(self.workbook['Sheet'])
        
        # Create summary sheet
        self.create_summary_sheet(analysis_results)
        
        # Create metrics sheet
        if 'metrics_results' in analysis_results:
            self.create_metrics_sheet(analysis_results['metrics_results'])
        
        # Create feature importance sheet
        if 'feature_results' in analysis_results:
            self.create_feature_importance_sheet(analysis_results['feature_results'])
        
        # Create detailed analysis sheets for each sheet
        sheet_results = analysis_results.get('sheet_results', {})
        for sheet_name, sheet_data in sheet_results.items():
            self.create_detailed_analysis_sheet(sheet_name, sheet_data)
        
        # Save workbook
        self.workbook.save(output_path)
        print(f"Comprehensive Excel report saved to: {output_path}")
    
    def create_flow_specific_matrix(self, flow_name: str, metrics: Dict[str, float], 
                                  feature_importance: Dict[str, float]) -> pd.DataFrame:
        """
        Create a matrix for a specific flow with metrics and feature importance
        
        Args:
            flow_name: Name of the flow
            metrics: Dictionary with error metrics
            feature_importance: Dictionary with feature importance scores
            
        Returns:
            DataFrame with the matrix
        """
        # Create matrix data
        matrix_data = {
            'Flow': [flow_name],
            'R2': [metrics.get('R2', 0)],
            'RMSE': [metrics.get('RMSE', 0)],
            'MAE': [metrics.get('MAE', 0)],
            'MBE': [metrics.get('MBE', 0)],
            'NSE': [metrics.get('NSE', 0)]
        }
        
        # Add top 5 features
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        for i, (feature, importance) in enumerate(sorted_features[:5]):
            matrix_data[f'Top_Feature_{i+1}'] = [feature]
            matrix_data[f'Top_Feature_{i+1}_Importance'] = [importance]
        
        # Add least important feature
        if sorted_features:
            matrix_data['Least_Important_Feature'] = [sorted_features[-1][0]]
            matrix_data['Least_Important_Feature_Importance'] = [sorted_features[-1][1]]
        
        return pd.DataFrame(matrix_data)
    
    def create_aggregated_matrix(self, all_matrices: List[pd.DataFrame]) -> pd.DataFrame:
        """
        Create aggregated matrix from all flow matrices
        
        Args:
            all_matrices: List of DataFrames for each flow
            
        Returns:
            Aggregated DataFrame
        """
        if not all_matrices:
            return pd.DataFrame()
        
        # Concatenate all matrices
        aggregated_df = pd.concat(all_matrices, ignore_index=True)
        
        return aggregated_df
