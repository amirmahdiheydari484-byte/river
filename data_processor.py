"""
Data processing module for river flow analysis
Handles Excel data reading, preprocessing, and feature engineering
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class RiverFlowDataProcessor:
    """Class for processing river flow data from Excel files"""
    
    def __init__(self, excel_path: str):
        """
        Initialize the data processor
        
        Args:
            excel_path: Path to the Excel file
        """
        self.excel_path = excel_path
        self.sheets_data = {}
        self.processed_data = {}
        
    def read_excel_sheets(self) -> Dict[str, pd.DataFrame]:
        """
        Read all sheets from Excel file
        
        Returns:
            Dictionary with sheet names as keys and DataFrames as values
        """
        try:
            # Read all sheets
            excel_file = pd.ExcelFile(self.excel_path)
            sheet_names = excel_file.sheet_names
            
            print(f"Found {len(sheet_names)} sheets: {sheet_names}")
            
            for sheet_name in sheet_names:
                try:
                    df = pd.read_excel(self.excel_path, sheet_name=sheet_name)
                    self.sheets_data[sheet_name] = df
                    print(f"Successfully read sheet '{sheet_name}' with shape {df.shape}")
                except Exception as e:
                    print(f"Error reading sheet '{sheet_name}': {e}")
                    
            return self.sheets_data
            
        except Exception as e:
            print(f"Error reading Excel file: {e}")
            return {}
    
    def identify_flow_columns(self, df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """
        Identify flow columns and feature columns in the dataset
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Tuple of (flow_columns, feature_columns)
        """
        flow_keywords = ['دبی', 'flow', 'discharge', 'q', 'دبی_حداقل', 'min_flow']
        feature_keywords = ['بارش', 'precipitation', 'rain', 'دما', 'temperature', 'temp', 
                           'رطوبت', 'humidity', 'باد', 'wind', 'فشار', 'pressure']
        
        all_columns = df.columns.astype(str).tolist()
        flow_columns = []
        feature_columns = []
        
        for col in all_columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in flow_keywords):
                flow_columns.append(col)
            elif any(keyword in col_lower for keyword in feature_keywords):
                feature_columns.append(col)
            elif df[col].dtype in ['float64', 'int64'] and col not in flow_columns:
                # Assume numeric columns that aren't flow are features
                feature_columns.append(col)
        
        return flow_columns, feature_columns
    
    def preprocess_data(self, df: pd.DataFrame, sheet_name: str) -> Dict:
        """
        Preprocess data for a single sheet
        
        Args:
            df: DataFrame to preprocess
            sheet_name: Name of the sheet
            
        Returns:
            Dictionary with processed data
        """
        # Create a copy to avoid modifying original
        df_processed = df.copy()
        
        # Identify flow and feature columns
        flow_columns, feature_columns = self.identify_flow_columns(df_processed)
        
        print(f"Sheet '{sheet_name}':")
        print(f"  Flow columns: {flow_columns}")
        print(f"  Feature columns: {feature_columns}")
        
        # Handle missing values
        df_processed = self.handle_missing_values(df_processed)
        
        # Create time series features if date column exists
        df_processed = self.create_time_features(df_processed)
        
        # Normalize data
        df_normalized = self.normalize_data(df_processed, flow_columns, feature_columns)
        
        return {
            'original_data': df_processed,
            'normalized_data': df_normalized,
            'flow_columns': flow_columns,
            'feature_columns': feature_columns,
            'sheet_name': sheet_name
        }
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with handled missing values
        """
        df_processed = df.copy()
        
        # For numeric columns, use interpolation or forward fill
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if df_processed[col].isnull().any():
                # Use linear interpolation for time series data
                df_processed[col] = df_processed[col].interpolate(method='linear')
                # Fill remaining NaN with forward fill
                df_processed[col] = df_processed[col].fillna(method='ffill')
                # Fill any remaining NaN with backward fill
                df_processed[col] = df_processed[col].fillna(method='bfill')
        
        return df_processed
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features if date column exists
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with time features
        """
        df_processed = df.copy()
        
        # Look for date columns
        date_columns = []
        for col in df_processed.columns:
            if df_processed[col].dtype == 'datetime64[ns]' or 'date' in col.lower() or 'زمان' in col:
                date_columns.append(col)
        
        if date_columns:
            date_col = date_columns[0]
            try:
                if df_processed[date_col].dtype != 'datetime64[ns]':
                    df_processed[date_col] = pd.to_datetime(df_processed[date_col])
                
                # Create time features
                df_processed['year'] = df_processed[date_col].dt.year
                df_processed['month'] = df_processed[date_col].dt.month
                df_processed['day'] = df_processed[date_col].dt.day
                df_processed['day_of_year'] = df_processed[date_col].dt.dayofyear
                df_processed['season'] = df_processed[date_col].dt.month % 12 // 3 + 1
                
                print(f"Created time features from column: {date_col}")
                
            except Exception as e:
                print(f"Error creating time features: {e}")
        
        return df_processed
    
    def normalize_data(self, df: pd.DataFrame, flow_columns: List[str], feature_columns: List[str]) -> pd.DataFrame:
        """
        Normalize the data using MinMax scaling
        
        Args:
            df: DataFrame to normalize
            flow_columns: List of flow column names
            feature_columns: List of feature column names
            
        Returns:
            Normalized DataFrame
        """
        from sklearn.preprocessing import MinMaxScaler
        
        df_normalized = df.copy()
        scaler = MinMaxScaler()
        
        # Normalize flow columns
        for col in flow_columns:
            if col in df_normalized.columns:
                df_normalized[f'{col}_normalized'] = scaler.fit_transform(df_normalized[[col]])
        
        # Normalize feature columns
        for col in feature_columns:
            if col in df_normalized.columns:
                df_normalized[f'{col}_normalized'] = scaler.fit_transform(df_normalized[[col]])
        
        return df_normalized
    
    def process_all_sheets(self) -> Dict:
        """
        Process all sheets in the Excel file
        
        Returns:
            Dictionary with processed data for all sheets
        """
        if not self.sheets_data:
            self.read_excel_sheets()
        
        for sheet_name, df in self.sheets_data.items():
            try:
                self.processed_data[sheet_name] = self.preprocess_data(df, sheet_name)
                print(f"Successfully processed sheet: {sheet_name}")
            except Exception as e:
                print(f"Error processing sheet '{sheet_name}': {e}")
        
        return self.processed_data
    
    def get_analysis_summary(self) -> Dict:
        """
        Get summary of the analysis
        
        Returns:
            Dictionary with analysis summary
        """
        summary = {}
        
        for sheet_name, data in self.processed_data.items():
            summary[sheet_name] = {
                'total_rows': len(data['original_data']),
                'flow_columns': len(data['flow_columns']),
                'feature_columns': len(data['feature_columns']),
                'flow_column_names': data['flow_columns'],
                'feature_column_names': data['feature_columns']
            }
        
        return summary
