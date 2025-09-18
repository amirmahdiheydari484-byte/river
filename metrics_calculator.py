"""
Metrics Calculator for River Flow Prediction
Implements various error metrics and evaluation functions
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class MetricsCalculator:
    """Class for calculating various error metrics and evaluation scores"""
    
    def __init__(self):
        """Initialize the metrics calculator"""
        self.metrics_results = {}
        
    def calculate_r2_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate R² (Coefficient of Determination)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            R² score
        """
        return r2_score(y_true, y_pred)
    
    def calculate_rmse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate RMSE (Root Mean Square Error)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            RMSE value
        """
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    def calculate_mae(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate MAE (Mean Absolute Error)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            MAE value
        """
        return mean_absolute_error(y_true, y_pred)
    
    def calculate_mbe(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate MBE (Mean Bias Error)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            MBE value
        """
        return np.mean(y_pred - y_true)
    
    def calculate_nse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate NSE (Nash-Sutcliffe Efficiency)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            NSE value
        """
        numerator = np.sum((y_true - y_pred) ** 2)
        denominator = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if denominator == 0:
            return 0.0
        
        return 1 - (numerator / denominator)
    
    def calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate MAPE (Mean Absolute Percentage Error)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            MAPE value
        """
        # Avoid division by zero
        mask = y_true != 0
        if not np.any(mask):
            return 0.0
        
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def calculate_rmse_normalized(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Normalized RMSE
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Normalized RMSE value
        """
        rmse = self.calculate_rmse(y_true, y_pred)
        mean_true = np.mean(y_true)
        
        if mean_true == 0:
            return 0.0
        
        return (rmse / mean_true) * 100
    
    def calculate_mae_normalized(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Normalized MAE
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Normalized MAE value
        """
        mae = self.calculate_mae(y_true, y_pred)
        mean_true = np.mean(y_true)
        
        if mean_true == 0:
            return 0.0
        
        return (mae / mean_true) * 100
    
    def calculate_kge(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate KGE (Kling-Gupta Efficiency)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            KGE value
        """
        # Calculate components
        r = np.corrcoef(y_true, y_pred)[0, 1]  # Correlation
        alpha = np.std(y_pred) / np.std(y_true)  # Variability ratio
        beta = np.mean(y_pred) / np.mean(y_true)  # Bias ratio
        
        # Handle NaN values
        if np.isnan(r) or np.isnan(alpha) or np.isnan(beta):
            return 0.0
        
        # Calculate KGE
        kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
        
        return kge
    
    def calculate_pbias(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate PBIAS (Percent Bias)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            PBIAS value
        """
        numerator = np.sum(y_true - y_pred)
        denominator = np.sum(y_true)
        
        if denominator == 0:
            return 0.0
        
        return (numerator / denominator) * 100
    
    def calculate_all_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate all available metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary with all metric values
        """
        metrics = {}
        
        # Core metrics requested by user
        metrics['R2'] = self.calculate_r2_score(y_true, y_pred)
        metrics['RMSE'] = self.calculate_rmse(y_true, y_pred)
        metrics['MAE'] = self.calculate_mae(y_true, y_pred)
        metrics['MBE'] = self.calculate_mbe(y_true, y_pred)
        metrics['NSE'] = self.calculate_nse(y_true, y_pred)
        
        # Additional useful metrics
        metrics['MAPE'] = self.calculate_mape(y_true, y_pred)
        metrics['RMSE_Normalized'] = self.calculate_rmse_normalized(y_true, y_pred)
        metrics['MAE_Normalized'] = self.calculate_mae_normalized(y_true, y_pred)
        metrics['KGE'] = self.calculate_kge(y_true, y_pred)
        metrics['PBIAS'] = self.calculate_pbias(y_true, y_pred)
        
        return metrics
    
    def calculate_metrics_for_multiple_flows(self, flow_data: Dict[str, Dict]) -> Dict[str, Dict[str, float]]:
        """
        Calculate metrics for multiple flow predictions
        
        Args:
            flow_data: Dictionary with flow predictions and true values
            
        Returns:
            Dictionary with metrics for each flow
        """
        all_metrics = {}
        
        for flow_name, data in flow_data.items():
            y_true = data['y_true']
            y_pred = data['y_pred']
            
            metrics = self.calculate_all_metrics(y_true, y_pred)
            all_metrics[flow_name] = metrics
        
        return all_metrics
    
    def create_metrics_matrix(self, metrics_results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """
        Create a matrix of metrics for all flows
        
        Args:
            metrics_results: Dictionary with metrics for each flow
            
        Returns:
            DataFrame with metrics matrix
        """
        # Create DataFrame
        df = pd.DataFrame(metrics_results).T
        
        # Round to 4 decimal places
        df = df.round(4)
        
        return df
    
    def rank_models_by_metric(self, metrics_results: Dict[str, Dict[str, float]], 
                            metric: str = 'R2') -> List[Tuple[str, float]]:
        """
        Rank models by a specific metric
        
        Args:
            metrics_results: Dictionary with metrics for each flow
            metric: Metric to rank by
            
        Returns:
            List of (flow_name, metric_value) tuples sorted by metric
        """
        rankings = []
        
        for flow_name, metrics in metrics_results.items():
            if metric in metrics:
                rankings.append((flow_name, metrics[metric]))
        
        # Sort by metric value (descending for R2, NSE, KGE; ascending for errors)
        if metric in ['R2', 'NSE', 'KGE']:
            rankings.sort(key=lambda x: x[1], reverse=True)
        else:
            rankings.sort(key=lambda x: x[1])
        
        return rankings
    
    def get_best_model(self, metrics_results: Dict[str, Dict[str, float]], 
                      metric: str = 'R2') -> Tuple[str, float]:
        """
        Get the best model based on a specific metric
        
        Args:
            metrics_results: Dictionary with metrics for each flow
            metric: Metric to evaluate
            
        Returns:
            Tuple of (best_flow_name, best_metric_value)
        """
        rankings = self.rank_models_by_metric(metrics_results, metric)
        
        if rankings:
            return rankings[0]
        else:
            return None, None
    
    def calculate_ensemble_metrics(self, y_true: np.ndarray, 
                                 predictions: List[np.ndarray]) -> Dict[str, float]:
        """
        Calculate metrics for ensemble predictions
        
        Args:
            y_true: True values
            predictions: List of prediction arrays
            
        Returns:
            Dictionary with ensemble metrics
        """
        # Calculate ensemble prediction (mean)
        y_ensemble = np.mean(predictions, axis=0)
        
        # Calculate metrics for ensemble
        ensemble_metrics = self.calculate_all_metrics(y_true, y_ensemble)
        
        return ensemble_metrics
    
    def create_comprehensive_report(self, metrics_results: Dict[str, Dict[str, float]]) -> Dict:
        """
        Create a comprehensive evaluation report
        
        Args:
            metrics_results: Dictionary with metrics for each flow
            
        Returns:
            Dictionary with comprehensive report
        """
        report = {}
        
        # Create metrics matrix
        metrics_matrix = self.create_metrics_matrix(metrics_results)
        report['metrics_matrix'] = metrics_matrix
        
        # Get best models for each metric
        best_models = {}
        for metric in ['R2', 'RMSE', 'MAE', 'MBE', 'NSE']:
            best_model, best_value = self.get_best_model(metrics_results, metric)
            best_models[metric] = {'model': best_model, 'value': best_value}
        
        report['best_models'] = best_models
        
        # Calculate average metrics
        avg_metrics = {}
        for metric in ['R2', 'RMSE', 'MAE', 'MBE', 'NSE']:
            values = [metrics[metric] for metrics in metrics_results.values() if metric in metrics]
            if values:
                avg_metrics[metric] = np.mean(values)
        
        report['average_metrics'] = avg_metrics
        
        # Model rankings
        rankings = {}
        for metric in ['R2', 'RMSE', 'MAE', 'MBE', 'NSE']:
            rankings[metric] = self.rank_models_by_metric(metrics_results, metric)
        
        report['rankings'] = rankings
        
        return report
