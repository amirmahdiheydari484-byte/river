"""
Feature Analysis Module for River Flow Prediction
Implements feature importance analysis and ranking
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import mutual_info_regression, f_regression
import shap
import warnings
warnings.filterwarnings('ignore')

class FeatureAnalyzer:
    """Class for analyzing feature importance and effects on river flow"""
    
    def __init__(self):
        """Initialize the feature analyzer"""
        self.feature_importance_scores = {}
        self.feature_effects = {}
        self.correlation_matrix = None
        
    def calculate_correlation_analysis(self, features: pd.DataFrame, 
                                     target: pd.Series) -> Dict[str, float]:
        """
        Calculate correlation between features and target
        
        Args:
            features: Feature DataFrame
            target: Target series
            
        Returns:
            Dictionary with correlation scores
        """
        correlations = {}
        
        for feature in features.columns:
            if features[feature].dtype in ['float64', 'int64']:
                corr = features[feature].corr(target)
                correlations[feature] = abs(corr)  # Use absolute value
        
        return correlations
    
    def calculate_mutual_information(self, features: pd.DataFrame, 
                                   target: pd.Series) -> Dict[str, float]:
        """
        Calculate mutual information between features and target
        
        Args:
            features: Feature DataFrame
            target: Target series
            
        Returns:
            Dictionary with mutual information scores
        """
        mi_scores = {}
        
        # Handle missing values
        features_clean = features.fillna(features.median())
        target_clean = target.fillna(target.median())
        
        # Calculate mutual information
        mi_values = mutual_info_regression(features_clean, target_clean, random_state=42)
        
        for i, feature in enumerate(features.columns):
            mi_scores[feature] = mi_values[i]
        
        return mi_scores
    
    def calculate_f_statistic(self, features: pd.DataFrame, 
                            target: pd.Series) -> Dict[str, float]:
        """
        Calculate F-statistic between features and target
        
        Args:
            features: Feature DataFrame
            target: Target series
            
        Returns:
            Dictionary with F-statistic scores
        """
        f_scores = {}
        
        # Handle missing values
        features_clean = features.fillna(features.median())
        target_clean = target.fillna(target.median())
        
        # Calculate F-statistic
        f_values, _ = f_regression(features_clean, target_clean)
        
        for i, feature in enumerate(features.columns):
            f_scores[feature] = f_values[i]
        
        return f_scores
    
    def calculate_tree_based_importance(self, features: pd.DataFrame, 
                                      target: pd.Series) -> Dict[str, float]:
        """
        Calculate feature importance using tree-based models
        
        Args:
            features: Feature DataFrame
            target: Target series
            
        Returns:
            Dictionary with feature importance scores
        """
        # Handle missing values
        features_clean = features.fillna(features.median())
        target_clean = target.fillna(target.median())
        
        # Random Forest
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(features_clean, target_clean)
        rf_importance = dict(zip(features.columns, rf_model.feature_importances_))
        
        # Gradient Boosting
        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb_model.fit(features_clean, target_clean)
        gb_importance = dict(zip(features.columns, gb_model.feature_importances_))
        
        # Average the importance scores
        avg_importance = {}
        for feature in features.columns:
            avg_importance[feature] = (rf_importance[feature] + gb_importance[feature]) / 2
        
        return avg_importance
    
    def calculate_shap_values(self, model, features: pd.DataFrame, 
                            target: pd.Series) -> Dict[str, float]:
        """
        Calculate SHAP values for feature importance
        
        Args:
            model: Trained model
            features: Feature DataFrame
            target: Target series
            
        Returns:
            Dictionary with SHAP importance scores
        """
        try:
            # Handle missing values
            features_clean = features.fillna(features.median())
            
            # Create SHAP explainer
            explainer = shap.Explainer(model)
            shap_values = explainer(features_clean)
            
            # Calculate mean absolute SHAP values
            shap_importance = {}
            for i, feature in enumerate(features.columns):
                shap_importance[feature] = np.mean(np.abs(shap_values.values[:, i]))
            
            return shap_importance
            
        except Exception as e:
            print(f"Error calculating SHAP values: {e}")
            return {}
    
    def calculate_comprehensive_importance(self, features: pd.DataFrame, 
                                         target: pd.Series,
                                         model=None) -> Dict[str, Dict[str, float]]:
        """
        Calculate comprehensive feature importance using multiple methods
        
        Args:
            features: Feature DataFrame
            target: Target series
            model: Optional trained model for SHAP analysis
            
        Returns:
            Dictionary with all importance scores
        """
        importance_scores = {}
        
        # Correlation analysis
        importance_scores['correlation'] = self.calculate_correlation_analysis(features, target)
        
        # Mutual information
        importance_scores['mutual_information'] = self.calculate_mutual_information(features, target)
        
        # F-statistic
        importance_scores['f_statistic'] = self.calculate_f_statistic(features, target)
        
        # Tree-based importance
        importance_scores['tree_based'] = self.calculate_tree_based_importance(features, target)
        
        # SHAP values (if model provided)
        if model is not None:
            importance_scores['shap'] = self.calculate_shap_values(model, features, target)
        
        return importance_scores
    
    def rank_features(self, importance_scores: Dict[str, Dict[str, float]]) -> Dict[str, List[Tuple[str, float]]]:
        """
        Rank features based on different importance measures
        
        Args:
            importance_scores: Dictionary with importance scores
            
        Returns:
            Dictionary with ranked features for each method
        """
        ranked_features = {}
        
        for method, scores in importance_scores.items():
            # Sort features by importance (descending)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            ranked_features[method] = ranked
        
        return ranked_features
    
    def get_top_features(self, ranked_features: Dict[str, List[Tuple[str, float]]], 
                        n_top: int = 5) -> Dict[str, List[str]]:
        """
        Get top N features for each method
        
        Args:
            ranked_features: Dictionary with ranked features
            n_top: Number of top features to return
            
        Returns:
            Dictionary with top features for each method
        """
        top_features = {}
        
        for method, ranked in ranked_features.items():
            top_features[method] = [feature for feature, score in ranked[:n_top]]
        
        return top_features
    
    def calculate_feature_effects(self, features: pd.DataFrame, 
                                target: pd.Series) -> Dict[str, Dict[str, float]]:
        """
        Calculate feature effects (min, max, mean impact)
        
        Args:
            features: Feature DataFrame
            target: Target series
            
        Returns:
            Dictionary with feature effects
        """
        effects = {}
        
        for feature in features.columns:
            if features[feature].dtype in ['float64', 'int64']:
                # Calculate statistics
                feature_min = features[feature].min()
                feature_max = features[feature].max()
                feature_mean = features[feature].mean()
                
                # Calculate target statistics for different feature ranges
                low_threshold = features[feature].quantile(0.25)
                high_threshold = features[feature].quantile(0.75)
                
                low_target = target[features[feature] <= low_threshold].mean()
                high_target = target[features[feature] >= high_threshold].mean()
                mean_target = target.mean()
                
                effects[feature] = {
                    'min_value': feature_min,
                    'max_value': feature_max,
                    'mean_value': feature_mean,
                    'low_impact': low_target,
                    'high_impact': high_target,
                    'mean_impact': mean_target,
                    'impact_range': high_target - low_target
                }
        
        return effects
    
    def create_feature_matrix(self, importance_scores: Dict[str, Dict[str, float]], 
                            feature_effects: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """
        Create comprehensive feature analysis matrix
        
        Args:
            importance_scores: Dictionary with importance scores
            feature_effects: Dictionary with feature effects
            
        Returns:
            DataFrame with comprehensive feature analysis
        """
        # Get all unique features
        all_features = set()
        for scores in importance_scores.values():
            all_features.update(scores.keys())
        all_features.update(feature_effects.keys())
        
        # Create matrix
        matrix_data = []
        
        for feature in all_features:
            row = {'feature': feature}
            
            # Add importance scores
            for method, scores in importance_scores.items():
                row[f'{method}_importance'] = scores.get(feature, 0)
            
            # Add feature effects
            if feature in feature_effects:
                effects = feature_effects[feature]
                row.update({
                    'min_value': effects['min_value'],
                    'max_value': effects['max_value'],
                    'mean_value': effects['mean_value'],
                    'impact_range': effects['impact_range']
                })
            
            matrix_data.append(row)
        
        return pd.DataFrame(matrix_data)
    
    def analyze_feature_interactions(self, features: pd.DataFrame, 
                                   target: pd.Series) -> pd.DataFrame:
        """
        Analyze feature interactions using correlation matrix
        
        Args:
            features: Feature DataFrame
            target: Target series
            
        Returns:
            Correlation matrix DataFrame
        """
        # Combine features and target
        data = features.copy()
        data['target'] = target
        
        # Calculate correlation matrix
        correlation_matrix = data.corr()
        
        # Store for later use
        self.correlation_matrix = correlation_matrix
        
        return correlation_matrix
    
    def get_feature_summary(self, importance_scores: Dict[str, Dict[str, float]], 
                          feature_effects: Dict[str, Dict[str, float]]) -> Dict:
        """
        Get comprehensive feature analysis summary
        
        Args:
            importance_scores: Dictionary with importance scores
            feature_effects: Dictionary with feature effects
            
        Returns:
            Dictionary with analysis summary
        """
        # Rank features
        ranked_features = self.rank_features(importance_scores)
        
        # Get top features
        top_features = self.get_top_features(ranked_features, n_top=5)
        
        # Create feature matrix
        feature_matrix = self.create_feature_matrix(importance_scores, feature_effects)
        
        # Calculate average importance across methods
        avg_importance = {}
        for feature in feature_matrix['feature']:
            scores = []
            for method in importance_scores.keys():
                if feature in importance_scores[method]:
                    scores.append(importance_scores[method][feature])
            if scores:
                avg_importance[feature] = np.mean(scores)
        
        # Sort by average importance
        sorted_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)
        
        summary = {
            'ranked_features': ranked_features,
            'top_features': top_features,
            'feature_matrix': feature_matrix,
            'average_importance': dict(sorted_features),
            'most_important_feature': sorted_features[0][0] if sorted_features else None,
            'least_important_feature': sorted_features[-1][0] if sorted_features else None
        }
        
        return summary
