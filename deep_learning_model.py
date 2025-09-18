"""
Deep Learning Model for River Flow Prediction
Implements various deep learning architectures for time series prediction
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class RiverFlowDeepLearningModel:
    """Deep Learning model for river flow prediction"""
    
    def __init__(self, model_type: str = 'lstm'):
        """
        Initialize the deep learning model
        
        Args:
            model_type: Type of model ('lstm', 'gru', 'transformer', 'cnn_lstm')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_scaler = StandardScaler()
        self.history = None
        self.feature_importance = None
        
    def prepare_sequences(self, data: np.ndarray, target: np.ndarray, 
                         sequence_length: int = 12) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequences for time series prediction
        
        Args:
            data: Input features
            target: Target values
            sequence_length: Length of input sequences
            
        Returns:
            Tuple of (X, y) sequences
        """
        X, y = [], []
        
        for i in range(sequence_length, len(data)):
            X.append(data[i-sequence_length:i])
            y.append(target[i])
        
        return np.array(X), np.array(y)
    
    def build_lstm_model(self, input_shape: Tuple, n_features: int) -> keras.Model:
        """
        Build LSTM model
        
        Args:
            input_shape: Input shape for the model
            n_features: Number of features
            
        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            layers.LSTM(128, return_sequences=True, input_shape=input_shape),
            layers.Dropout(0.2),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(32),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    def build_gru_model(self, input_shape: Tuple, n_features: int) -> keras.Model:
        """
        Build GRU model
        
        Args:
            input_shape: Input shape for the model
            n_features: Number of features
            
        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            layers.GRU(128, return_sequences=True, input_shape=input_shape),
            layers.Dropout(0.2),
            layers.GRU(64, return_sequences=True),
            layers.Dropout(0.2),
            layers.GRU(32),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    def build_cnn_lstm_model(self, input_shape: Tuple, n_features: int) -> keras.Model:
        """
        Build CNN-LSTM hybrid model
        
        Args:
            input_shape: Input shape for the model
            n_features: Number of features
            
        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
            layers.Conv1D(filters=64, kernel_size=3, activation='relu'),
            layers.MaxPooling1D(pool_size=2),
            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(64),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    def build_transformer_model(self, input_shape: Tuple, n_features: int) -> keras.Model:
        """
        Build Transformer model for time series
        
        Args:
            input_shape: Input shape for the model
            n_features: Number of features
            
        Returns:
            Compiled Keras model
        """
        # Multi-head attention layer
        class MultiHeadSelfAttention(layers.Layer):
            def __init__(self, embed_dim, num_heads=8):
                super(MultiHeadSelfAttention, self).__init__()
                self.embed_dim = embed_dim
                self.num_heads = num_heads
                self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
                self.norm = layers.LayerNormalization()
                
            def call(self, inputs):
                attn_output = self.attention(inputs, inputs)
                return self.norm(inputs + attn_output)
        
        # Input layer
        inputs = layers.Input(shape=input_shape)
        
        # Embedding layer
        x = layers.Dense(64, activation='relu')(inputs)
        x = layers.Dropout(0.1)(x)
        
        # Multi-head attention
        x = MultiHeadSelfAttention(embed_dim=64)(x)
        x = layers.Dropout(0.1)(x)
        
        # Global average pooling
        x = layers.GlobalAveragePooling1D()(x)
        
        # Dense layers
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(1, activation='linear')(x)
        
        model = keras.Model(inputs, outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray, 
                   X_val: np.ndarray, y_val: np.ndarray, 
                   epochs: int = 100, batch_size: int = 32) -> Dict:
        """
        Train the deep learning model
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Training history
        """
        # Build model based on type
        input_shape = (X_train.shape[1], X_train.shape[2])
        n_features = X_train.shape[2]
        
        if self.model_type == 'lstm':
            self.model = self.build_lstm_model(input_shape, n_features)
        elif self.model_type == 'gru':
            self.model = self.build_gru_model(input_shape, n_features)
        elif self.model_type == 'cnn_lstm':
            self.model = self.build_cnn_lstm_model(input_shape, n_features)
        elif self.model_type == 'transformer':
            self.model = self.build_transformer_model(input_shape, n_features)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model
        
        Args:
            X: Input features
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        return self.model.predict(X)
    
    def calculate_feature_importance(self, X: np.ndarray, y: np.ndarray, 
                                   feature_names: List[str]) -> Dict[str, float]:
        """
        Calculate feature importance using permutation importance
        
        Args:
            X: Input features
            y: Target values
            feature_names: List of feature names
            
        Returns:
            Dictionary with feature importance scores
        """
        from sklearn.inspection import permutation_importance
        
        # Flatten the 3D input for permutation importance
        X_flat = X.reshape(X.shape[0], -1)
        
        # Create a wrapper function for the model
        def model_predict(X_input):
            X_reshaped = X_input.reshape(X_input.shape[0], X.shape[1], X.shape[2])
            return self.model.predict(X_reshaped).flatten()
        
        # Calculate permutation importance
        perm_importance = permutation_importance(
            model_predict, X_flat, y.flatten(),
            n_repeats=10,
            random_state=42
        )
        
        # Create feature importance dictionary
        feature_importance = {}
        for i, feature_name in enumerate(feature_names):
            feature_importance[feature_name] = perm_importance.importances_mean[i]
        
        self.feature_importance = feature_importance
        return feature_importance
    
    def get_model_summary(self) -> str:
        """
        Get model summary
        
        Returns:
            Model summary string
        """
        if self.model is None:
            return "Model not built yet"
        
        return self.model.summary()
    
    def save_model(self, filepath: str):
        """
        Save the trained model
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a trained model
        
        Args:
            filepath: Path to the saved model
        """
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
