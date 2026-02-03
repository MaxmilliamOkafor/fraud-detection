"""
Ensemble Fraud Detection Model
Combines Random Forest, XGBoost, and Neural Network
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudNeuralNetwork(nn.Module):
    """Deep neural network for fraud detection"""
    
    def __init__(self, input_dim: int):
        super(FraudNeuralNetwork, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),
            
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)


class EnsembleFraudDetector:
    """
    Ensemble fraud detection combining three models:
    - Random Forest: Catches rule-based patterns
    - XGBoost: Detects sequential patterns  
    - Neural Network: Handles complex non-linear relationships
    """
    
    def __init__(
        self,
        rf_weight: float = 0.25,
        xgb_weight: float = 0.35,
        nn_weight: float = 0.40,
        threshold: float = 0.5
    ):
        self.rf_weight = rf_weight
        self.xgb_weight = xgb_weight
        self.nn_weight = nn_weight
        self.threshold = threshold
        
        # Initialize models
        self.rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )
        
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        
        self.nn_model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def train(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        epochs: int = 50,
        batch_size: int = 256,
        validation_split: float = 0.2
    ):
        """
        Train all three models in the ensemble
        
        Args:
            X: Training features
            y: Training labels (0=legitimate, 1=fraud)
            epochs: Training epochs for neural network
            batch_size: Batch size for neural network
            validation_split: Validation split for neural network
        """
        logger.info("Starting ensemble training...")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train Random Forest
        logger.info("Training Random Forest...")
        self.rf_model.fit(X_scaled, y)
        
        # Train XGBoost
        logger.info("Training XGBoost...")
        self.xgb_model.fit(X_scaled, y)
        
        # Train Neural Network
        logger.info("Training Neural Network...")
        input_dim = X_scaled.shape[1]
        self.nn_model = FraudNeuralNetwork(input_dim)
        
        # Split data for validation
        split_idx = int(len(X_scaled) * (1 - validation_split))
        X_train = X_scaled[:split_idx]
        y_train = y[:split_idx]
        X_val = X_scaled[split_idx:]
        y_val = y[split_idx:]
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1)
        
        # Training setup
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self.nn_model.parameters(), lr=0.001)
        
        # Training loop
        best_val_loss = float('inf')
        for epoch in range(epochs):
            self.nn_model.train()
            total_loss = 0
            
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = self.nn_model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            # Validation
            self.nn_model.eval()
            with torch.no_grad():
                val_outputs = self.nn_model(X_val_tensor)
                val_loss = criterion(val_outputs, y_val_tensor).item()
            
            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / (len(X_train_tensor) / batch_size)
                logger.info(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
        
        self.is_trained = True
        logger.info("Ensemble training complete!")
        
        # Log individual model performance
        self._log_performance(X_scaled, y)
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Predict fraud probability using ensemble
        
        Args:
            X: Features to predict on
            
        Returns:
            Tuple of (predictions, individual_scores)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Get predictions from each model
        rf_probs = self.rf_model.predict_proba(X_scaled)[:, 1]
        xgb_probs = self.xgb_model.predict_proba(X_scaled)[:, 1]
        
        # Neural network predictions
        self.nn_model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled)
            nn_probs = self.nn_model(X_tensor).numpy().flatten()
        
        # Ensemble prediction (weighted average)
        ensemble_probs = (
            self.rf_weight * rf_probs +
            self.xgb_weight * xgb_probs +
            self.nn_weight * nn_probs
        )
        
        # Binary predictions
        predictions = (ensemble_probs >= self.threshold).astype(int)
        
        # Return predictions and individual model scores
        individual_scores = {
            'random_forest': rf_probs,
            'xgboost': xgb_probs,
            'neural_network': nn_probs,
            'ensemble': ensemble_probs
        }
        
        return predictions, individual_scores
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get fraud probabilities"""
        _, scores = self.predict(X)
        return scores['ensemble']
    
    def _log_performance(self, X: np.ndarray, y: np.ndarray):
        """Log performance metrics for each model"""
        from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
        
        predictions, scores = self.predict(X)
        
        # Calculate metrics
        precision = precision_score(y, predictions)
        recall = recall_score(y, predictions)
        f1 = f1_score(y, predictions)
        auc = roc_auc_score(y, scores['ensemble'])
        
        logger.info(f"\n{'='*50}")
        logger.info("ENSEMBLE PERFORMANCE:")
        logger.info(f"Precision: {precision:.3f}")
        logger.info(f"Recall: {recall:.3f}")
        logger.info(f"F1-Score: {f1:.3f}")
        logger.info(f"AUC: {auc:.3f}")
        logger.info(f"{'='*50}\n")
    
    def save(self, path: str):
        """Save ensemble model"""
        import pickle
        
        model_data = {
            'rf_model': self.rf_model,
            'xgb_model': self.xgb_model,
            'nn_state': self.nn_model.state_dict() if self.nn_model else None,
            'scaler': self.scaler,
            'weights': {
                'rf': self.rf_weight,
                'xgb': self.xgb_weight,
                'nn': self.nn_weight
            },
            'threshold': self.threshold
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load ensemble model"""
        import pickle
        
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.rf_model = model_data['rf_model']
        self.xgb_model = model_data['xgb_model']
        self.scaler = model_data['scaler']
        self.rf_weight = model_data['weights']['rf']
        self.xgb_weight = model_data['weights']['xgb']
        self.nn_weight = model_data['weights']['nn']
        self.threshold = model_data['threshold']
        
        # Reconstruct neural network
        if model_data['nn_state']:
            input_dim = self.scaler.n_features_in_
            self.nn_model = FraudNeuralNetwork(input_dim)
            self.nn_model.load_state_dict(model_data['nn_state'])
            self.nn_model.eval()
        
        self.is_trained = True
        logger.info(f"Model loaded from {path}")


def generate_sample_transactions(n_samples: int = 1000, fraud_rate: float = 0.1):
    """Generate sample transaction data for testing"""
    np.random.seed(42)
    
    n_fraud = int(n_samples * fraud_rate)
    n_legitimate = n_samples - n_fraud
    
    # Legitimate transactions
    legitimate = {
        'amount': np.random.lognormal(4, 1, n_legitimate),
        'hour': np.random.randint(6, 22, n_legitimate),
        'day_of_week': np.random.randint(0, 7, n_legitimate),
        'merchant_category': np.random.randint(0, 20, n_legitimate),
        'transaction_velocity_1h': np.random.poisson(2, n_legitimate),
        'transaction_velocity_24h': np.random.poisson(5, n_legitimate),
        'avg_amount_30d': np.random.lognormal(4, 0.5, n_legitimate),
        'distance_from_home': np.random.exponential(10, n_legitimate)
    }
    
    # Fraudulent transactions (different patterns)
    fraud = {
        'amount': np.random.lognormal(6, 1.5, n_fraud),  # Larger amounts
        'hour': np.random.choice([0, 1, 2, 3, 23], n_fraud),  # Late night
        'day_of_week': np.random.randint(0, 7, n_fraud),
        'merchant_category': np.random.randint(0, 20, n_fraud),
        'transaction_velocity_1h': np.random.poisson(8, n_fraud),  # High velocity
        'transaction_velocity_24h': np.random.poisson(20, n_fraud),
        'avg_amount_30d': np.random.lognormal(3, 0.5, n_fraud),
        'distance_from_home': np.random.exponential(100, n_fraud)  # Far from home
    }
    
    # Combine
    X = np.vstack([
        np.column_stack([legitimate[k] for k in legitimate.keys()]),
        np.column_stack([fraud[k] for k in fraud.keys()])
    ])
    
    y = np.concatenate([np.zeros(n_legitimate), np.ones(n_fraud)])
    
    # Shuffle
    idx = np.random.permutation(len(y))
    X, y = X[idx], y[idx]
    
    return X, y


if __name__ == "__main__":
    print("=== Fraud Detection Ensemble Demo ===\n")
    
    # Generate training data
    print("Generating training data...")
    X_train, y_train = generate_sample_transactions(10000, fraud_rate=0.1)
    
    # Train ensemble
    detector = EnsembleFraudDetector()
    detector.train(X_train, y_train, epochs=30)
    
    # Generate test data
    print("\nGenerating test data...")
    X_test, y_test = generate_sample_transactions(1000, fraud_rate=0.1)
    
    # Predict
    print("\nMaking predictions...")
    predictions, scores = detector.predict(X_test)
    
    # Show results
    print(f"\nTest Results:")
    print(f"Total transactions: {len(y_test)}")
    print(f"Actual fraud: {y_test.sum()}")
    print(f"Detected fraud: {predictions.sum()}")
    print(f"True positives: {((predictions == 1) & (y_test == 1)).sum()}")
    print(f"False positives: {((predictions == 1) & (y_test == 0)).sum()}")
    
    # Save model
    detector.save('/home/claude/projects/fraud-detection/models/ensemble_model.pkl')
    print("\nModel saved!")
