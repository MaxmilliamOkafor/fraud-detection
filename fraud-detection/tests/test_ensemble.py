import pytest
import numpy as np
from src.ensemble_model import EnsembleFraudDetector, generate_sample_transactions

def test_model_training():
    X, y = generate_sample_transactions(100)
    detector = EnsembleFraudDetector()
    detector.train(X, y, epochs=5)
    assert detector.is_trained == True

def test_prediction():
    X_train, y_train = generate_sample_transactions(100)
    detector = EnsembleFraudDetector()
    detector.train(X_train, y_train, epochs=5)
    
    X_test, y_test = generate_sample_transactions(20)
    predictions, scores = detector.predict(X_test)
    
    assert len(predictions) == 20
    assert 'ensemble' in scores
