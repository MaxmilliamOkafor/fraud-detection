#!/usr/bin/env python3
"""Demo: Fraud Detection Ensemble"""

from src.ensemble_model import EnsembleFraudDetector, generate_sample_transactions

print("=" * 60)
print("FRAUD DETECTION ENSEMBLE - DEMO")
print("=" * 60)

# Generate data
print("
1. Generating sample transactions...")
X_train, y_train = generate_sample_transactions(5000, fraud_rate=0.1)
print(f"   Training set: {len(X_train)} transactions ({y_train.sum()} fraudulent)")

# Train model
print("
2. Training ensemble model...")
detector = EnsembleFraudDetector()
detector.train(X_train, y_train, epochs=20)

# Test
print("
3. Testing on new transactions...")
X_test, y_test = generate_sample_transactions(500, fraud_rate=0.1)
predictions, scores = detector.predict(X_test)

# Results
print("
4. Results:")
print(f"   Total test transactions: {len(y_test)}")
print(f"   Actual fraud: {y_test.sum()}")
print(f"   Detected fraud: {predictions.sum()}")
print(f"   True positives: {((predictions == 1) & (y_test == 1)).sum()}")
print(f"   False positives: {((predictions == 1) & (y_test == 0)).sum()}")

from sklearn.metrics import precision_score, recall_score, f1_score
print(f"
   Precision: {precision_score(y_test, predictions):.3f}")
print(f"   Recall: {recall_score(y_test, predictions):.3f}")
print(f"   F1-Score: {f1_score(y_test, predictions):.3f}")

print("
✅ Demo complete!")
