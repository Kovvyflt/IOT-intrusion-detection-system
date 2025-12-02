import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedShuffleSplit # Kept as a reference for complex splitting
import joblib
import lightgbm as lgb
import os

# ----------------------------------------------------------------------
# --- STEP 1: LOAD ALL DATASETS ---
# ----------------------------------------------------------------------
print("--- Step 1: Loading Training and Test Datasets ---")

try:
    df_train = pd.read_csv('train.csv')
    df_test = pd.read_csv('test.csv')
    print(f"Successfully loaded data. Train shape: {df_train.shape}, Test shape: {df_test.shape}")
except FileNotFoundError as e:
    print(f"Error: Required file not found. Ensure 'train.csv' and 'test.csv' are present. ({e})")
    exit()

# ----------------------------------------------------------------------
# --- STEP 2: FIT PREPROCESSORS (ENCODER AND SCALER) ---
# We fit the transformers ONLY on the training data to prevent data leakage.
# ----------------------------------------------------------------------
print("\n--- Step 2: Initializing and Fitting Preprocessors ---")

# Features to drop before scaling/training
DROP_COLUMNS = ['label', 'Protocol Type']

# 2.1 Fit Label Encoder (le_eval) on the training labels
le_eval = LabelEncoder()
le_eval.fit(df_train['label'])
print(f"Label Encoder fitted across {len(le_eval.classes_)} unique classes.")

# 2.2 Fit Standard Scaler (scaler) on the training features
X_train_features = df_train.drop(columns=DROP_COLUMNS)
scaler = StandardScaler()
scaler.fit(X_train_features)
print("StandardScaler fitted to training features.")

# --- CRITICAL ADDITION: SAVE FITTED PREPROCESSORS ---
print("Saving fitted preprocessors for deployment...")
joblib.dump(scaler, 'fitted_scaler.joblib')
joblib.dump(le_eval, 'fitted_encoder.joblib')
print("Preprocessors saved to disk.")
# ------------------------------------------------------

# Clean up temporary DataFrame
del X_train_features

# ----------------------------------------------------------------------
# --- STEP 3: PREPARE TRAINING DATA (CLEANING, ENCODING, SCALING) ---
# ----------------------------------------------------------------------
print("\n--- Step 3: Preparing Training Data for Model Fit ---")

# 3.1 Define X_train (Features) and y_train (Target)
X_train_raw = df_train.drop(columns=DROP_COLUMNS)
y_train_original = df_train['label']

# --- SAVE TRAINING FEATURE ORDER (CRITICAL FOR DEPLOYMENT) ---
feature_order = list(X_train_raw.columns)
joblib.dump(feature_order, "feature_order.joblib")
print(f"🔐 Saved feature order ({len(feature_order)} features).")

# 3.2 Scale Features
X_train_scaled = scaler.transform(X_train_raw)
print(f"Training features scaled. Shape: {X_train_scaled.shape}")

# 3.3 Encode Target Label
y_train_encoded = le_eval.transform(y_train_original)
print(f"Training labels encoded. Shape: {y_train_encoded.shape}")

# Clean up large training DataFrames to save memory
del df_train
del X_train_raw

# ----------------------------------------------------------------------
# --- STEP 4: LIGHTGBM MODEL TRAINING ---
# Using 'class_weight="balanced"' to handle the known class imbalance.
# ----------------------------------------------------------------------
print("\n--- Step 4: Starting LightGBM Training ---")

# Initialize LightGBM Classifier (using parameters from your Step 6 logic)
lgb_clf = lgb.LGBMClassifier(
    objective='multiclass',
    num_class=len(le_eval.classes_), # Should be 34 unique attack types
    metric='multi_logloss',
    n_estimators=500,
    learning_rate=0.08,
    n_jobs=-1,
    random_state=42,
    class_weight='balanced'
)

print(f"Training LightGBM on {len(y_train_encoded)} records...")
# EXECUTE THE TRAINING:
lgb_clf.fit(X_train_scaled, y_train_encoded)

print("✅ LightGBM Model Training Complete!")

# Save the model for future use/deployment
joblib.dump(lgb_clf, 'lgbm_ids_model.pkl')
print("Model saved to 'lgbm_ids_model.pkl'.")


# ----------------------------------------------------------------------
# --- STEP 5: PREPARE TEST DATA & EVALUATE ---
# ----------------------------------------------------------------------
print("\n--- Step 5: Preparing Test Data and Evaluating Model ---")

# 5.1 Define X_test (Features) and y_test (Target)
X_test_raw = df_test.drop(columns=DROP_COLUMNS)
y_test_original = df_test['label']

# 5.2 Scale Features (CRITICAL: Use the fitted 'scaler.transform')
X_test_scaled = scaler.transform(X_test_raw)

# 5.3 Encode Actual Test Labels (using the fitted 'le_eval.transform')
y_test_encoded = le_eval.transform(y_test_original)
target_names = le_eval.classes_

# Clean up Test DataFrames
del df_test
del X_test_raw

# 5.4 Make Predictions
y_pred_encoded = lgb_clf.predict(X_test_scaled)
print("Predictions made on test set.")

# 5.5 Print the Classification Report
print("\n--- Model Generalization Report (Cross-Platform IDS) ---")
print("Evaluation Metrics (Macro F1-Score is key due to Imbalance):")
print(classification_report(y_test_encoded, y_pred_encoded, target_names=target_names, zero_division=0))