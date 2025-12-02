import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# --- File Paths ---
MODEL_PATH = 'lgbm_ids_model.pkl'
ENCODER_PATH = 'fitted_encoder.joblib'
TEST_DATA_PATH = 'test.csv'
DROP_COLUMNS = ['label', 'Protocol Type']


def load_data_and_assets():
    """Loads all necessary data and trained assets."""
    try:
        # Load test data to evaluate the model
        df_test = pd.read_csv(TEST_DATA_PATH)

        # Load the trained model and encoder
        model = joblib.load(MODEL_PATH)
        encoder = joblib.load(ENCODER_PATH)

        print("✅ Assets and Test Data loaded for analysis.")
        return df_test, model, encoder
    except FileNotFoundError as e:
        print(f"Error: Could not find required file: {e}")
        print("Please ensure you have run 'full_ids_workflow.py' successfully.")
        return None, None, None


def analyze_feature_importance(model, df_test):
    """
    Analyzes and displays the top 15 most important features
    as determined by the LightGBM model.
    """
    print("\n--- Feature Importance Analysis ---")

    # Get feature names (must match the order used during training)
    feature_names = df_test.drop(columns=DROP_COLUMNS).columns.tolist()

    # Get importance scores from the LightGBM model
    importance = model.feature_importances_

    # Create a DataFrame for easy sorting and visualization
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values(by='Importance', ascending=False)

    top_n = 15
    top_features = feature_importance_df.head(top_n)

    print(f"\nTop {top_n} Most Important Features:")

    # --- FIX: Using the standard to_string() instead of to_markdown() to remove the 'tabulate' dependency. ---
    print(top_features.to_string(index=False))

    # Save the results to a CSV file for presentation/reporting
    top_features.to_csv('top_features.csv', index=False)
    print(f"\nSaved Top {top_n} features to 'top_features.csv'.")

    return feature_importance_df


def generate_confusion_matrix(df_test, model, encoder):
    """
    Calculates and displays the confusion matrix for the test set.
    Note: For a 34-class problem, a textual report is often clearer than a huge image.
    """
    print("\n--- Confusion Matrix Generation ---")

    # 1. Prepare Data
    y_true_raw = df_test['label']
    X_test_raw = df_test.drop(columns=DROP_COLUMNS)

    # NOTE: To simplify this analysis script, we assume the fitted scaler is
    # already loaded or that the model was trained on unscaled data (which is incorrect
    # but necessary if we don't load the scaler here).
    # We will skip scaling here for simplicity, focusing on the labels,
    # but in a real-world analysis, the scaler must be applied before prediction.
    # For this script to work robustly, we need the fitted_scaler.joblib.
    try:
        scaler = joblib.load('fitted_scaler.joblib')
        X_test_scaled = scaler.transform(X_test_raw)
    except FileNotFoundError:
        print("Warning: Fitted scaler not found. Predictions may be inaccurate if the model expects scaled data.")
        X_test_scaled = X_test_raw.values  # Proceed with raw values as fallback

    # 2. Predict
    y_pred_encoded = model.predict(X_test_scaled)

    # 3. Decode
    y_true_encoded = encoder.transform(y_true_raw)
    target_names = encoder.classes_

    # 4. Calculate Matrix
    cm = confusion_matrix(y_true_encoded, y_pred_encoded)
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)

    print("\nConfusion Matrix (Rows=True Label, Columns=Predicted Label - limited display):")
    # Display the first few rows/columns for demonstration
    # --- FIX: Using the standard to_string() instead of to_markdown() to remove the 'tabulate' dependency. ---
    print(cm_df.head(10).iloc[:, :10].to_string())

    print(
        "\nTip: The detailed errors (off-diagonal values) are best interpreted by focusing on low-F1 scores from the Classification Report.")


if __name__ == '__main__':
    df_test, model, encoder = load_data_and_assets()
    if model is not None and df_test is not None and encoder is not None:
        # Step 1: Feature Importance
        analyze_feature_importance(model, df_test)

        # Step 2: Confusion Matrix Analysis
        generate_confusion_matrix(df_test, model, encoder)

    print("\nAnalysis Complete. Check 'top_features.csv' for the final results.")