import pandas as pd
import numpy as np
import joblib
import time

# === FILE PATHS ===
MODEL_PATH = 'lgbm_ids_model.pkl'
SCALER_PATH = 'fitted_scaler.joblib'
ENCODER_PATH = 'fitted_encoder.joblib'
FEATURE_ORDER_PATH = 'feature_order.joblib'  # NEW & CRITICAL

# === LOAD DEPLOYMENT ASSETS ===
def load_deployment_assets():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        encoder = joblib.load(ENCODER_PATH)
        feature_order = joblib.load(FEATURE_ORDER_PATH)

        print("✅ Deployment assets loaded successfully: Model, Scaler, Encoder, Feature Order.")
        return model, scaler, encoder, feature_order
    except FileNotFoundError as e:
        print(f"❌ ERROR: Missing deployment asset -> {e}")
        return None, None, None, None

# === GENERATE FLOW DATA ===
def generate_flow_data(scenario, src_ip, dst_ip, feature_order):
    """Generate one complete feature row using the exact same features the model was trained with."""

    # Initialize all features to zero
    data = {feature: 0.0 for feature in feature_order}

    # --- Scenario: DDoS Attack ---
    if scenario == 'ddos':
        data['Rate'] = np.random.uniform(3000, 5500)
        data['flow_duration'] = np.random.uniform(0.01, 0.1)
        data['syn_count'] = np.random.randint(400, 700)
        data['ack_count'] = np.random.randint(50, 150)
        data['syn_flag_number'] = 1.0
        data['TCP'] = 1.0
        data['Tot size'] = np.random.uniform(80000, 150000)
        data['IAT'] = np.random.uniform(0.00005, 0.0001)

    # --- Scenario: Probe/Nmap Scanning ---
    elif scenario == 'probe':
        data['Rate'] = np.random.uniform(10, 50)
        data['flow_duration'] = np.random.uniform(5, 15)
        data['ICMP'] = 1.0
        data['UDP'] = 1.0
        data['Number'] = np.random.randint(5, 100)
        data['Min'] = np.random.uniform(40, 90)
        data['Max'] = np.random.uniform(100, 200)
        data['IAT'] = np.random.uniform(0.01, 0.3)

    # --- Scenario: Benign Traffic ---
    elif scenario == 'benign':
        data['Rate'] = np.random.uniform(100, 500)
        data['flow_duration'] = np.random.uniform(10, 60)
        data['HTTPS'] = 1.0
        data['DNS'] = 1.0
        data['TCP'] = 1.0
        data['ack_flag_number'] = 1.0
        data['IAT'] = np.random.uniform(0.05, 0.5)
        data['Tot size'] = np.random.uniform(50000, 500000)

    # Make a DataFrame in the correct order (CRITICAL)
    df = pd.DataFrame([data], columns=feature_order).fillna(0.0)

    print(f"\n📌 Scenario Generated: {scenario.upper()} Traffic")
    print(f"→ Rate={data['Rate']:.1f}, Duration={data['flow_duration']:.2f}s, SYN={data.get('syn_count', 0)}")

    return df

# === DETECTION SIMULATION ===
def run_detection_simulation(model, scaler, encoder, feature_order):
    print("\n=== 🚨 LIVE IDS SIMULATION MODE 🚨 ===")
    print("Simulate flows and detect attacks in real-time!\n")

    while True:
        scenario = input("\nEnter a scenario (ddos / probe / benign / exit): ").lower()
        if scenario == 'exit':
            break
        if scenario not in ['ddos', 'probe', 'benign']:
            print("⚠ Invalid option. Try again.")
            continue

        src_ip = input("Source IP: ")
        dst_ip = input("Destination IP: ")

        # 1. Generate data
        X_input = generate_flow_data(scenario, src_ip, dst_ip, feature_order)

        # 2. Scale safely
        try:
            X_scaled = scaler.transform(X_input)
        except Exception as e:
            print("❌ SCALING ERROR! Feature mismatch. Check training feature order.")
            print("Details:", e)
            return

        # 3. Predict
        start = time.time()
        prediction = model.predict(X_scaled)
        end = time.time()

        # 4. Decode
        label = encoder.inverse_transform(prediction)[0]
        detection_ms = (end - start) * 1000

        print("\n🧠 IDS CLASSIFICATION RESULT")
        print("--------------------------------------")
        print(f"🔗 Flow: {src_ip} → {dst_ip}")
        print(f"📌 Prediction: {label}")
        print(f"⚡ Detection Time: {detection_ms:.2f} ms")

        if "Benign" in label:
            print("🟢 Status: Normal Traffic")
        else:
            print("🔴 Status: 🚨 ATTACK DETECTED!")

        print("--------------------------------------")

# === MAIN ENTRY POINT ===
if __name__ == '__main__':
    model, scaler, encoder, feature_order = load_deployment_assets()
    if model and scaler and encoder and feature_order:
        run_detection_simulation(model, scaler, encoder, feature_order)
    else:
        print("❗ Simulation aborted (missing files).")
