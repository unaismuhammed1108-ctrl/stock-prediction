import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page config for a modern look
st.set_page_config(
    page_title="Stock Prediction Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI enhancements
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
        color: #212529;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-size: 18px;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: scale(1.05);
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-top: 20px;
        font-size: 24px;
        font-weight: bold;
        color: white;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .up-trend {
        background: linear-gradient(135deg, #2ecc71, #27ae60);
    }
    .down-trend {
        background: linear-gradient(135deg, #e74c3c, #c0392b);
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.title("📈 AI Stock Trend Predictor")
st.markdown("### Powered by Ensemble Learning (Random Forest)")
st.write("Predict whether the stock market will close higher or lower tomorrow based on current financial metrics.")

# Sidebar for User Input
st.sidebar.header("Input Market Features")
st.sidebar.write("Adjust the sliders to simulate market conditions:")

def user_input_features():
    # 'Open', 'High', 'Low', 'Close', 'Volume', 'MA_10', 'MA_50', 'Daily_Return', 'Volatility'
    open_price = st.sidebar.slider("Open Price ($)", 100.0, 300.0, 150.0)
    high_price = st.sidebar.slider("High Price ($)", 100.0, 300.0, 155.0)
    low_price = st.sidebar.slider("Low Price ($)", 100.0, 300.0, 148.0)
    close_price = st.sidebar.slider("Close Price ($)", 100.0, 300.0, 152.0)
    volume = st.sidebar.slider("Volume (Millions)", 10.0, 200.0, 50.0) * 1e6
    ma_10 = st.sidebar.slider("10-Day Moving Average", 100.0, 300.0, 150.0)
    ma_50 = st.sidebar.slider("50-Day Moving Average", 100.0, 300.0, 145.0)
    daily_return = st.sidebar.slider("Daily Return (%)", -5.0, 5.0, 0.5) / 100.0
    volatility = st.sidebar.slider("Volatility (10-Day Std Dev)", 0.0, 0.05, 0.01)
    
    data = {
        'Open': open_price,
        'High': high_price,
        'Low': low_price,
        'Close': close_price,
        'Volume': volume,
        'MA_10': ma_10,
        'MA_50': ma_50,
        'Daily_Return': daily_return,
        'Volatility': volatility
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# Display User Input
st.subheader("Simulated Market Data")
st.dataframe(input_df, hide_index=True)

# Load Model & Scaler
@st.cache_resource
def load_models():
    try:
        model = joblib.load('random_forest_stock_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except Exception as e:
        st.error(f"Error loading models: {e}. Please ensure the model files exist.")
        return None, None

model, scaler = load_models()

# Predict Action
if st.button("🔮 Predict Market Trend"):
    if model and scaler:
        # Scale input
        scaled_input = scaler.transform(input_df)
        
        # Make Prediction
        prediction = model.predict(scaled_input)[0]
        probability = model.predict_proba(scaled_input)[0]
        
        # Display Result
        st.subheader("Prediction Result:")
        if prediction == 1:
            st.markdown(f'<div class="prediction-box up-trend">📈 Market will go UP tomorrow! (Confidence: {probability[1]*100:.1f}%)</div>', unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown(f'<div class="prediction-box down-trend">📉 Market will go DOWN tomorrow! (Confidence: {probability[0]*100:.1f}%)</div>', unsafe_allow_html=True)
    else:
        st.warning("Models are not loaded correctly. Please check the backend.")

st.markdown("---")
st.markdown("**Disclaimer:** *This app is for educational purposes only. Do not use this tool for real financial trading decisions.*")
