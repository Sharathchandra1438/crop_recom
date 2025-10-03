import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Crop Recommendation System",
    layout="wide"
)

# Load the trained model
@st.cache_resource
def load_model():
    try:
        with open('crop_recommendation_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error("Model file not found! Please ensure 'crop_recommendation_model.pkl' is in the same directory.")
        return None

# Custom CSS for clean informational design
st.markdown("""
    <style>
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        color: #2C3E50;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 3rem;
        line-height: 1.6;
    }
    .info-card {
        background-color: #E8F4F8;
        padding: 2rem;
        border-radius: 8px;
        border-left: 5px solid #3498DB;
        margin-bottom: 2rem;
    }
    .info-card h3 {
        margin: 0 0 1rem 0;
        font-size: 1.5rem;
        color: #2C3E50;
    }
    .info-card p {
        margin: 0;
        font-size: 1rem;
        line-height: 1.6;
        color: #555;
    }
    .section-title {
        font-size: 1.8rem;
        font-weight: 600;
        color: #2C3E50;
        margin: 2.5rem 0 1.5rem 0;
        padding-bottom: 0.8rem;
        border-bottom: 3px solid #27AE60;
    }
    .parameter-info {
        background-color: #F8F9FA;
        padding: 1.5rem;
        border-radius: 8px;
        margin-bottom: 2rem;
        border-left: 4px solid #95A5A6;
    }
    .parameter-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #34495E;
        margin-bottom: 0.5rem;
    }
    .parameter-desc {
        font-size: 0.95rem;
        color: #666;
        line-height: 1.5;
    }
    .result-container {
        background-color: #D5F4E6;
        padding: 3rem;
        border-radius: 8px;
        margin-top: 3rem;
        border: 2px solid #27AE60;
    }
    .result-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #27AE60;
        text-align: center;
        margin-bottom: 1rem;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .result-description {
        font-size: 1.1rem;
        color: #2C3E50;
        text-align: center;
        line-height: 1.6;
    }
    .confidence-badge {
        background-color: #FFF3CD;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin-top: 1.5rem;
        border: 2px solid #FFC107;
    }
    .confidence-text {
        font-size: 1.3rem;
        font-weight: 600;
        color: #856404;
    }
    .stats-box {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 8px;
        border: 2px solid #E0E0E0;
        text-align: center;
    }
    .stats-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2C3E50;
    }
    .stats-label {
        font-size: 0.9rem;
        color: #666;
        margin-top: 0.3rem;
    }
    </style>
""", unsafe_allow_html=True)

# Header Section
st.markdown('<div class="main-title">Crop Recommendation System</div>', unsafe_allow_html=True)
st.markdown('''<div class="subtitle">
Advanced ML-powered agricultural decision support system for optimal crop selection.<br>
Analyze soil nutrients and environmental conditions to receive data-driven crop recommendations.
</div>''', unsafe_allow_html=True)

# Information Card
st.markdown("""
    <div class="info-card">
        <h3>How It Works</h3>
        <p>
        This system uses a Random Forest machine learning model trained on thousands of agricultural data points. 
        By analyzing seven key parameters - soil nutrients (NPK), climate conditions (temperature, humidity, rainfall), 
        and soil pH - the model predicts the most suitable crop for your specific conditions with high accuracy.
        </p>
    </div>
""", unsafe_allow_html=True)

# Load model
model = load_model()

# Main Input Section
st.markdown('<div class="section-title">Soil Nutrient Analysis</div>', unsafe_allow_html=True)

st.markdown("""
    <div class="parameter-info">
        <div class="parameter-title">Macronutrients (NPK)</div>
        <div class="parameter-desc">
        Nitrogen (N), Phosphorus (P), and Potassium (K) are essential macronutrients that directly impact crop growth, 
        yield, and quality. These values represent the nutrient content in your soil measured in kg per hectare.
        </div>
    </div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    nitrogen = st.slider(
        "Nitrogen (N)",
        min_value=0,
        max_value=140,
        value=50,
        help="Ratio of Nitrogen content in soil"
    )
    st.caption("Range: 0-140 kg/ha")

with col2:
    phosphorus = st.slider(
        "Phosphorus (P)",
        min_value=5,
        max_value=145,
        value=50,
        help="Ratio of Phosphorus content in soil"
    )
    st.caption("Range: 5-145 kg/ha")

with col3:
    potassium = st.slider(
        "Potassium (K)",
        min_value=5,
        max_value=205,
        value=50,
        help="Ratio of Potassium content in soil"
    )
    st.caption("Range: 5-205 kg/ha")

# Climate Section
st.markdown('<div class="section-title">Environmental Parameters</div>', unsafe_allow_html=True)

st.markdown("""
    <div class="parameter-info">
        <div class="parameter-title">Climate & Soil Conditions</div>
        <div class="parameter-desc">
        Temperature, humidity, and rainfall patterns significantly influence crop success. Soil pH affects nutrient 
        availability and microbial activity. These parameters help determine which crops will thrive in your location.
        </div>
    </div>
""", unsafe_allow_html=True)

col4, col5 = st.columns(2)

with col4:
    temperature = st.slider(
        "Temperature",
        min_value=8.0,
        max_value=44.0,
        value=25.0,
        step=0.5,
        help="Average temperature in Celsius"
    )
    st.caption("Range: 8-44°C")
    
    humidity = st.slider(
        "Humidity",
        min_value=14.0,
        max_value=100.0,
        value=70.0,
        step=1.0,
        help="Relative humidity percentage"
    )
    st.caption("Range: 14-100%")

with col5:
    ph = st.slider(
        "pH Value",
        min_value=3.5,
        max_value=9.9,
        value=6.5,
        step=0.1,
        help="pH level of the soil"
    )
    st.caption("Range: 3.5-9.9")
    
    rainfall = st.slider(
        "Rainfall",
        min_value=20.0,
        max_value=300.0,
        value=100.0,
        step=5.0,
        help="Annual rainfall in mm"
    )
    st.caption("Range: 20-300 mm")

# Summary Statistics
st.markdown('<div class="section-title">Current Input Summary</div>', unsafe_allow_html=True)

col_s1, col_s2, col_s3, col_s4 = st.columns(4)

with col_s1:
    st.markdown(f"""
        <div class="stats-box">
            <div class="stats-value">{nitrogen}</div>
            <div class="stats-label">Nitrogen (kg/ha)</div>
        </div>
    """, unsafe_allow_html=True)

with col_s2:
    st.markdown(f"""
        <div class="stats-box">
            <div class="stats-value">{temperature}°C</div>
            <div class="stats-label">Temperature</div>
        </div>
    """, unsafe_allow_html=True)

with col_s3:
    st.markdown(f"""
        <div class="stats-box">
            <div class="stats-value">{humidity}%</div>
            <div class="stats-label">Humidity</div>
        </div>
    """, unsafe_allow_html=True)

with col_s4:
    st.markdown(f"""
        <div class="stats-box">
            <div class="stats-value">{ph}</div>
            <div class="stats-label">pH Level</div>
        </div>
    """, unsafe_allow_html=True)

# Prediction Button
st.markdown("<br>", unsafe_allow_html=True)
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_button = st.button("Analyze & Get Recommendation", type="primary", use_container_width=True)

# Prediction Section
if predict_button:
    if model is not None:
        # Prepare input data
        input_data = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]])
        
        # Make prediction
        prediction = model.predict(input_data)
        predicted_crop = prediction[0]
        
        # Display result
        st.markdown(f"""
            <div class="result-container">
                <div class="result-title">{predicted_crop}</div>
                <div class="result-description">
                    Based on comprehensive analysis of your soil nutrients (N: {nitrogen}, P: {phosphorus}, K: {potassium}),
                    climate conditions (Temperature: {temperature}°C, Humidity: {humidity}%, Rainfall: {rainfall}mm),
                    and soil pH ({ph}), our model recommends <strong>{predicted_crop}</strong> as the optimal crop 
                    for cultivation in your field.
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Confidence Score
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(input_data)
            confidence = np.max(proba) * 100
            st.markdown(f"""
                <div class="confidence-badge">
                    <div class="confidence-text">Model Confidence: {confidence:.2f}%</div>
                </div>
            """, unsafe_allow_html=True)
        
        # Additional Information
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("""
        **Next Steps:**
        - Consult with local agricultural experts to validate this recommendation
        - Consider seasonal variations and market demand
        - Ensure you have proper irrigation and farming infrastructure
        - Check seed availability and quality standards
        """)
    else:
        st.error("Model not loaded. Please check the model file.")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.caption("""
**Disclaimer:** This system provides recommendations based on machine learning predictions trained on historical agricultural data. 
Always consult with agricultural experts, consider local conditions, and follow best farming practices before making cultivation decisions.
""")