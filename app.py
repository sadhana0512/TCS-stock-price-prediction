import streamlit as st
import pandas as pd
import pickle
import os

# =====================================================
# PAGE SETTINGS
# =====================================================

st.set_page_config(
    page_title="TCS Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

# =====================================================
# FILE PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "tcs_stock_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "tcs_scaler.pkl")
DATA_PATH = os.path.join(BASE_DIR, "TCS_stock_prediction_500_rows.csv")


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    with open(SCALER_PATH, "rb") as file:
        scaler = pickle.load(file)

    return model, scaler


model, scaler = load_model()


# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    return pd.read_csv(DATA_PATH)


df = load_data()


# =====================================================
# SIMPLE PURPLE THEME
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F7F3FA;
}

h1 {
    color: #4A148C;
}

h2 {
    color: #5E2A84;
}

h3 {
    color: #6A1B9A;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #4A148C;
}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: white !important;
}

/* Button */

.stButton > button {
    background-color: #6A1B9A;
    color: white;
    border-radius: 8px;
    border: none;
    width: 100%;
    height: 45px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #4A148C;
    color: white;
}

/* Prediction box */

.prediction-box {
    background-color: white;
    border-left: 6px solid #6A1B9A;
    padding: 25px;
    border-radius: 10px;
    text-align: center;
    margin-top: 20px;
}

.prediction-title {
    color: #6A1B9A;
    font-size: 20px;
    font-weight: bold;
}

.prediction-price {
    color: #4A148C;
    font-size: 40px;
    font-weight: bold;
}

/* Info boxes */

.info-box {
    background-color: white;
    padding: 20px;
    border-radius: 10px;
    border: 1px solid #E1BEE7;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# TITLE
# =====================================================

st.title("📈 TCS Stock Price Prediction")

st.markdown(
    "### Machine Learning Based Stock Price Prediction"
)

st.write(
    "Predict the TCS closing price using historical stock data."
)


# =====================================================
# SIDEBAR INPUT
# =====================================================

with st.sidebar:

    st.header("📊 Stock Details")

    open_price = st.number_input(
        "Open Price (₹)",
        min_value=0.0,
        value=3000.0
    )

    high_price = st.number_input(
        "High Price (₹)",
        min_value=0.0,
        value=3050.0
    )

    low_price = st.number_input(
        "Low Price (₹)",
        min_value=0.0,
        value=2950.0
    )

    volume = st.number_input(
        "Volume",
        min_value=0,
        value=3000000
    )

    previous_close = st.number_input(
        "Previous Close (₹)",
        min_value=0.0,
        value=3000.0
    )

    ma_7 = st.number_input(
        "7-Day Moving Average (₹)",
        min_value=0.0,
        value=3000.0
    )

    ma_21 = st.number_input(
        "21-Day Moving Average (₹)",
        min_value=0.0,
        value=3000.0
    )


# =====================================================
# MODEL INFORMATION
# =====================================================

st.header("📊 Model Information")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Company", "TCS")

with col2:
    st.metric("Model", "Linear Regression")

with col3:
    st.metric("Features", "7")

with col4:
    st.metric("Dataset", f"{len(df)} Rows")


# =====================================================
if st.button("🔮 Predict Closing Price"):

    try:

        input_data = pd.DataFrame({
            "Open": [open_price],
            "High": [high_price],
            "Low": [low_price],
            "Volume": [volume],
            "Previous_Close": [previous_close],
            "MA_7": [ma_7],
            "MA_21": [ma_21]
        })

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]

        st.success(
            f"📈 Predicted TCS Closing Price: ₹{prediction:,.2f}"
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# =====================================================
# DATASET
# =====================================================

st.header("📁 Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True
)


# =====================================================
# ABOUT PROJECT
# =====================================================

st.header("📚 About Project")

st.markdown(
    """
    <div class="info-box">

    <h3>TCS Stock Price Prediction</h3>

    <p>
    This Machine Learning project predicts the closing price
    of TCS using historical stock market data.
    </p>

    <p>
    <b>Algorithm:</b> Linear Regression
    </p>

    <p>
    <b>Features:</b> Open, High, Low, Volume,
    Previous Close, 7-Day Moving Average and
    21-Day Moving Average.
    </p>

    <p>
    <b>Tools:</b> Python, Pandas, Scikit-Learn and Streamlit
    </p>

    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# FOOTER
# =====================================================

st.markdown(
    """
    <br>
    <hr>

    <center>
    <p style="color:#6A1B9A;">
    <b>TCS Stock Price Prediction</b><br>
    Machine Learning Project
    </p>
    </center>
    """,
    unsafe_allow_html=True
)