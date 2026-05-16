import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --- Page Config ---
st.set_page_config(page_title="Signal Anomaly Detector", layout="wide", page_icon="🚨")

st.title("🚨 Real-Time Signal Anomaly Detector")
st.markdown("Isolate abnormal spikes in server load or network traffic using Statistical Z-Scores.")

# --- Sidebar Controls ---
st.sidebar.header("📡 Signal Generation")
n_points = st.sidebar.slider("Data Points (Time)", 500, 2000, 1000)
noise_level = st.sidebar.slider("Background Noise", 0.1, 1.0, 0.3)
spike_chance = st.sidebar.slider("Anomaly Injection Probability (%)", 0.0, 3.0, 1.0) / 100

st.sidebar.markdown("---")
st.sidebar.header("🕵️‍♂️ Detection Algorithm")
window = st.sidebar.slider("Rolling Window Size", 5, 50, 20, help="How many past points to look at for the baseline.")
threshold = st.sidebar.slider("Detection Threshold (Z-Score)", 1.0, 5.0, 3.0, help="Higher number = stricter detection. 3.0 is industry standard.")

# --- Generate the Fake Data ---
time = np.arange(n_points)
# Base signal (a sine wave) + random background noise
base_signal = np.sin(time / 15) + np.random.normal(0, noise_level, n_points)

# Inject massive random anomalies
anomalies_injected = np.random.rand(n_points) < spike_chance
# If an anomaly hits, drastically increase or decrease the signal
base_signal[anomalies_injected] += np.random.choice([4, -4], size=np.sum(anomalies_injected))

df = pd.DataFrame({"Time": time, "Signal": base_signal})

# --- The Anomaly Detection Math (Rolling Z-Score) ---
# 1. Calculate the moving average
df['Rolling_Mean'] = df['Signal'].rolling(window=window).mean()
# 2. Calculate the moving standard deviation
df['Rolling_Std'] = df['Signal'].rolling(window=window).std()
# 3. Calculate Z-Score: How far is the current point from the mean, measured in standard deviations?
df['Z_Score'] = np.abs((df['Signal'] - df['Rolling_Mean']) / df['Rolling_Std'])
# 4. Flag it if it crosses the threshold
df['Is_Anomaly'] = df['Z_Score'] > threshold

# --- Visualization ---
fig = go.Figure()

# Plot the main signal
fig.add_trace(go.Scatter(
    x=df['Time'], y=df['Signal'], 
    mode='lines', name='Network Traffic', 
    line=dict(color='#00ffcc', width=1.5)
))

# Isolate the anomalies and plot them as big red dots
detected = df[df['Is_Anomaly']]
fig.add_trace(go.Scatter(
    x=detected['Time'], y=detected['Signal'], 
    mode='markers', name='🚨 DETECTED ANOMALY', 
    marker=dict(color='#ff0044', size=10, symbol='x')
))

fig.update_layout(
    title="Live Server Load Monitoring",
    xaxis_title="Time",
    yaxis_title="Signal Strength",
    template="plotly_dark",
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)

# Metrics
st.metric("Total Anomalies Detected", len(detected))
