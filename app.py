import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from app.utils import detect_anomalies, compute_replacement_recommendations, load_data_preview

st.set_page_config(page_title="AquaPulse MVP", layout="wide")
st.title("💧 AquaPulse — MVP: Water Loss Detection & Meter Replacement")
st.markdown("Upload a monthly billing CSV (CustomerID, Zone, Month, MonthlyConsumption, BilledConsumption).")

uploaded = st.file_uploader("Upload CSV", type=["csv"])
sample = st.button("Use sample dataset (synthetic)")

if sample and not uploaded:
    df = load_data_preview()
elif uploaded:
    df = pd.read_csv(uploaded)
else:
    st.info('Upload a CSV or click "Use sample dataset (synthetic)" to load the included dataset.')
    st.stop()

st.subheader('Data preview (first 10 rows)')
st.dataframe(df.head(10))

st.sidebar.header("Detection & Filters")
contamination = st.sidebar.slider("IsolationForest contamination (for anomaly detection)", 0.01, 0.2, 0.05)
run = st.sidebar.button("Run detection")

if run:
    det_df, zone_nrw = detect_anomalies(df, contamination=contamination)
    st.subheader("Anomaly Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Total anomalies detected:", int((det_df['AnomalyFlag']==-1).sum()))
        st.dataframe(det_df[det_df['AnomalyFlag']==-1].head(10))
    with col2:
        st.write("Zone-level NRW (approx.)")
        st.dataframe(zone_nrw)

    st.subheader("Meter Replacement Recommendations (top 20)")
    replacements = compute_replacement_recommendations(det_df)
    st.dataframe(replacements.head(20))

    st.subheader("Customer Inspection")
    customer = st.selectbox("Select customer to plot", det_df['CustomerID'].unique())
    c_df = det_df[det_df['CustomerID']==customer].sort_values('Month')
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(c_df['Month'], c_df['MonthlyConsumption'], marker='o', label='Consumption')
    ax.plot(c_df['Month'], c_df['BilledConsumption'], marker='x', label='Billed')
    ax.scatter(c_df[c_df['AnomalyFlag']==-1]['Month'], c_df[c_df['AnomalyFlag']==-1]['MonthlyConsumption'], color='red', label='Anomaly')
    ax.set_xticklabels(c_df['Month'], rotation=45)
    ax.set_ylabel('m3')
    ax.legend()
    st.pyplot(fig)
