import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

st.title("AI Based Network Anomaly Detection Platform")

st.write("Upload Network Traffic Dataset (CSV)")

file = st.file_uploader("Upload Dataset", type=["csv"])

if file is not None:
    data = pd.read_csv(file)

    st.subheader("Dataset Preview")
    st.write(data.head())

    # numeric columns select
    numeric_data = data.select_dtypes(include=['int64','float64'])

    model = IsolationForest(contamination=0.05)
    data['anomaly'] = model.fit_predict(numeric_data)

    st.subheader("Anomaly Detection Result")
    st.write(data)

    anomalies = data[data['anomaly'] == -1]

    st.subheader("Detected Anomalies")
    st.write(anomalies)

    fig, ax = plt.subplots()
    ax.scatter(range(len(data)), data.iloc[:,0], c=data['anomaly'])
    st.pyplot(fig)
