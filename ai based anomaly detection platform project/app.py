import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

st.title("AI Based Network Anomaly Detection Platform")

st.write("Upload Network Traffic Dataset (CSV)")

file = st.file_uploader("Upload Dataset")

if file:
    data = pd.read_csv(file)

    st.subheader("Dataset Preview")
    st.write(data.head())

    model = IsolationForest(contamination=0.05)
    model.fit(data)

    data["Anomaly"] = model.predict(data)

    st.subheader("Detection Result")
    st.write(data)

    fig, ax = plt.subplots()
    ax.scatter(data.iloc[:,0], data.iloc[:,1], c=data["Anomaly"])
    st.pyplot(fig)