import streamlit as st
import numpy as np
import pickle

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("🎃 Pumpkin Seed Classification App")

st.write("Enter seed features to predict the pumpkin type")

# Input fields
area = st.number_input("Area", value=0.0)
perimeter = st.number_input("Perimeter", value=0.0)
major_axis = st.number_input("Major Axis Length", value=0.0)
minor_axis = st.number_input("Minor Axis Length", value=0.0)
eccentricity = st.number_input("Eccentricity", value=0.0)
convex_area = st.number_input("Convex Area", value=0.0)
extent = st.number_input("Extent", value=0.0)

# Prediction
if st.button("Predict"):
    input_data = np.array([[area, perimeter, major_axis, minor_axis,
                             eccentricity, convex_area, extent]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 0:
        st.success("🌱 Pumpkin Type: Cercevelik")
    else:
        st.success("🌱 Pumpkin Type: Urgup Sivrisi")
