import streamlit as st
import joblib
import pandas as pd

# Load the saved model
model = joblib.load('titanic_model.pkl')

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival.")

# Input fields
pclass = st.selectbox("Passenger Class", [1, 2, 3], format_func=lambda x: f"Class {x}")
sex = st.radio("Sex", ["Male", "Female"])
age = st.slider("Age", 1, 80, 25)
sibsp = st.number_input("Siblings / Spouses Aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents / Children Aboard", min_value=0, max_value=10, value=0)
fare = st.number_input("Ticket Fare ($)", min_value=0.0, max_value=600.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", ["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"])

# Convert categorical inputs to match get_dummies(..., drop_first=True)
sex_male = 1 if sex == "Male" else 0
embarked_Q = 1 if embarked == "Queenstown (Q)" else 0
embarked_S = 1 if embarked == "Southampton (S)" else 0

if st.button("Predict Survival"):
    # Create a DataFrame with all potential columns
    data = {
        'pclass': [pclass],
        'age': [age],
        'sibsp': [sibsp],
        'parch': [parch],
        'fare': [fare],
        'sex_male': [sex_male],
        'embarked_Q': [embarked_Q],
        'embarked_S': [embarked_S]
    }
    input_df = pd.DataFrame(data)
    
    # Automatically match the exact column order your model expects
    input_df = input_df[model.feature_names_in_]
    
    prediction = model.predict(input_df)[0]
    
    if prediction == 1:
        st.success("🎉 The passenger would likely **SURVIVE**!")
    else:
        st.error("💔 The passenger would likely **NOT SURVIVE**.")

# streamlit run app.py

