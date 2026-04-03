import streamlit as st
import pandas as pd
import pickle

# -----------------------
# Load Model
# -----------------------
model = pickle.load(open('model.pkl', 'rb'))

st.title("🚗 Smart Vehicle Analyzer")
st.write("Predict City MPG using your dataset")

# -----------------------
# Upload Dataset
# -----------------------
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.write(df.head())

    # Clean column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Auto-detect columns
    try:
        city_col = [col for col in df.columns if 'city' in col][0]
        highway_col = [col for col in df.columns if 'highway' in col][0]

        st.success(f"Detected Columns → City: {city_col}, Highway: {highway_col}")

        # -----------------------
        # User Input
        # -----------------------
        st.subheader("Enter Highway MPG")

        highway_value = st.number_input("Highway MPG", min_value=0.0)

        if st.button("Predict"):
            result = model.predict([[highway_value]])
            st.success(f"Estimated City MPG: {result[0]:.2f}")

        # -----------------------
        # Visualization
        # -----------------------
        st.subheader("Data Visualization")

        st.write("Scatter Plot (Highway vs City MPG)")
        st.scatter_chart(df[[highway_col, city_col]])

    except:
        st.error("Could not detect required columns. Please check dataset.")

else:
    st.info("Please upload your dataset to proceed.")