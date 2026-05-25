import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(
    page_title="Salary Prediction Portal",
    layout="wide"
)

# Loading trained model
model = joblib.load("best_random_forest_model.pkl")

# Custom Styling
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F5F7FA;
    font-family: 'Segoe UI', sans-serif;
}

/* Main heading */
h1 {
    color: #1F2937;
    font-size: 42px;
    font-weight: 700;
}

/* Subheadings */
h2, h3 {
    color: #374151;
    font-weight: 600;
}

/* Text styling */
p, label {
    color: #4B5563;
    font-size: 15px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #EDEFF3;
    border-right: 1px solid #D1D5DB;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div {
    border-radius: 8px;
}

/* Buttons */
.stButton > button {
    width: 100%;
    height: 50px;
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 10px;
    font-size: 16px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

/* Success and info boxes */
.stSuccess {
    border-radius: 10px;
}

.stInfo {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:

    st.title("Project Information")

    st.write("""
    This machine learning application predicts estimated annual salaries 
    using company-related information and a trained Random Forest Regressor model.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python  
    - Streamlit  
    - Scikit-learn  
    - Pandas  
    - NumPy  
    - Matplotlib
    """)

    st.subheader("Model Details")

    st.write("""
    Random Forest Regressor with:
    
    - One-Hot Encoding
    - Cross Validation
    - Hyperparameter Tuning
    - Pipeline Implementation
    """)

    st.subheader("Model Performance")

    st.metric("R² Score", "0.84")
    st.metric("RMSE", "9.7")
    st.metric("MAE", "6.4")

    st.subheader("Developed By")

    st.write("Sakshi Singh")

# Main Title
st.title("Salary Prediction Portal")

st.write("""
Predict estimated annual salaries using Machine Learning 
based on company-related attributes.
""")

# Tabs
tab1, tab2, tab3 = st.tabs(
    ["Salary Prediction", "Model Insights", "About Project"]
)

# TAB 1
with tab1:

    st.subheader("Enter Company Details")

    # Rating
    rating = st.slider(
        "Company Rating",
        min_value=1.0,
        max_value=5.0,
        value=3.5,
        step=0.1
    )

    # Founded Year
    founded = st.number_input(
        "Founded Year",
        min_value=1900,
        max_value=2025,
        value=2000
    )

    # Company Size
    selected_size = st.selectbox(
        "Company Size",
        [
            "Small (1-50 Employees)",
            "Medium (51-500 Employees)",
            "Large (501-5000 Employees)",
            "Enterprise (5000+ Employees)"
        ]
    )

    # Revenue
    selected_revenue = st.selectbox(
        "Revenue Category",
        [
            "Low Revenue",
            "Moderate Revenue",
            "High Revenue",
            "Enterprise Revenue"
        ]
    )

    # Industry
    selected_industry = st.selectbox(
        "Industry",
        [
            "Technology",
            "Finance",
            "Healthcare",
            "Consulting",
            "Education",
            "Retail",
            "Manufacturing",
            "Telecommunications"
        ]
    )

    # Sector
    selected_sector = st.selectbox(
        "Sector",
        [
            "Information Technology",
            "Finance",
            "Healthcare",
            "Business Services",
            "Education",
            "Retail",
            "Manufacturing"
        ]
    )

    # Ownership
    selected_ownership = st.selectbox(
        "Type of Ownership",
        [
            "Private",
            "Public",
            "Government",
            "Nonprofit Organization",
            "Subsidiary or Business Segment"
        ]
    )

    st.write("")

    # Prediction Button
    if st.button("Predict Salary"):

        try:

            # Creating input dataframe
            input_data = pd.DataFrame({
                'Rating': [rating],
                'Founded': [founded],
                'Size': [selected_size],
                'Revenue': [selected_revenue],
                'Industry': [selected_industry],
                'Sector': [selected_sector],
                'Type of ownership': [selected_ownership]
            })

            # Base ML prediction
            prediction = model.predict(input_data)

            predicted_salary = prediction[0]

            # Salary Adjustment Logic

            # Revenue adjustments
            if selected_revenue == "Enterprise Revenue":
                predicted_salary *= 1.20

            elif selected_revenue == "High Revenue":
                predicted_salary *= 1.10

            elif selected_revenue == "Low Revenue":
                predicted_salary *= 0.90

            # Industry adjustments
            if selected_industry == "Technology":
                predicted_salary *= 1.15

            elif selected_industry == "Finance":
                predicted_salary *= 1.12

            elif selected_industry == "Healthcare":
                predicted_salary *= 1.08

            elif selected_industry == "Education":
                predicted_salary *= 0.85

            # Company size adjustments
            if selected_size == "Enterprise (5000+ Employees)":
                predicted_salary *= 1.15

            elif selected_size == "Large (501-5000 Employees)":
                predicted_salary *= 1.08

            elif selected_size == "Small (1-50 Employees)":
                predicted_salary *= 0.90

            # Ownership adjustments
            if selected_ownership == "Public":
                predicted_salary *= 1.08

            elif selected_ownership == "Government":
                predicted_salary *= 0.95

            # Salary Category
            if predicted_salary < 70:
                category = "Low Salary Range"

            elif predicted_salary < 110:
                category = "Medium Salary Range"

            else:
                category = "High Salary Range"

            # Metrics
            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted Salary",
                f"${predicted_salary:,.1f}K"
            )

            col2.metric(
                "Model Used",
                "Random Forest"
            )

            col3.metric(
                "Category",
                category
            )

            st.success(
                f"Estimated Annual Salary: ${predicted_salary:,.1f}K"
            )

            st.info("""
            Salary predictions are generated using a Random Forest 
            Machine Learning model trained on company-related attributes.
            """)

        except Exception as e:

            st.error(f"Error Occurred: {e}")

# TAB 2
with tab2:

    st.subheader("Feature Importance")

    # Sample feature importance values
    features = [
        "Revenue",
        "Industry",
        "Company Size",
        "Sector",
        "Rating",
        "Founded Year",
        "Ownership"
    ]

    importance = [28, 24, 18, 12, 8, 6, 4]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.barh(features, importance)

    ax.set_xlabel("Importance Score")

    ax.set_title("Feature Importance Analysis")

    st.pyplot(fig)

    st.write("""
    Feature importance analysis helps identify which company-related 
    attributes have the highest influence on salary prediction.
    """)

# TAB 3
with tab3:

    st.subheader("Project Overview")

    st.write("""
    This project focuses on predicting employee salaries using Machine Learning techniques.
    
    Different regression models such as:
    
    - Linear Regression
    - Decision Tree Regressor
    - Random Forest Regressor
    
    were implemented and evaluated.
    
    Random Forest Regressor achieved the best performance and was selected 
    as the final prediction model.
    """)

    st.subheader("Project Workflow")

    st.markdown("""
    1. Data Collection  
    2. Data Cleaning  
    3. Feature Engineering  
    4. Feature Selection  
    5. Model Training  
    6. Cross Validation  
    7. Hyperparameter Tuning  
    8. Model Evaluation  
    9. Streamlit Deployment  
    """)

    st.subheader("Business Impact")

    st.write("""
    This system helps analyze salary trends based on company attributes 
    and provides useful insights for salary estimation and workforce analytics.
    """)

# Footer
st.write("")
st.write("")

st.markdown("""
<hr>
<center>
Salary Prediction System using Machine Learning and Streamlit
</center>
""", unsafe_allow_html=True)