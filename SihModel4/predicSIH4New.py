import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time

# -------------------------------
# LOAD MODELS & FEATURE LIST
# -------------------------------
lgb_time = joblib.load("C:\\Users\\user\\Downloads\\SihModel4\\lgb_time_delay.pkl")
lgb_cost = joblib.load("C:\\Users\\user\\Downloads\\SihModel4\\lgb_cost_overrun.pkl")
lgb_delay = joblib.load("C:\\Users\\user\\Downloads\\SihModel4\\lgb_is_delayed.pkl")
feature_columns = joblib.load("C:\\Users\\user\\Downloads\\SihModel4\\lgb_feature_columns.pkl")

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Power Grid Project Predictor", layout="wide", page_icon="⚡")
st.title("⚡ Power Grid Project Delay & Cost Predictor")

st.markdown("""
Predict project delay, cost overrun, and mitigation strategies for power grid projects.
""")

# -------------------------------
# INPUT FORM WITH COLUMNS
# -------------------------------
st.header("Enter Project Details")

with st.form("project_input_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        Planned_Cost = st.number_input("Planned Cost", value=100_000_000, step=1_000_000)
        Material_Cost = st.number_input("Material Cost", value=5_000_000, step=100_000)
        Labour_Hours = st.number_input("Labour Hours", value=5000)
        Permit_Delay_Days = st.number_input("Permit Delay Days", value=0)
        Project_Type = st.selectbox("Project Type", ["Substation", "Underground Cable"])
        Project_Priority = st.selectbox("Project Priority", ["Low", "Medium", "High"])
    with col2:
        Actual_Cost = st.number_input("Actual Cost", value=120_000_000, step=1_000_000)
        Vendor_Rating = st.slider("Vendor Rating (1-10)", 1, 10, 5)
        Weather_Index = st.slider("Weather Index (1-10)", 1, 10, 5)
        Equipment_Availability_Index = st.slider("Equipment Availability Index (1-10)", 1, 10, 5)
        Region = st.selectbox("Region", ["East", "North", "South", "West"])
        Risk_Level = st.selectbox("Risk Level", ["Low", "Medium", "High"])
    with col3:
        Skilled_Labour_Available = st.slider("Skilled Labour Available (1-100)", 0, 100, 50)
        Demand_Supply_Index = st.slider("Demand Supply Index (-100 to 100)", -100, 100, 0)
        Training_Hours = st.number_input("Training Hours", value=0)
        Inspection_Count = st.number_input("Inspection Count", value=0)
        Change_Orders_Count = st.number_input("Change Orders Count", value=0)
        Terrain = st.selectbox("Terrain", ["Hilly", "Plain"])
        Project_Category = st.selectbox("Project Category", ["Energy","Infrastructure","Telecom","Transport"])
    
    # Common numeric fields
    Budget_Variance = st.number_input("Budget Variance (%)", value=0.0)
    Client_Satisfaction = st.slider("Client Satisfaction (1-10)", 1, 10, 5)
    Regulatory_Delay = st.number_input("Regulatory Delay Days", value=0)
    Completion_Percentage = st.slider("Completion Percentage (0-100)", 0, 100, 50)
    planned_duration_days = st.number_input("Planned Duration (days)", value=365)
    actual_duration_days = st.number_input("Actual Duration (days)", value=400)
    total_regulatory_delay = Permit_Delay_Days + Regulatory_Delay
    
    submitted = st.form_submit_button("Predict")

# -------------------------------
# CREATE INPUT DATAFRAME
# -------------------------------
if submitted:
    with st.spinner('⏳ Analyzing project data...'):
        time.sleep(1)  # animation delay
        
        input_dict = {
            "Planned Cost": Planned_Cost,
            "Actual Cost": Actual_Cost,
            "Material Cost": Material_Cost,
            "Vendor Rating": Vendor_Rating,
            "Labour Hours": Labour_Hours,
            "Permit Delay Days": Permit_Delay_Days,
            "Weather Index": Weather_Index,
            "Equipment Availability Index": Equipment_Availability_Index,
            "Skilled Labour Available": Skilled_Labour_Available,
            "Demand Supply Index": Demand_Supply_Index,
            "Training Hours": Training_Hours,
            "Inspection Count": Inspection_Count,
            "Change Orders Count": Change_Orders_Count,
            "Budget Variance": Budget_Variance,
            "Client Satisfaction": Client_Satisfaction,
            "Regulatory Delay (Days)": Regulatory_Delay,
            "Completion Percentage": Completion_Percentage,
            "planned_duration_days": planned_duration_days,
            "actual_duration_days": actual_duration_days,
            "total_regulatory_delay": total_regulatory_delay,
            "Project Type_Substation": 1 if Project_Type=="Substation" else 0,
            "Project Type_Underground Cable": 1 if Project_Type=="Underground Cable" else 0,
            "Region_East": 1 if Region=="East" else 0,
            "Region_North": 1 if Region=="North" else 0,
            "Region_South": 1 if Region=="South" else 0,
            "Region_West": 1 if Region=="West" else 0,
            "Terrain_Hilly": 1 if Terrain=="Hilly" else 0,
            "Terrain_Plain": 1 if Terrain=="Plain" else 0,
            "Project Priority_Low": 1 if Project_Priority=="Low" else 0,
            "Project Priority_Medium": 1 if Project_Priority=="Medium" else 0,
            "Risk Level_Low": 1 if Risk_Level=="Low" else 0,
            "Risk Level_Medium": 1 if Risk_Level=="Medium" else 0,
            "Project Category_Energy": 1 if Project_Category=="Energy" else 0,
            "Project Category_Infrastructure": 1 if Project_Category=="Infrastructure" else 0,
            "Project Category_Telecom": 1 if Project_Category=="Telecom" else 0,
            "Project Category_Transport": 1 if Project_Category=="Transport" else 0,
        }
        
        input_df = pd.DataFrame([input_dict])
        
        # Align features
        for col in feature_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[feature_columns]
        
        # Predict
        time_pred = lgb_time.predict(input_df)[0]
        cost_pred = lgb_cost.predict(input_df)[0]
        delay_pred = lgb_delay.predict(input_df)[0]
        
    # -------------------------------
    # DISPLAY RESULTS
    # -------------------------------
    st.success("✅ Predictions Completed!")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Time Delay (days)", f"{time_pred:.2f}")
    col2.metric("Predicted Cost Overrun (%)", f"{cost_pred:.2f}")
    
    if delay_pred==1:
        col3.markdown("<span style='color:red;font-weight:bold'>Delayed</span>", unsafe_allow_html=True)
    else:
        col3.markdown("<span style='color:green;font-weight:bold'>On Time</span>", unsafe_allow_html=True)
    
    # -------------------------------
    # EXPANDABLE MITIGATION STEPS
    # -------------------------------
    with st.expander("💡 Suggested Mitigation Steps"):
        if delay_pred==1:
            st.write("- Start permit process early / accelerate approvals")
            st.write("- Increase skilled labour availability or training")
            st.write("- Optimize procurement and material planning")
            st.write("- Plan seasonal schedules or weather mitigation measures")
            st.write("- Streamline inspection and QA processes")
        else:
            st.write("Project is on time. Maintain current plan.")
