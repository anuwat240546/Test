import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
import joblib # หรือใช้ pickle สำหรับโหลดโมเดล
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model
from tensorflow.keras.losses import MeanSquaredError
@st.cache_resource
def load_assets():
    sc_in = joblib.load('scaler_All_input.pkl')
    sc_out = joblib.load('scaler_All_output.pkl')
    model = load_model('model_All_1_(64,64,64,64).h5', custom_objects={'mse': MeanSquaredError()})
    return sc_in, sc_out, model
scaler, all_output, model_All = load_assets()
st.title("ระบบทำนายผลด้วย AI")
st.subheader("กรุณากรอกข้อมูลให้ครบถ้วน")
user1 = st.number_input("Enter Height of wall (m) : ", min_value=0.1)
user2 = st.number_input("Enter Distance behind the wall (m) : ",min_value=0.1)
user3 = st.number_input("Enter Spacing of Geogrid (m) : ",min_value=0.1)
user4 = st.number_input("Enter Length of Geogrid (m) : ",min_value=0.1)
user5 = st.number_input("Enter Axial Stiffness of Geogrid (KN/m) : ",min_value=0.1)
if st.button("ยืนยัน", type="primary"):
    user_input = {
        'Spacing of Geogrid (m)': user3/user4,
        'Length of Geogrid (m)': user4/user1,
        'EA of Geogrid (KN/m)': user5,
        'Distance behind the wall' : user2/15}
    user_df = pd.DataFrame([user_input])
    user_scaled = scaler.transform(user_df)
    All_pred = model_All.predict(user_scaled)
    All_pred_scaled = all_output.inverse_transform(All_pred).flatten()
    hor_disp = All_pred_scaled[0:16]
    ver_settle = All_pred_scaled[16:32]
    fos_value = All_pred_scaled[32]
    height_levels = np.linspace(0, user1, 16)
    fig_lateral = go.Figure()
    fig_lateral.add_trace(go.Scatter(
        x=hor_disp, 
        y=height_levels, 
        mode='lines+markers',
        name='Horizontal Displacement'))
    fig_lateral.update_layout(title="Wall Displacement", xaxis_title="Displacement (m)", yaxis_title="Height (m)")
    st.plotly_chart(fig_lateral)

    dist_levels = np.linspace(0, user2, 16)
    original_ground = np.full(16, user1) 
    settled_ground = original_ground + ver_settle
    fig_surface = go.Figure()
    fig_surface.add_trace(go.Scatter(x=dist_levels, y=original_ground, name="Original Ground", line=dict(dash='dash')))
    fig_surface.add_trace(go.Scatter(x=dist_levels, y=settled_ground, name="Settled Ground", fill='tonexty'))
    fig_surface.update_layout(title="Surface Settlement", xaxis_title="Distance (m)", yaxis_title="Elevation (m)")
    st.plotly_chart(fig_surface)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Factor of Safety (FOS)", value=f"{fos_value:.3f}")
    with col2:
        if fos_value < 1.0:
            st.error("Status: Unsafe (Stable Failure)")
        else:
            st.success("Status: Safe")
else :
    st.info("กรุณากรอกข้อมูลให้ครบถ้วนและกดยืนยัน")