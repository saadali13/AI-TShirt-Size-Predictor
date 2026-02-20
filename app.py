import streamlit as st
import cv2
import mediapipe as mp
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
from PIL import Image

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="AI T-Shirt Size Predictor",
    page_icon="👕",
    layout="centered"
)

st.title("👕 AI T-Shirt Size Predictor")
st.markdown("Upload your image and get AI-based garment size prediction with confidence analysis.")

# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_model():
    model = joblib.load("models/tshirt_model.pkl")
    le = joblib.load("models/label_encoder.pkl")
    return model, le

model, le = load_model()

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

# -------------------- SIDEBAR --------------------
st.sidebar.header("User Input")
uploaded_file = st.sidebar.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
user_height_inches = st.sidebar.number_input("Enter Height (in inches)", min_value=40.0, max_value=90.0, step=0.5)

# -------------------- MAIN PROCESS --------------------
if uploaded_file is not None and user_height_inches > 0:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    h, w, _ = image.shape

    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Uploaded Image", use_column_width=True)

    with st.spinner("🔍 Analyzing Body Measurements..."):

        results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        if not results.pose_landmarks:
            st.error("No person detected in image.")
        else:

            lm = results.pose_landmarks.landmark

            def get_pix(landmark):
                return np.array([landmark.x * w, landmark.y * h])

            nose = get_pix(lm[mp_pose.PoseLandmark.NOSE])
            l_ankle = get_pix(lm[mp_pose.PoseLandmark.LEFT_ANKLE])
            r_ankle = get_pix(lm[mp_pose.PoseLandmark.RIGHT_ANKLE])
            ankle_mid = (l_ankle + r_ankle) / 2

            pixel_height = np.linalg.norm(nose - ankle_mid)
            pixels_per_inch = pixel_height / (user_height_inches * 0.90)

            l_shldr = get_pix(lm[mp_pose.PoseLandmark.LEFT_SHOULDER])
            r_shldr = get_pix(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER])
            shoulder_dist_px = np.linalg.norm(l_shldr - r_shldr)
            chest_inches = (shoulder_dist_px / pixels_per_inch) * 2.3

            shldr_mid = (l_shldr + r_shldr) / 2
            l_hip = get_pix(lm[mp_pose.PoseLandmark.LEFT_HIP])
            r_hip = get_pix(lm[mp_pose.PoseLandmark.RIGHT_HIP])
            hip_mid = (l_hip + r_hip) / 2
            length_inches = (np.linalg.norm(shldr_mid - hip_mid) / pixels_per_inch) + 7.0

            input_df = pd.DataFrame([[chest_inches, length_inches]], 
                                    columns=['Chest_Inches', 'Length_Inches'])

            prediction_idx = model.predict(input_df)
            size = le.inverse_transform(prediction_idx)[0]
            probabilities = model.predict_proba(input_df)[0]
            classes = le.classes_
            confidence = max(probabilities) * 100

            # -------------------- RESULT DISPLAY --------------------
            st.success(f"✅ Recommended Size: {size}")
            st.metric("Confidence", f"{confidence:.1f}%")

            col1, col2 = st.columns(2)
            col1.metric("Chest (inches)", f"{chest_inches:.1f}")
            col2.metric("Length (inches)", f"{length_inches:.1f}")

            # -------------------- HISTOGRAM --------------------
            st.subheader("📊 Probability Distribution")
            fig, ax = plt.subplots()
            ax.bar(classes, probabilities)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("Probability")
            ax.set_xlabel("Garment Sizes")
            st.pyplot(fig)

            # -------------------- IMAGE VISUALIZATION --------------------
            vis_img = image.copy()
            cv2.line(vis_img, tuple(l_shldr.astype(int)), tuple(r_shldr.astype(int)), (0,255,0), 3)
            cv2.line(vis_img, tuple(shldr_mid.astype(int)), tuple(hip_mid.astype(int)), (0,0,255), 3)

            st.subheader("🧍 Measurement Visualization")
            st.image(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB), use_column_width=True)

            # -------------------- LOGGING --------------------
            with open("simulation_log.csv", "a") as f:
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"{timestamp},{chest_inches:.2f},{length_inches:.2f},{size},{confidence:.1f}\n")