import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
import os
import time
import pandas as pd

# Page config
st.set_page_config(
    page_title="Object Detection - YOLOv8",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Object Detection System")
st.markdown("Powered by YOLOv8 — Detects 80 different objects")
st.markdown("---")

# Load model
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

os.makedirs("results", exist_ok=True)

# Sidebar
st.sidebar.title("⚙️ Settings")
confidence = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5)
page = st.sidebar.radio("Mode", ["Detect from Image", "Detect from Webcam", "View Results"])

# ─── IMAGE DETECTION ─────────────────────────────────────────
if page == "Detect from Image":
    st.header("🖼️ Upload Image for Detection")

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded)
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, use_column_width=True)

        with st.spinner("Detecting objects..."):
            # Convert to numpy array
            img_array = np.array(image)

            # Run detection
            results = model(img_array, conf=confidence)
            annotated = results[0].plot()
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            # Save result
            cv2.imwrite("results/latest_detection.jpg", annotated)

        with col2:
            st.subheader("Detection Result")
            st.image(annotated_rgb, use_column_width=True)

        # Show detected objects
        st.markdown("---")
        st.subheader("📋 Detected Objects")

        detections = []
        for r in results:
            for box in r.boxes:
                label = model.names[int(box.cls)]
                conf = float(box.conf)
                detections.append({"Object": label, "Confidence": f"{conf:.0%}"})

        if detections:
            df = pd.DataFrame(detections)
            st.dataframe(df, use_container_width=True)
            st.success(f"✅ Found {len(detections)} objects!")
        else:
            st.warning("No objects detected. Try lowering the confidence threshold.")

        # Download result
        with open("results/latest_detection.jpg", "rb") as f:
            st.download_button(
                label="⬇️ Download Result Image",
                data=f,
                file_name="detection_result.jpg",
                mime="image/jpeg"
            )

# ─── WEBCAM DETECTION ────────────────────────────────────────
elif page == "Detect from Webcam":
    st.header("📷 Webcam Object Detection")

    duration = st.slider("Capture duration (seconds)", 5, 60, 10)

    if st.button("▶️ Start Detection", type="primary"):
        progress = st.progress(0)
        status = st.empty()
        image_placeholder = st.empty()
        result_placeholder = st.empty()

        cam = cv2.VideoCapture(0)
        start_time = time.time()
        all_detections = {}

        while time.time() - start_time < duration:
            elapsed = time.time() - start_time
            progress.progress(int(elapsed / duration * 100))
            status.info(f"⏱️ Running... {int(duration - elapsed)} seconds left")

            ret, frame = cam.read()
            if not ret:
                break

            results = model(frame, conf=confidence, verbose=False)
            annotated = results[0].plot()
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            # Show live frame
            image_placeholder.image(annotated_rgb, use_column_width=True)

            # Collect detections
            for r in results:
                for box in r.boxes:
                    label = model.names[int(box.cls)]
                    all_detections[label] = all_detections.get(label, 0) + 1

            # Save latest frame
            cv2.imwrite("results/webcam_detection.jpg", annotated)
            time.sleep(0.5)

        cam.release()
        progress.progress(100)
        status.success("✅ Detection completed!")

        # Show summary
        if all_detections:
            st.subheader("📊 Detection Summary")
            df = pd.DataFrame(
                list(all_detections.items()),
                columns=["Object", "Times Detected"]
            ).sort_values("Times Detected", ascending=False)
            st.dataframe(df, use_container_width=True)
            st.bar_chart(df.set_index("Object"))
        else:
            st.warning("No objects detected!")

# ─── VIEW RESULTS ────────────────────────────────────────────
elif page == "View Results":
    st.header("🗂️ Saved Results")

    result_files = [f for f in os.listdir("results")
                    if f.endswith(".jpg") or f.endswith(".png")]

    if not result_files:
        st.info("No results saved yet. Run detection first!")
    else:
        cols = st.columns(2)
        for i, file in enumerate(result_files):
            with cols[i % 2]:
                st.image(f"results/{file}", caption=file, use_column_width=True)
                with open(f"results/{file}", "rb") as f:
                    st.download_button(
                        label=f"⬇️ Download {file}",
                        data=f,
                        file_name=file,
                        mime="image/jpeg",
                        key=file
                    )
