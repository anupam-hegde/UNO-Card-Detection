"""Streamlit web interface for UNO card detection (cloud-safe, upload mode)."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from uno_detector.config import DEFAULT_MODEL_PATH, NAME_MAPPING
from uno_detector.detector import UnoCardDetector
from uno_detector.game_logic import calculate_hand_score, find_playable_cards


@st.cache_resource
def load_detector() -> UnoCardDetector:
    return UnoCardDetector(model_path=DEFAULT_MODEL_PATH)


def render_app(allow_local_webcam: bool = False) -> None:
    st.set_page_config(page_title="UNO Card Detection", page_icon="🃏", layout="wide")
    st.title("UNO Card Detection (YOLOv8)")
    st.caption("Real-time card detection, official hand scoring, and legal move assistant.")

    with st.sidebar:
        st.header("Settings")
        conf_threshold = st.slider("Confidence Threshold", 0.10, 0.95, 0.25, 0.05)
        use_enhancement = st.checkbox(
            "Auto-enhance difficult lighting",
            value=True,
            help="Tries contrast, brightness, sharpen, blur, and histogram equalization.",
        )
        top_card_options = ["(None)"] + sorted(set(NAME_MAPPING.values()))
        top_card = st.selectbox("Top Discard Card (optional)", top_card_options)

    detector = load_detector()

    uploaded_file = st.file_uploader("Upload an Image", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        if st.button("Detect UNO Cards", type="primary"):
            with st.spinner("Running YOLOv8 inference..."):
                img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                annotated_bgr, detections, mod_used = detector.predict(
                    img_bgr,
                    conf=conf_threshold,
                    use_enhancement=use_enhancement,
                    target_size=(640, 640),
                )
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Uploaded Image", use_column_width=True)
            with col2:
                st.image(
                    annotated_rgb,
                    caption=f"Detections (preprocessing: {mod_used})",
                    use_column_width=True,
                )

            if not detections:
                st.info("No UNO cards detected. Try lowering the confidence threshold.")
            else:
                labels = [d.label for d in detections]
                total_score = calculate_hand_score(labels)

                m1, m2, m3 = st.columns(3)
                m1.metric("Cards Detected", len(detections))
                m2.metric("Hand Score", f"{total_score} pts")
                if top_card != "(None)":
                    playable = find_playable_cards(labels, top_card)
                    m3.metric("Playable Cards", len(playable))
                else:
                    m3.metric("Preprocessing", mod_used)

                st.subheader("Detected Cards")
                rows = [
                    {
                        "Card": d.label,
                        "Confidence": f"{d.confidence:.2%}",
                        "Points": d.points,
                        "Playable": (
                            "Yes"
                            if top_card != "(None)" and d.label in find_playable_cards([d.label], top_card)
                            else ("-" if top_card == "(None)" else "No")
                        ),
                    }
                    for d in detections
                ]
                st.dataframe(rows, use_container_width=True, hide_index=True)

    if st.button("Start Live Stream Prediction"):
        if not allow_local_webcam:
            st.warning(
                "Live webcam streaming is only available locally. "
                "Run `streamlit run Interface_local.py` or `python live_camera_test.py`."
            )
        else:
            st.info("Streaming from local webcam. Stop execution in Streamlit to exit.")
            cap = cv2.VideoCapture(0)
            frame_placeholder = st.empty()
            if not cap.isOpened():
                st.error("Could not open local webcam.")
                return
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Could not read frame from webcam.")
                        break
                    annotated, _, _ = detector.predict(frame, conf=conf_threshold)
                    frame_placeholder.image(annotated, channels="BGR")
            finally:
                cap.release()


if __name__ == "__main__":
    render_app(allow_local_webcam=False)
