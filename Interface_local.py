"""Streamlit web interface for local UNO card detection (includes webcam mode)."""

from Interface import render_app

if __name__ == "__main__":
    render_app(allow_local_webcam=True)
