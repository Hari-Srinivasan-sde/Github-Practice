"""Optional webcam test.

This Streamlit deployment uses browser camera input via st.camera_input in app.py.
The OpenCV headless package intentionally omits desktop GUI windows such as imshow.
Run the main app and select 'Take webcam snapshot' to test your camera.
"""
print(
    "This project uses a browser-based camera. Start it with: "
    "streamlit run app.py"
)
