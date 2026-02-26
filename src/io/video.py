import cv2
import os

def open_source(source: str):
    # Webcam index
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam index: {source}")
        return cap

    # Video file
    path = os.path.abspath(os.path.normpath(source))
    if not os.path.exists(path):
        raise RuntimeError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(
            f"OpenCV could not open video (likely codec issue): {path}\n"
            f"Try converting the video to H.264 or record a new sample using OpenCV."
        )
    return cap