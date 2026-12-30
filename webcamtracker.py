"""Webcam tracker: faces, hands, motion, or an object you select.

Install:  pip install "opencv-contrib-python<5" mediapipe
Run:      python webcamtracker.py             (use --camera 1 for another camera)

Keys:  f = faces   m = motion   h = hands   o = select an object
       t = clear trail          q or Esc = quit
"""
import argparse
import os
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp

WINDOW = "Webcam Tracker"
GREEN, RED = (0, 255, 0), (0, 0, 255)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# Point pairs to join: thumb, fingers and the outline of the palm
BONES = [(0, 1), (1, 2), (2, 3), (3, 4),
         (0, 5), (5, 6), (6, 7), (7, 8),
         (9, 10), (10, 11), (11, 12),
         (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20),
         (5, 9), (9, 13), (13, 17)]


def create_hand_landmarker():
    if not os.path.exists(MODEL_PATH):
        print("Downloading the hand model (first run only)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".part")
        os.replace(MODEL_PATH + ".part", MODEL_PATH)
    return mp.tasks.vision.HandLandmarker.create_from_options(
        mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2))


def draw_hands(frame, landmarker):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, time.monotonic_ns() // 1_000_000)

    h, w = frame.shape[:2]
    boxes = []
    for hand in result.hand_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in BONES:
            cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
        for point in points:
            cv2.circle(frame, point, 5, RED, -1)
        xs, ys = zip(*points)
        boxes.append((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))
    return boxes


def detect_faces(frame, cascade):
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    return [tuple(b) for b in cascade.detectMultiScale(gray, 1.1, 6, minSize=(60, 60))]


def detect_motion(frame, subtractor, min_area=1500):
    mask = subtractor.apply(cv2.GaussianBlur(frame, (5, 5), 0))
    mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]  # drop shadows
    mask = cv2.dilate(mask, None, iterations=3)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Check permissions or try --camera 1.")

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40)
    tracker = None
    landmarker = None
    mode = "face"
    trail = deque(maxlen=40)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the camera feed.")
                break
            frame = cv2.flip(frame, 1)  # mirror view
            status = ""

            if mode == "face":
                boxes = detect_faces(frame, cascade)
            elif mode == "motion":
                boxes = detect_motion(frame, subtractor)
            elif mode == "hand":
                boxes = draw_hands(frame, landmarker)
            else:
                found, box = tracker.update(frame)
                boxes = [tuple(map(int, box))] if found else []
                status = "" if found else " - lost, press o to reselect"

            for x, y, w, h in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 2)

            # The trail follows the largest box
            if boxes:
                x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
                trail.append((x + w // 2, y + h // 2))
            elif trail:
                trail.popleft()
            for start, end in zip(trail, list(trail)[1:]):
                cv2.line(frame, start, end, RED, 2)

            cv2.putText(frame, f"Mode: {mode} ({len(boxes)}){status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("f"):
                mode = "face"
                trail.clear()
            elif key == ord("m"):
                mode = "motion"
                trail.clear()
            elif key == ord("h"):
                landmarker = landmarker or create_hand_landmarker()
                mode = "hand"
                trail.clear()
            elif key == ord("t"):
                trail.clear()
            elif key == ord("o"):
                # Drag a box, then press Enter or Space (c cancels)
                ok, clean = cap.read()
                if not ok:
                    continue
                clean = cv2.flip(clean, 1)
                roi = cv2.selectROI(WINDOW, clean, showCrosshair=False)
                if roi[2] > 0 and roi[3] > 0:
                    tracker = cv2.TrackerCSRT_create()
                    tracker.init(clean, roi)
                    mode = "object"
                    trail.clear()
    finally:
        if landmarker:
            landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
