"""Webcam tracker;
  Install:  pip install "opencv-contrib-python<5"""
import argparse
from collections import deque

try:
    import cv2  # type: ignore[import-not-found]
except ModuleNotFoundError:
    raise SystemExit('Missing dependency: run "pip install opencv-contrib-python"')

WINDOW = "Webcam Tracker"
GREEN, RED = (0, 255, 0), (0, 0, 255)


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
    mode = "face"
    trail = deque(maxlen=100)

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
                cv2.line(frame, start, end, GREEN, 2)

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
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()