import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp

from gesture_smoother import GestureSmoother
from model import KeyPointClassifier
from utils import CvFpsCalc


ROOT = Path(__file__).resolve().parent
LABEL_PATH = ROOT / "model" / "keypoint_classifier" / "keypoint_16class_nopoint_label.csv"


def get_args():
    parser = argparse.ArgumentParser(description="Real-time static hand gesture recognition")
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=960, help="Camera frame width")
    parser.add_argument("--height", type=int, default=540, help="Camera frame height")
    parser.add_argument("--use_static_image_mode", action="store_true",
                        help="Run MediaPipe in static-image mode")
    parser.add_argument("--min_detection_confidence", type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence", type=float, default=0.5)
    parser.add_argument("--min_confidence", type=float, default=0.8,
                        help="Ignore predictions the model is less sure about than this (0-1)")
    parser.add_argument("--window", type=int, default=7, help="Frames used for smoothing")
    parser.add_argument("--min_votes", type=int, default=5,
                        help="Frames (out of --window) that must agree before the gesture changes")
    return parser.parse_args()


def load_labels():
    with LABEL_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        return [row[0].strip() for row in csv.reader(file) if row]


def preprocess_landmarks(hand_landmarks, image_width, image_height):
    """Convert 21 MediaPipe landmarks into the model's 42 normalized values."""
    points = [
        [min(int(point.x * image_width), image_width - 1),
         min(int(point.y * image_height), image_height - 1)]
        for point in hand_landmarks.landmark
    ]

    base_x, base_y = points[0]
    relative = [[x - base_x, y - base_y] for x, y in points]
    flattened = [coordinate for point in relative for coordinate in point]
    scale = max(map(abs, flattened), default=0)

    if scale == 0:
        return [0.0] * 42

    return [value / scale for value in flattened]


def draw_hand_info(image, hand_landmarks, handedness, label):
    height, width = image.shape[:2]
    points = [
        (min(int(point.x * width), width - 1),
         min(int(point.y * height), height - 1))
        for point in hand_landmarks.landmark
    ]

    x_values = [point[0] for point in points]
    y_values = [point[1] for point in points]
    x1, y1 = min(x_values), min(y_values)
    x2, y2 = max(x_values), max(y_values)

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 2)
    cv2.rectangle(image, (x1, max(0, y1 - 30)), (x2, y1), (0, 0, 0), -1)
    text = f"{handedness}: {label}"
    cv2.putText(image, text, (x1 + 5, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                cv2.LINE_AA)
    return image


def main():
    args = get_args()
    labels = load_labels()
    classifier = KeyPointClassifier()
    if len(labels) != classifier.num_classes:
        raise RuntimeError(
            f"The label file has {len(labels)} names but the model has {classifier.num_classes} outputs. "
            "Check MODEL_PATH in keypoint_classifier.py and LABEL_PATH in app.py."
        )
    smoothers = {}   # one smoother per hand
    fps_calculator = CvFpsCalc(buffer_len=10)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    camera = cv2.VideoCapture(args.device)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open camera {args.device}. Check the camera index or permissions."
        )

    try:
        with mp_hands.Hands(
            static_image_mode=args.use_static_image_mode,
            max_num_hands=2,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        ) as hands:
            while True:
                success, frame = camera.read()
                if not success:
                    print("Could not read a frame from the camera.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False
                results = hands.process(rgb_frame)
                rgb_frame.flags.writeable = True

                seen_hands = set()
                if results.multi_hand_landmarks:
                    handedness_list = results.multi_handedness or []

                    for index, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        handedness = "Hand"
                        if index < len(handedness_list):
                            handedness = handedness_list[index].classification[0].label

                        processed = preprocess_landmarks(
                            hand_landmarks, frame.shape[1], frame.shape[0]
                        )
                        gesture_id, confidence = classifier.predict(processed)
                        raw_name = labels[gesture_id] if 0 <= gesture_id < len(labels) else "Unknown"

                        hand_key = handedness if handedness not in seen_hands else f"{handedness}#{index}"
                        seen_hands.add(hand_key)
                        if hand_key not in smoothers:
                            smoothers[hand_key] = GestureSmoother(
                                window=args.window, min_votes=args.min_votes,
                                min_confidence=args.min_confidence)
                        stable_name = smoothers[hand_key].update(raw_name, confidence)

                        # stable_name is None while the model is unsure; "No_Gesture" means no command.
                        # Use `command` below to drive your robot / application.
                        command = stable_name if stable_name not in (None, "No_Gesture") else None
                        gesture_name = f"{stable_name or '...'} ({confidence:.0%})"

                        mp_draw.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                        )
                        draw_hand_info(frame, hand_landmarks, handedness, gesture_name)

                for key in list(smoothers):          # forget hands that left the frame
                    if key not in seen_hands:
                        smoothers[key].reset()

                fps = fps_calculator.get()
                cv2.putText(frame, f"FPS: {fps}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                            cv2.LINE_AA)
                cv2.imshow("Hand Gesture Recognition", frame)

                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
