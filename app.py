import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp

from model import KeyPointClassifier
from utils import CvFpsCalc


ROOT = Path(__file__).resolve().parent
LABEL_PATH = ROOT / "model" / "keypoint_classifier" / "keypoint_9class_label.csv"


def get_args():
    parser = argparse.ArgumentParser(description="Real-time static hand gesture recognition")
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=960, help="Camera frame width")
    parser.add_argument("--height", type=int, default=540, help="Camera frame height")
    parser.add_argument("--use_static_image_mode", action="store_true",
                        help="Run MediaPipe in static-image mode")
    parser.add_argument("--min_detection_confidence", type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence", type=float, default=0.5)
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

                if results.multi_hand_landmarks:
                    handedness_list = results.multi_handedness or []

                    for index, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        handedness = "Hand"
                        if index < len(handedness_list):
                            handedness = handedness_list[index].classification[0].label

                        processed = preprocess_landmarks(
                            hand_landmarks, frame.shape[1], frame.shape[0]
                        )
                        gesture_id = classifier(processed)

                        if 0 <= gesture_id < len(labels):
                            gesture_name = labels[gesture_id]
                        else:
                            gesture_name = "Unknown"

                        mp_draw.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                        )
                        draw_hand_info(frame, hand_landmarks, handedness, gesture_name)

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
