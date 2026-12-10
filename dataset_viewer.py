
import csv
import cv2
import numpy as np

DATASET_PATH = "model/keypoint_classifier/keypoint_16class.csv"
LABEL_PATH = "model/keypoint_classifier/keypoint_16class_label.csv"

with open(LABEL_PATH, encoding="utf-8-sig") as f:
    labels = [line.strip() for line in f if line.strip()]

with open(DATASET_PATH, newline="") as f:
    rows = list(csv.reader(f))

samples = {i: [] for i in range(len(labels))}

for row_index, row in enumerate(rows):
    if len(row) != 43:
        continue

    try:
        class_id = int(row[0])
        coords = np.array(row[1:], dtype=float).reshape(21, 2)

        if class_id in samples:
            samples[class_id].append((row_index, coords))
    except (ValueError, IndexError):
        continue

current_class = 0
current_sample = 0


def draw_hand(coords):
    image = np.ones((600, 600, 3), dtype=np.uint8) * 255

    # Convert normalized coordinates to a 4:3 display space.
    points = coords.copy()
    points[:, 0] *= 4 / 3

    # Find the bounding box of the hand.
    min_x, min_y = points.min(axis=0)
    max_x, max_y = points.max(axis=0)

    width = max_x - min_x
    height = max_y - min_y

    # Automatically fit the entire hand with padding.
    available_space = 480
    scale = available_space / max(width, height, 0.001)

    points[:, 0] = (points[:, 0] - (min_x + max_x) / 2) * scale + 300
    points[:, 1] = (points[:, 1] - (min_y + max_y) / 2) * scale + 300

    points = points.astype(int)

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)
    ]

    for start, end in connections:
        cv2.line(image, tuple(points[start]),
                 tuple(points[end]), (0, 180, 0), 3)

    for point in points:
        cv2.circle(image, tuple(point), 6, (0, 0, 255), -1)

    return image



while True:
    class_samples = samples[current_class]

    if not class_samples:
        print("No samples for this class.")
        break

    current_sample = max(0, min(current_sample, len(class_samples) - 1))
    row_index, coords = class_samples[current_sample]

    image = draw_hand(coords)

    cv2.putText(
        image,
        f"{current_class}: {labels[current_class]}",
        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
    )

    cv2.putText(
        image,
        f"Sample {current_sample + 1}/{len(class_samples)}",
        (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
    )

    cv2.putText(
        image,
        f"CSV row: {row_index + 1}",
        (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
    )

    cv2.imshow("Gesture Dataset Inspector", image)

    key = cv2.waitKey(0) & 0xFF

    if key == 27:
        break
    elif key == ord('d'):
        current_sample += 1
    elif key == ord('a'):
        current_sample -= 1
    elif key == ord('w'):
        current_class = (current_class + 1) % len(labels)
        current_sample = 0
    elif key == ord('s'):
        current_class = (current_class - 1) % len(labels)
        current_sample = 0

cv2.destroyAllWindows()
