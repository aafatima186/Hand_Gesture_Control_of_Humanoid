import argparse
import csv
import os
import time
from pathlib import Path

import cv2
import mediapipe as mp

from app import preprocess_landmarks

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model" / "keypoint_classifier"
OLD_LABELS = MODEL_DIR / "keypoint_16class_label.csv"
NEW_LABELS = MODEL_DIR / "keypoint_17class_label.csv"
NO_GESTURE = "No_Gesture"
N_VALUES = 42
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_or_make_labels():
    if NEW_LABELS.exists():
        src = NEW_LABELS
    else:
        src = OLD_LABELS
    with src.open("r", encoding="utf-8-sig", newline="") as f:
        labels = [row[0].strip() for row in csv.reader(f) if row]
    if NO_GESTURE not in labels:
        labels.append(NO_GESTURE)
    if not NEW_LABELS.exists():
        NEW_LABELS.write_text("\n".join(labels) + "\n", encoding="utf-8")
        print(f"Created {NEW_LABELS.name} with {len(labels)} classes")
    return labels


def read_counts(csv_path, person):
    """Return {class_id: samples by this person} and {class_id: samples by everyone}."""
    mine, total = {}, {}
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                if len(row) != 1 + N_VALUES + 2:
                    continue
                cid = int(row[0])
                total[cid] = total.get(cid, 0) + 1
                if row[-2] == person:
                    mine[cid] = mine.get(cid, 0) + 1
    return mine, total


def append_sample(csv_path, class_id, values, person, session):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = False
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) not in (b"\n", b"\r")
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        if needs_newline:
            f.write("\n")
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([class_id, *values, person, session])
        f.flush()
        os.fsync(f.fileno())


def delete_last_rows(csv_path, k):
    with csv_path.open(encoding="utf-8", newline="") as f:
        lines = f.readlines()
    keep = lines[:-k] if k < len(lines) else []
    tmp = csv_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.writelines(keep)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, csv_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="a different name for every person who records")
    ap.add_argument("--session", default="s1", help="s1, s2... change it when the light or place changes")
    ap.add_argument("--target", type=int, default=150, help="samples per gesture for this person")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--interval", type=float, default=0.1, help="seconds between saved samples")
    ap.add_argument("--min_detection_confidence", type=float, default=0.7)
    ap.add_argument("--min_tracking_confidence", type=float, default=0.5)
    ap.add_argument("--out", default=str(MODEL_DIR / "keypoint_new.csv"))
    args = ap.parse_args()

    person = args.person.strip().replace(" ", "_").replace(",", "")
    session = args.session.strip().replace(" ", "_").replace(",", "")
    out_path = Path(args.out)
    labels = load_or_make_labels()
    mine, total = read_counts(out_path, person)
    cur = next((i for i in range(len(labels)) if mine.get(i, 0) < args.target), 0)
    print(f"Recording as '{person}', session '{session}'. Gestures: {len(labels)}")

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    camera = cv2.VideoCapture(args.device)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {args.device}.")

    recording = False
    last_save = 0.0
    run_rows = 0
    message = ""
    try:
        with mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                            min_detection_confidence=args.min_detection_confidence,
                            min_tracking_confidence=args.min_tracking_confidence) as hands:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read a frame from the camera.")
                    break
                frame = cv2.flip(frame, 1)  # same mirroring as app.py
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)
                rgb.flags.writeable = True

                n_hands = 0
                if results.multi_hand_landmarks:
                    n_hands = len(results.multi_hand_landmarks)
                    for hl in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

                    now = time.perf_counter()
                    if recording and now - last_save >= args.interval:
                        values = preprocess_landmarks(results.multi_hand_landmarks[0],
                                            frame.shape[1], frame.shape[0])
                        append_sample(out_path, cur, values, person, session)
                        mine[cur] = mine.get(cur, 0) + 1
                        total[cur] = total.get(cur, 0) + 1
                        run_rows += 1
                        last_save = now
                        if mine[cur] >= args.target:
                            recording = False
                            message = f"{labels[cur]} reached {args.target} - press N for the next gesture"

                state = "REC" if recording else "paused"
                color = (0, 0, 255) if recording else (255, 255, 255)
                cv2.putText(frame, f"{labels[cur]}  {mine.get(cur, 0)}/{args.target}  [{state}]  hands: {n_hands}",
                            (10, 30), FONT, 0.7, color, 2)
                cv2.putText(frame, "SPACE rec/stop  N/P gesture  U undo 20  ESC quit",
                            (10, 58), FONT, 0.55, (255, 255, 255), 1)
                cv2.putText(frame, message, (10, 84), FONT, 0.55, (0, 255, 255), 1)
                for i, name in enumerate(labels):
                    c = (0, 255, 255) if i == cur else (200, 200, 200)
                    cv2.putText(frame, f"{'>' if i == cur else ' '} {i} {name} {mine.get(i, 0)}",
                                (frame.shape[1] - 230, 24 + 20 * i), FONT, 0.5, c, 1)
                cv2.imshow("keypoint recorder", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key == ord("n"):
                    cur, recording, message = (cur + 1) % len(labels), False, ""
                elif key == ord("p"):
                    cur, recording, message = (cur - 1) % len(labels), False, ""
                elif key == 32:
                    recording = not recording
                    message = ""
                elif key == ord("u") and run_rows > 0:
                    k = min(20, run_rows)
                    delete_last_rows(out_path, k)
                    run_rows -= k
                    mine, total = read_counts(out_path, person)
                    recording = False
                    message = f"deleted last {k} samples"
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print("Samples per gesture for", person, ":", {labels[i]: mine.get(i, 0) for i in range(len(labels))})
    print("Saved in:", out_path)


if __name__ == "__main__":
    main()
