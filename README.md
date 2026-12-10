# Custom Hand Gesture Recognition

A real-time webcam application that recognizes 16 static hand gestures using **MediaPipe Hands** for landmark detection and a custom **TensorFlow Lite MLP classifier** for classification.

This project recognizes static hand poses. It does not include the separate point-history / movement gesture classifier from the original project.

## Gestures

| ID | Gesture | ID | Gesture |
|---:|---|---:|---|
| 0 | Palm | 8 | Finger_Gun |
| 1 | Thumbs_Up | 9 | Ok |
| 2 | Thumbs_Down | 10 | Cupped_Hand |
| 3 | Peace | 11 | I_Love_You |
| 4 | Shaka | 12 | Point |
| 5 | Pinky | 13 | Mute |
| 6 | Three_Fingers | 14 | Pinch |
| 7 | Four_Fingers | 15 | Side_Palm |

## Requirements

- Python 3.12
- A webcam
- The packages listed in `requirements.txt`

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

From the project root:

```powershell
python app.py
```

Press **ESC** to close the webcam window.

Optional camera and detection settings:

```powershell
python app.py --device 0 --width 960 --height 540 --min_detection_confidence 0.7 --min_tracking_confidence 0.5
```

## Project structure

```text
hand-gesture-recognition/
├── app.py
├── dataset_viewer.py
├── train_model.ipynb
├── requirements.txt
├── requirements-training.txt
├── LICENSE
├── model/
│   ├── __init__.py
│   └── keypoint_classifier/
│       ├── __init__.py
│       ├── keypoint_classifier.py
│       ├── keypoint_16class.csv
│       ├── keypoint_16class_label.csv
│       ├── keypoint_classifier_16class.keras
│       └── keypoint_classifier_16class.tflite
└── utils/
    ├── __init__.py
    └── cvfpscalc.py
```

## How it works

1. MediaPipe detects the hand and returns 21 landmarks.
2. The app converts the landmark coordinates into the same 42-value normalized representation used during training.
3. The TensorFlow Lite model predicts one of the 16 gesture classes.
4. The predicted label and hand landmarks are drawn on the webcam frame.

The classifier is a feed-forward neural network (MLP), not an LSTM. The `.tflite` file is used for webcam inference; the `.keras` file is retained for training and model editing.

## Retraining

Install the additional training dependencies:

```powershell
pip install -r requirements-training.txt
```

Open `train_model.ipynb` from the project root and run its cells in order. It trains from `model/keypoint_classifier/keypoint_16class.csv` and exports the TensorFlow Lite model to `model/keypoint_classifier/keypoint_classifier_16class.tflite`.

The CSV contains 1,882 samples with 42 landmark features per sample, plus the class ID in the first column.

## Inspecting the dataset

Run:

```powershell
python dataset_viewer.py
```

Controls:
- `D`: next sample
- `A`: previous sample
- `W`: next gesture class
- `S`: previous gesture class
- `ESC`: close

## Attribution and license

This project is based on the MediaPipe hand-gesture-recognition project by [Kazuhito Takahashi](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe), with reference to the English translation by [Nikita Kiselov](https://github.com/kinivi/hand-gesture-recognition-mediapipe).

The upstream project is distributed under the Apache License 2.0. See [LICENSE](LICENSE).
