import time
import threading
import numpy as np
import mujoco, mujoco.viewer
import cv2
import mediapipe as mp
from app1 import load_labels, preprocess_landmarks, draw_hand_info
from gesture_smoother import GestureSmoother
from model import KeyPointClassifier

SCENE = r"C:\Users\hp\Downloads\Project_revised\Gesture_recording\mujoco_menagerie\unitree_g1\scene.xml"

GESTURES = [
    "Thumbs Up", "Thumbs Down", "Palm", "Peace", "Shaka",
    "Finger Gun", "OK", "I Love You", "Mute", "Side Palm",
]

# ---------- gesture -> action ----------
GESTURE_TO_ACTION = {
    "Thumbs Up":   "walk_forward",
    "Thumbs Down": "walk_backward",
    "Palm":        "stop",
    "Peace":       "wave",
    "Shaka":       "clap",
    "Finger Gun":  "surrender",
    "OK":          "salute",
    "I Love You":  "heart",
    "Mute":        "zip",
    "Side Palm":   "karate",
}

# ---------- terminal input (background thread) ----------
state = {"action": "stop", "quit": False, "tune": False, "print": False}

def match_gesture(raw):
    raw = raw.strip()
    if raw.isdigit() and 1 <= int(raw) <= len(GESTURES):
        return GESTURES[int(raw) - 1]
    for g in GESTURES:
        if raw.lower() == g.lower():
            return g
    return None

def input_loop():
    while not state["quit"]:
        try:
            raw = input("\nGesture (number/name | 'tune' | 'print' | 'q'): ")
        except EOFError:
            break
        cmd = raw.strip().lower()
        if cmd in ("q", "quit", "exit"):
            state["quit"] = True
            break
        if cmd == "tune":
            state["action"] = "stop"
            state["tune"] = True
            print("TUNE mode: arms are free. In the viewer press Shift+Tab, open 'Control', "
                  "and drag sliders. Type 'print' to output the pose.")
            continue
        if cmd == "print":
            state["print"] = True
            continue
        g = match_gesture(raw)
        if g is None:
            print("Invalid choice.")
            continue
        state["tune"] = False
        state["action"] = GESTURE_TO_ACTION[g]
        print(f"'{g}' -> {state['action']}")

# ---------- webcam gesture detector (runs in background) ----------
CAMERA_INDEX = 0
MIN_CONF, WINDOW, MIN_VOTES = 0.8, 7, 5    # same meaning as in your detector
MAX_HANDS = 1                              # one hand controls the robot
SHOW_PREVIEW = True

def _norm(s):
    return s.lower().replace("_", " ").replace("-", " ").strip()

NORM_TO_GESTURE = {_norm(g): g for g in GESTURES}

def camera_loop():
    labels = load_labels()
    classifier = KeyPointClassifier()

    label_norms = {_norm(l) for l in labels}
    print("[camera] model labels with no robot action:",
          [l for l in labels if _norm(l) not in NORM_TO_GESTURE and _norm(l) != "no gesture"])
    print("[camera] robot gestures missing from model labels:",
          [g for g in GESTURES if _norm(g) not in label_norms])

    camera = cv2.VideoCapture(CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        print("[camera] could not open the camera")
        return

    smoothers = {}
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    try:
        with mp_hands.Hands(static_image_mode=False, max_num_hands=MAX_HANDS,
                            min_detection_confidence=0.7,
                            min_tracking_confidence=0.5) as hands:
            while not state["quit"]:
                ok, frame = camera.read()
                if not ok:
                    print("[camera] could not read a frame")
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)

                seen = set()
                if results.multi_hand_landmarks:
                    handed = results.multi_handedness or []
                    for index, hl in enumerate(results.multi_hand_landmarks):
                        handedness = (handed[index].classification[0].label
                                      if index < len(handed) else "Hand")
                        processed = preprocess_landmarks(hl, frame.shape[1], frame.shape[0])
                        gid, conf = classifier.predict(processed)
                        raw = labels[gid] if 0 <= gid < len(labels) else "Unknown"

                        key = handedness if handedness not in seen else f"{handedness}#{index}"
                        seen.add(key)
                        if key not in smoothers:
                            smoothers[key] = GestureSmoother(
                                window=WINDOW, min_votes=MIN_VOTES, min_confidence=MIN_CONF)
                        stable = smoothers[key].update(raw, conf)

                        gesture = NORM_TO_GESTURE.get(_norm(stable)) if stable else None
                        if gesture and not state["tune"]:
                            action = GESTURE_TO_ACTION[gesture]
                            if action != state["action"]:
                                state["action"] = action
                                print(f"[camera] {gesture} -> {action}")

                        if SHOW_PREVIEW:
                            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                            draw_hand_info(frame, hl, handedness, f"{stable or '...'} ({conf:.0%})")

                for key in list(smoothers):
                    if key not in seen:
                        smoothers[key].reset()

                if SHOW_PREVIEW:
                    cv2.imshow("Gesture camera", frame)
                    if cv2.waitKey(1) & 0xFF == 27:      # Esc
                        state["quit"] = True
    finally:
        camera.release()
        cv2.destroyAllWindows()

print("Available gestures:")
for i, g in enumerate(GESTURES, 1):
    print(f"  {i}. {g}  ->  {GESTURE_TO_ACTION[g]}")



# ---------- load model ----------
model = mujoco.MjModel.from_xml_path(SCENE)
data = mujoco.MjData(model)
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)   # standing pose
mujoco.mj_forward(model, data)

def act_id(name):
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if i < 0:
        raise ValueError(f"Actuator '{name}' not found. Available: "
                         f"{[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, k) for k in range(model.nu)]}")
    return i

stand = np.zeros(model.nu)                       # standing targets
for i in range(model.nu):
    j = model.actuator_trnid[i, 0]
    stand[i] = data.qpos[model.jnt_qposadr[j]]

LEG = {s: {"hip":   act_id(f"{s}_hip_pitch_joint"),
           "knee":  act_id(f"{s}_knee_joint"),
           "ankle": act_id(f"{s}_ankle_pitch_joint")} for s in ("left", "right")}

ARM_PARTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
             "wrist_roll", "wrist_pitch", "wrist_yaw"]
ARM_IDX = [act_id(f"{s}_{p}_joint") for s in ("left", "right") for p in ARM_PARTS]

# ---------- arm poses ----------
# Convention: pitch negative = arm forward/up. Roll positive = arm outward
# (mirrored automatically for the right side). Elbow positive = bend.
def arm(side, sp=None, sr=None, sy=None, el=None, wr=None, wp=None, wy=None):
    m = 1.0 if side == "left" else -1.0
    out = {}
    for part, val, sign in (("shoulder_pitch", sp, 1), ("shoulder_roll", sr, m),
                            ("shoulder_yaw", sy, m), ("elbow", el, 1),
                            ("wrist_roll", wr, m), ("wrist_pitch", wp, 1),
                            ("wrist_yaw", wy, m)):
        if val is not None:
            out[f"{side}_{part}_joint"] = sign * val
    return out

def osc(t, hz):            # oscillates between 0 and 1
    return 0.5 + 0.5 * np.sin(2 * np.pi * hz * t)

WAVE_BASE = {
    "left_shoulder_pitch_joint": 0.00,
    "left_shoulder_roll_joint": 0.00,
    "left_shoulder_yaw_joint": 0.00,
    "left_elbow_joint": 0.00,
    "left_wrist_roll_joint": 0.00,
    "left_wrist_pitch_joint": 0.00,
    "left_wrist_yaw_joint": 0.00,
    "right_shoulder_pitch_joint": -0.76,
    "right_shoulder_roll_joint": 0.00,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": 0.00,
    "right_wrist_roll_joint": -1.16,
    "right_wrist_pitch_joint": 0.00,
    "right_wrist_yaw_joint": -0.74,
}

# Clap = blend between two full arm poses. Starting guesses below: hands in front
# of the chest, apart (OPEN) and touching (CLOSED). Replace with 'print' output
# from tune mode once you have the exact poses.
CLAP_OPEN   = {**arm("left",  sp=-0.8, sr=0.30, el=1.3),
               **arm("right", sp=-0.8, sr=0.30, el=1.3)}
CLAP_CLOSED = {**arm("left",  sp=-0.8, sr=-0.20, el=1.3),
               **arm("right", sp=-0.8, sr=-0.20, el=1.3)}
CLAP_HZ = 2.0

SURRENDER_POSE = {
    "left_shoulder_pitch_joint": -0.76,
    "left_shoulder_roll_joint": 0.01,
    "left_shoulder_yaw_joint": 0.00,
    "left_elbow_joint": -1.05,
    "left_wrist_roll_joint": 1.97,
    "left_wrist_pitch_joint": 0.00,
    "left_wrist_yaw_joint": 0.00,
    "right_shoulder_pitch_joint": -0.76,
    "right_shoulder_roll_joint": 0.00,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": -1.05,
    "right_wrist_roll_joint": -1.97,
    "right_wrist_pitch_joint": 0.00,
    "right_wrist_yaw_joint": 0.00,
}

OK_POSE = {   # "aww" pose
    "left_shoulder_pitch_joint": -0.50,
    "left_shoulder_roll_joint": 0.00,
    "left_shoulder_yaw_joint": 0.00,
    "left_elbow_joint": 1.06,
    "left_wrist_roll_joint": 1.05,
    "left_wrist_pitch_joint": -0.76,
    "left_wrist_yaw_joint": 0.00,
    "right_shoulder_pitch_joint": -0.50,
    "right_shoulder_roll_joint": 0.00,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": 1.06,
    "right_wrist_roll_joint": -1.03,
    "right_wrist_pitch_joint": -0.73,
    "right_wrist_yaw_joint": 0.00,
    "right_knee_joint": 2.09,
}

HEART_POSE = {
    "left_shoulder_pitch_joint": 0.00,
    "left_shoulder_roll_joint": 0.97,
    "left_shoulder_yaw_joint": 1.26,
    "left_elbow_joint": -0.43,
    "left_wrist_roll_joint": -1.95,
    "left_wrist_pitch_joint": -0.37,
    "left_wrist_yaw_joint": -1.08,
    "right_shoulder_pitch_joint": -1.45,
    "right_shoulder_roll_joint": -0.25,
    "right_shoulder_yaw_joint": 0.81,
    "right_elbow_joint": -0.06,
    "right_wrist_roll_joint": 0.00,
    "right_wrist_pitch_joint": -0.10,
    "right_wrist_yaw_joint": 0.03,
}

MUTE_POSE = {
    "left_shoulder_pitch_joint": -1.10,
    "left_shoulder_roll_joint": 0.00,
    "left_shoulder_yaw_joint": -0.71,
    "left_elbow_joint": -1.05,
    "left_wrist_roll_joint": 0.61,
    "left_wrist_pitch_joint": 0.00,
    "left_wrist_yaw_joint": 0.57,
    "right_shoulder_pitch_joint": -1.10,
    "right_shoulder_roll_joint": 0.00,
    "right_shoulder_yaw_joint": 0.71,
    "right_elbow_joint": -1.05,
    "right_wrist_roll_joint": -0.61,
    "right_wrist_pitch_joint": 0.00,
    "right_wrist_yaw_joint": -0.57,
}

KARATE_POSE = {
    "left_shoulder_pitch_joint": 0.63,
    "left_shoulder_roll_joint": 0.00,
    "left_shoulder_yaw_joint": 0.00,
    "left_elbow_joint": -0.69,
    "left_wrist_roll_joint": 0.00,
    "left_wrist_pitch_joint": 0.00,
    "left_wrist_yaw_joint": 0.00,
    "right_shoulder_pitch_joint": -0.24,
    "right_shoulder_roll_joint": -1.10,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": 1.62,
    "right_wrist_roll_joint": -0.26,
    "right_wrist_pitch_joint": -0.50,
    "right_wrist_yaw_joint": -1.61,
    "left_hip_pitch_joint": -0.20,
    "left_hip_roll_joint": 1.15,
    "left_hip_yaw_joint": 1.24,
    "left_knee_joint": 1.10,
    "right_hip_pitch_joint": 0.04,
    "right_hip_roll_joint": -0.44,
}

POSES = {
    "wave": lambda t: {**WAVE_BASE,
                   "right_wrist_pitch_joint": 0.0645 + 0.5975 * np.sin(2 * np.pi * 1.2 * t)},
    "clap": lambda t: {k: CLAP_OPEN[k] + osc(t, CLAP_HZ) * (CLAP_CLOSED[k] - CLAP_OPEN[k])
                       for k in CLAP_OPEN},
    "surrender": lambda t: SURRENDER_POSE,
    "salute": lambda t: OK_POSE,
    "heart":  lambda t: HEART_POSE,
    "zip":    lambda t: MUTE_POSE,
    "karate": lambda t: KARATE_POSE,
}

# ---------- motion settings ----------
FWD  = {"hip": -0.556, "knee": 0.536, "ankle": -0.05}  # front foot, heel first
BACK = {"hip":  0.25,  "knee": 0.25,  "ankle": -0.50}  # rear foot, flat
FREQ   = 1.0    # steps per second
LIFT   = 0.5    # extra knee bend so the swinging foot clears the floor
Z_DROP = 0.04   # how far the pelvis lowers while walking (m)
SPEED, ACCEL = 0.25, 0.5                   # m/s, m/s^2
ARM_TAU = 0.05                             # arm smoothing time (seconds)

base_z    = data.qpos[2]
base_quat = data.qpos[3:7].copy()
dt = model.opt.timestep

v, phase, t_action = 0.0, 0.0, 0.0
prev_action = state["action"]
cur = stand.copy()                         # smoothed arm targets
ARM_SET = set(ARM_IDX)
LEG_TAU = 0.15                             # fade time for leg joints set by a pose
leg_w   = np.zeros(model.nu)               # how strongly a pose overrides each leg joint
leg_val = np.zeros(model.nu)

def step_motion():
    global v, phase, t_action, prev_action, cur

    action = state["action"]
    if action != prev_action:
        t_action, prev_action = 0.0, action
    t_action += dt

    # ----- legs / walking -----
    target_v = {"walk_forward": SPEED, "walk_backward": -SPEED}.get(action, 0.0)
    max_dv = ACCEL * dt
    v += float(np.clip(target_v - v, -max_dv, max_dv))
    amp = min(abs(v) / SPEED, 1.0)
    phase += 2 * np.pi * FREQ * dt * (1.0 if v >= 0 else -1.0)

    if not state["tune"]:
        ctrl = stand.copy()
        for side, offset in (("left", 0.0), ("right", np.pi)):
            p = phase + offset
            w = 0.5 - 0.5 * np.cos(p)              # 0 = leg back, 1 = leg forward
            lift = LIFT * max(0.0, np.sin(p))      # only while swinging forward
            hip   = BACK["hip"]   + w * (FWD["hip"]   - BACK["hip"])
            knee  = BACK["knee"]  + w * (FWD["knee"]  - BACK["knee"])  + lift
            ankle = BACK["ankle"] + w * (FWD["ankle"] - BACK["ankle"]) - lift
            for key, val in (("hip", hip), ("knee", knee), ("ankle", ankle)):
                i = LEG[side][key]
                ctrl[i] = stand[i] + amp * (val - stand[i])

        # ----- arms (and any leg joints a pose sets) -----
        target = stand.copy()
        leg_over = {}
        if action in POSES:
            for name, val in POSES[action](t_action).items():
                i = act_id(name)
                if i in ARM_SET:
                    target[i] = val
                else:
                    leg_over[i] = val
        cur += (target - cur) * (1.0 - np.exp(-dt / ARM_TAU))
        for i in ARM_IDX:
            ctrl[i] = cur[i]
        k = 1.0 - np.exp(-dt / LEG_TAU)
        for i in range(model.nu):
            if i in ARM_SET:
                continue
            if i in leg_over:
                leg_val[i] = leg_over[i]
            leg_w[i] += ((1.0 if i in leg_over else 0.0) - leg_w[i]) * k
            if leg_w[i] > 1e-3:
                ctrl[i] = (1.0 - leg_w[i]) * ctrl[i] + leg_w[i] * leg_val[i]
        data.ctrl[:] = ctrl

    # hold the pelvis upright; velocity moves it forward/backward
    data.qpos[2]   = base_z - Z_DROP * amp
    data.qpos[3:7] = base_quat
    data.qvel[0:3] = [v, 0.0, 0.0]
    data.qvel[3:6] = 0.0

    if state["print"]:
        state["print"] = False
        print("\nCurrent pose (paste into POSES; leg joints listed only if moved from standing):")
        for i in ARM_IDX:
            print(f'    "{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)}": {data.ctrl[i]:.2f},')
        for i in range(model.nu):
            if i not in ARM_SET and abs(data.ctrl[i] - stand[i]) > 0.02:
                print(f'    "{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)}": {data.ctrl[i]:.2f},')

# ---------- run ----------
threading.Thread(target=input_loop, daemon=True).start()
threading.Thread(target=camera_loop, daemon=True).start()   # this line was missing

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = 1
    viewer.cam.distance = 3.0
    while viewer.is_running() and not state["quit"]:
        step_motion()
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(dt)

state["quit"] = True    # makes the camera thread stop when the viewer closes