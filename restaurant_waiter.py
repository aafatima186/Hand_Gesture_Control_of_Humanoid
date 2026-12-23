
import time
import cv2
import mujoco
import mujoco.viewer
import mediapipe as mp

from pathlib import Path

from app1 import (
    get_args,
    load_labels,
    preprocess_landmarks,
    draw_hand_info
)

from model import KeyPointClassifier
from gesture_smoother import GestureSmoother
from restaurant_manager import RestaurantManager


# -----------------------------
# RESTAURANT LOCATIONS
# -----------------------------

SERVICE_COUNTER = (-1.8, 0.0)
CUSTOMER_TABLE = (0.0, 0.0)
KITCHEN = (0.0, 2.1)


# -----------------------------
# ROBOT NAVIGATION
# -----------------------------

def move_robot(
    model,
    data,
    viewer,
    target_x,
    target_y,
    steps=150,
    carried_food=None
):

    start_x = data.qpos[0]
    start_y = data.qpos[1]

    for i in range(steps + 1):

        if not viewer.is_running():
            return

        t = i / steps
        smooth_t = 3 * t**2 - 2 * t**3

        data.qpos[0] = (
            start_x + (target_x - start_x) * smooth_t
        )

        data.qpos[1] = (
            start_y + (target_y - start_y) * smooth_t
        )

        # Keep collected food attached to the tray
        if carried_food:

            for item, mocap_id, offset_x, offset_y in carried_food:

                data.mocap_pos[mocap_id] = [
                    data.qpos[0] + 0.32 + offset_x,
                    data.qpos[1] + offset_y,
                    data.qpos[2] + 0.32 + 0.025 + 0.04
                ]

        mujoco.mj_forward(model, data)

        viewer.sync()
        time.sleep(0.02)


# -----------------------------
# FOOD PICKUP AND PLACEMENT
# -----------------------------

FOOD_BODIES = {
    "Burger": "food_burger",
    "Pizza": "food_pizza",
    "Sandwich": "food_sandwich",
    "Pasta": "food_pasta"
}


def get_food_body_ids(model):

    food_ids = {}

    for item, body_name in FOOD_BODIES.items():

        body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            body_name
        )

        if body_id == -1:
            raise ValueError(
                f"Food body not found: {body_name}"
            )

        mocap_id = model.body_mocapid[body_id]

        if mocap_id == -1:
            raise ValueError(
                f"{body_name} is not a mocap body."
            )

        food_ids[item] = mocap_id

    return food_ids


# -----------------------------
# PLACE FOOD ON TRAY
# -----------------------------

def place_food_on_tray(
    model,
    data,
    robot,
    food_ids
):

    tray_positions = {
        "Burger": (-0.22, -0.12),
        "Pizza": (0.22, -0.12),
        "Sandwich": (-0.22, 0.12),
        "Pasta": (0.22, 0.12)
    }

    carried_food = []

    print("\nCollecting ordered food...")

    for item, quantity in robot.order.items():

        if item not in food_ids:

            print(f"Food model not available: {item}")
            continue

        mocap_id = food_ids[item]

        offset_x, offset_y = tray_positions[item]

        # Move food onto the serving tray
        data.mocap_pos[mocap_id] = [
            data.qpos[0] + 0.32 + offset_x,
            data.qpos[1] + offset_y,
            data.qpos[2] + 0.32 + 0.025 + 0.04
        ]

        carried_food.append(
            (item, mocap_id, offset_x, offset_y)
        )

        print(
            f"{item} placed on tray. Quantity: {quantity}"
        )

    mujoco.mj_forward(model, data)

    return carried_food


# -----------------------------
# PLACE FOOD ON CUSTOMER TABLE
# -----------------------------

def place_food_on_customer_table(
    data,
    carried_food
):

    # Customer table centre = (1.0, 0.0)
    # Tabletop height = 0.84

    table_positions = {
        "Burger": (0.78, -0.18),
        "Pizza": (1.22, -0.18),
        "Sandwich": (0.78, 0.18),
        "Pasta": (1.22, 0.18)
    }

    print("\nPlacing food on customer table...")

    for item, mocap_id, offset_x, offset_y in carried_food:

        x, y = table_positions[item]

        data.mocap_pos[mocap_id] = [
            x,
            y,
            0.90
        ]

        print(f"{item} placed on customer table.")


# -----------------------------
# MAIN APPLICATION
# -----------------------------

def main():

    args = get_args()

    labels = load_labels()
    classifier = KeyPointClassifier()

    print("\n========== MODEL CHECK ==========")
    print("Number of labels:", len(labels))
    print("Model output classes:", classifier.num_classes)
    print("Labels:", labels)
    print("================================")

    robot = RestaurantManager()

    smoothers = {}

    # Food currently being carried by the robot
    carried_food = []

    # -----------------------------
    # LOAD MUJOCO ENVIRONMENT
    # -----------------------------

    ROOT = Path(__file__).resolve().parent

    SCENE_PATH = (
        ROOT
        / "mujoco_menagerie"
        / "unitree_g1"
        / "scene_restaurant.xml"
    )

    model = mujoco.MjModel.from_xml_path(
        str(SCENE_PATH)
    )

    data = mujoco.MjData(model)

    food_ids = get_food_body_ids(model)

    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    # -----------------------------
    # GET MENU AND TRAY GEOM IDS
    # -----------------------------

    menu_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "restaurant_menu"
    )

    tray_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "serving_tray"
    )

    if menu_id == -1:
        raise ValueError(
            "restaurant_menu geom not found in XML!"
        )

    if tray_id == -1:
        raise ValueError(
            "serving_tray geom not found in XML!"
        )

    # Hide menu and tray at startup
    model.geom_rgba[menu_id, 3] = 0.0
    model.geom_rgba[tray_id, 3] = 0.0

    mujoco.mj_forward(model, data)

    print("Menu and tray visibility initialized.")

    # -----------------------------
    # OPEN WEBCAM
    # -----------------------------

    camera = cv2.VideoCapture(args.device)

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        args.width
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        args.height
    )

    if not camera.isOpened():
        raise RuntimeError(
            "Could not open webcam."
        )

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    # Prevent repeated execution while holding a gesture
    gesture_armed = True

    print("\nSMART RESTAURANT WAITER STARTED")
    print("Press ESC to exit.")

    try:

        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence
        ) as hands:

            with mujoco.viewer.launch_passive(
                model,
                data
            ) as viewer:

                while viewer.is_running():

                    success, frame = camera.read()

                    if not success:
                        break

                    frame = cv2.flip(frame, 1)

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    rgb.flags.writeable = False

                    results = hands.process(rgb)

                    rgb.flags.writeable = True

                    if results.multi_hand_landmarks:

                        hand = results.multi_hand_landmarks[0]

                        processed = preprocess_landmarks(
                            hand,
                            frame.shape[1],
                            frame.shape[0]
                        )

                        gesture_id, confidence = classifier.predict(
                            processed
                        )

                        raw_name = labels[gesture_id]

                        # -----------------------------
                        # GESTURE SMOOTHER
                        # -----------------------------

                        if "customer" not in smoothers:

                            smoothers["customer"] = GestureSmoother(
                                window=7,
                                min_votes=5,
                                hold_votes=3,
                                min_confidence=0.8
                            )

                        stable_name = smoothers["customer"].update(
                            raw_name,
                            confidence
                        )

                        # Release gesture only when No_Gesture detected
                        if stable_name == "No_Gesture":
                            gesture_armed = True

                        # -----------------------------
                        # EXECUTE GESTURE ONCE
                        # -----------------------------

                        if (
                            stable_name is not None
                            and stable_name != "No_Gesture"
                            and gesture_armed
                        ):

                            gesture_armed = False

                            old_state = robot.state

                            response = robot.handle_gesture(
                                stable_name
                            )

                            print("\nGesture:", stable_name)
                            print("Response:", response)
                            print("State:", robot.state)

                            # -----------------------------
                            # SHOW MENU AFTER PEACE
                            # -----------------------------

                            if (
                                old_state == "AT_CUSTOMER"
                                and robot.state == "MENU_PRESENTED"
                            ):

                                model.geom_rgba[menu_id] = [
                                    1, 1, 1, 1
                                ]

                                mujoco.mj_forward(
                                    model,
                                    data
                                )

                                viewer.sync()

                                print(
                                    "Restaurant menu is now visible."
                                )

                            # -----------------------------
                            # CUSTOMER APPROACH
                            # -----------------------------

                            if (
                                old_state == "STANDBY"
                                and robot.state == "APPROACHING"
                            ):

                                move_robot(
                                    model,
                                    data,
                                    viewer,
                                    *CUSTOMER_TABLE
                                )

                                print(
                                    robot.robot_reached_customer()
                                )

                            # -----------------------------
                            # FOOD DELIVERY
                            # -----------------------------

                            elif (
                                old_state == "ORDER_CONFIRMED"
                                and robot.state == "SERVING"
                            ):

                                # Move to kitchen
                                print("\nMoving to kitchen...")

                                move_robot(
                                    model,
                                    data,
                                    viewer,
                                    *KITCHEN
                                )

                                # Show serving tray
                                model.geom_rgba[tray_id] = [
                                    0.18, 0.20, 0.23, 1
                                ]

                                mujoco.mj_forward(
                                    model,
                                    data
                                )

                                viewer.sync()

                                print("Serving tray is ready.")

                                # Collect ordered food
                                carried_food = place_food_on_tray(
                                    model,
                                    data,
                                    robot,
                                    food_ids
                                )

                                viewer.sync()

                                time.sleep(2)

                                # Move to customer with food
                                print("\nMoving to customer...")

                                move_robot(
                                    model,
                                    data,
                                    viewer,
                                    *CUSTOMER_TABLE,
                                    carried_food=carried_food
                                )

                                # Place food on customer table
                                place_food_on_customer_table(
                                    data,
                                    carried_food
                                )

                                mujoco.mj_forward(
                                    model,
                                    data
                                )

                                viewer.sync()

                                time.sleep(2)

                                print(
                                    robot.robot_finished_serving()
                                )

                            # -----------------------------
                            # RETURN TO SERVICE COUNTER
                            # -----------------------------

                            elif (
                                old_state == "AT_CUSTOMER"
                                and robot.state == "RETURNING"
                            ):

                                move_robot(
                                    model,
                                    data,
                                    viewer,
                                    *SERVICE_COUNTER
                                )

                                print(
                                    robot.robot_reached_counter()
                                )

                        # -----------------------------
                        # DISPLAY RECOGNIZED GESTURE
                        # -----------------------------

                        gesture_display = (
                            stable_name
                            if stable_name
                            else "Detecting..."
                        )

                        mp_draw.draw_landmarks(
                            frame,
                            hand,
                            mp_hands.HAND_CONNECTIONS
                        )

                        draw_hand_info(
                            frame,
                            hand,
                            "Customer",
                            f"{gesture_display} ({confidence:.0%})"
                        )

                    else:

                        smoothers.clear()
                        gesture_armed = True

                    # -----------------------------
                    # DISPLAY RESTAURANT STATE
                    # -----------------------------

                    cv2.putText(
                        frame,
                        f"State: {robot.state}",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    cv2.imshow(
                        "Smart Restaurant Waiter",
                        frame
                    )

                    if cv2.waitKey(1) & 0xFF == 27:
                        break

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("\nRestaurant application closed.")


if __name__ == "__main__":
    main()
