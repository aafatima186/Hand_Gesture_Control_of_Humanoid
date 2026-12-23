# Smart Restaurant Waiter Using Hand Gesture Recognition and MuJoCo

## Project Overview

The **Smart Restaurant Waiter** is a simulation-based project that demonstrates how a humanoid robot can interact with customers in a restaurant using hand gestures.

The system uses computer vision and machine learning to recognize hand gestures through a webcam. Based on the recognized gestures, the robot performs different restaurant operations, including approaching customers, presenting the menu, taking orders, collecting food from the kitchen, and delivering orders.

The robot and restaurant environment are simulated using **MuJoCo**, with a Unitree G1 humanoid robot model.

## Objectives

- Develop a contactless restaurant ordering system using hand gestures.
- Recognize customer gestures through a webcam.
- Simulate a humanoid robot performing waiter operations.
- Display a restaurant menu when requested by the customer.
- Manage customer orders and confirmations.
- Simulate food collection and delivery using a serving tray.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam input and image processing |
| MediaPipe | Hand landmark detection |
| TensorFlow Lite | Hand gesture classification |
| MuJoCo | Robot and restaurant simulation |
| Unitree G1 | Humanoid robot model |

## Project Features

### 1. Hand Gesture Recognition

The system captures live video through a webcam and uses MediaPipe to detect hand landmarks.

These landmarks are processed and passed to a trained hand gesture classification model.

A gesture smoother is also implemented to reduce incorrect or unstable predictions.

Current smoothing configuration:

- Window size: 7
- Minimum votes: 5
- Hold votes: 3
- Minimum confidence: 0.8

### 2. Gesture-Based Restaurant Interaction

The system uses recognized gestures to control restaurant operations.

| Hand Gesture | Restaurant Action |
|---|---|
| Mute | Request waiter service / Select Burger |
| Peace | Present restaurant menu / Select Pizza |
| Three Fingers | Start order-taking / Select Sandwich |
| Four Fingers | Request water / Select Pasta |
| Thumbs Up | Confirm selected food |
| Thumbs Down | Cancel selected food |
| OK | Submit the order |
| Palm | Confirmed order: send robot to kitchen |
| Shaka | Return to service counter |
| I Love You | Request human assistance |
| Side Palm | Emergency stop request |

**Note:** Some gestures have different actions depending on the current restaurant state. For example, Mute requests service when the robot is idle but selects Burger during order-taking.

### 3. Restaurant Environment in MuJoCo

The restaurant environment is designed using MuJoCo XML files.

It includes:

- Unitree G1 humanoid robot.
- Customer table.
- Customer model.
- Kitchen counter.
- Service counter.
- Restaurant menu.
- Food objects.
- Serving tray.

The restaurant scene is loaded through `scene_restaurant.xml`, which includes the robot model defined in `g1_restaurant.xml`.

### 4. Menu Presentation

A restaurant menu is displayed on the customer's table.

The menu contains four food items:

1. Burger
2. Pizza
3. Sandwich
4. Pasta

When the customer performs the Peace gesture, the menu becomes visible in the MuJoCo simulation.

### 5. Order Management

The `RestaurantManager` class manages the restaurant interaction states and customer orders.

The system supports:

- Selecting food items.
- Maintaining order quantities.
- Confirming selected items.
- Cancelling selections.
- Submitting the final order.
- Handling customer assistance and emergency-stop requests.

An order is submitted using the OK gesture after the latest selection has been confirmed.

### 6. Food Collection and Delivery

After an order is confirmed, the robot:

1. Moves towards the kitchen counter.
2. Makes the serving tray visible.
3. Collects the food items included in the order.
4. Places the selected food objects on the tray.
5. Moves towards the customer table while carrying the food.
6. Places the food objects on the customer's table.

Food objects are represented as MuJoCo mocap bodies. Their positions are updated through Python to simulate collection, transportation, and delivery.

## Restaurant Workflow

```text
Customer Requests Service
          |
          v
Robot Approaches Customer
          |
          v
Customer Presents Peace Gesture
          |
          v
Restaurant Menu Appears
          |
          v
Customer Starts Order-Taking
          |
          v
Customer Selects Food
          |
          v
Customer Confirms Selection
          |
          v
Customer Submits Order
          |
          v
Robot Moves to Kitchen
          |
          v
Food Placed on Serving Tray
          |
          v
Robot Moves to Customer
          |
          v
Food Placed on Customer Table
          |
          v
Robot Waits for Next Interaction
```

The trained classifier model and its supporting files are also required in their respective project directories.

## Installation and Setup

### 1. Clone or Download the Project

Download the project repository and open the `Gesture_recording` folder in Visual Studio Code.

### 2. Set Up Python Environment

Create or activate a Python environment containing the required dependencies.

Main packages used:

```bash
pip install opencv-python
pip install mediapipe
pip install mujoco
pip install tensorflow
```

Other dependencies required by the existing classifier and application should also be installed.

### 3. Check Project Files

Make sure the following files are available:

- `restaurant_waiter.py`
- `restaurant_manager.py`
- `app1.py`
- `gesture_smoother.py`
- Trained gesture classification model files
- `scene_restaurant.xml`
- `g1_restaurant.xml`
- Robot mesh assets
- Restaurant menu texture
- Food object definitions

### 4. Run the Application

Activate the Python environment and navigate to the `Gesture_recording` directory.

Run:

```bash
python restaurant_waiter.py
```

The webcam window and MuJoCo simulation will open.

Use the webcam to perform the supported hand gestures and interact with the simulated restaurant.

Press **ESC** to close the application.

## Current Implementation Status

| Component | Status |
|---|---|
| Webcam integration | Implemented |
| MediaPipe hand detection | Implemented |
| Gesture classification | Implemented |
| Gesture smoothing | Implemented |
| Restaurant environment | Implemented |
| Unitree G1 model integration | Implemented |
| Customer interaction | Implemented |
| Menu presentation | Implemented |
| Order management | Implemented |
| Food object representation | Implemented |
| Food collection simulation | Implemented |
| Food transportation simulation | Implemented |
| Food placement on customer table | Implemented |

## Current Limitations

- Robot navigation is currently simulated by interpolating the robot's root position rather than implementing actual articulated walking.
- Food collection and transportation are visual simulations using MuJoCo mocap objects, not physical grasping.
- The serving tray is attached to the robot's pelvis rather than being held by articulated hands.
- Multiple quantities of the same food are tracked in the order, but currently only one visual food object per food type is transported.
- Emergency stop is currently implemented as a software-level request, not a hardware emergency stop.

## Future Improvements

- Implement articulated robot walking and more realistic navigation.
- Add arm and hand movements for realistic food pickup and placement.
- Attach the serving tray to the robot's hands.
- Support multiple visual instances of the same food item.
- Improve food object positioning and alignment on the serving tray and customer table.
- Add more menu items and restaurant interactions.
- Improve gesture recognition reliability under different lighting conditions.

## Conclusion

The Smart Restaurant Waiter project demonstrates the integration of computer vision, hand gesture recognition, machine learning, and humanoid robot simulation in a restaurant environment.

It provides a contactless interaction system in which customers can request service, view a menu, place orders, and receive food through hand gestures. The project establishes a foundation for developing more realistic autonomous restaurant service robots.
