
from restaurant_manager import RestaurantManager

robot = RestaurantManager()

gestures = [
    "Mute",
    "Peace",
    "Three_Fingers",
    "Three_Fingers",
    "Thumbs_Up",
    "Peace",
    "Thumbs_Up",
    "Ok",
    "Palm"
]

for gesture in gestures:

    print(f"\nGesture: {gesture}")
    print("Response:", robot.handle_gesture(gesture))

    if robot.state == "APPROACHING":
        print(robot.robot_reached_customer())

print("\nFinal State:", robot.state)
print("Final Order:", robot.show_order())
