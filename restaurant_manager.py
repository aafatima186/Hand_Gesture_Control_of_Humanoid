
class RestaurantManager:

    def __init__(self):
        self.state = "STANDBY"

        # Menu selection gestures
        # Menu selection gestures
        self.menu = {
            "Mute": "Burger",
            "Peace": "Pizza",
            "Three_Fingers": "Sandwich",
            "Four_Fingers": "Pasta"
        }

        self.order = {}
        self.last_selected_item = None
        self.last_item_confirmed = False

        self.paused = False
        self.emergency_stop = False

    def handle_gesture(self, gesture):

        # Emergency stop has priority
        if gesture == "Side_Palm":
            self.emergency_stop = True
            self.paused = True
            return "EMERGENCY STOP REQUESTED!"

        if self.emergency_stop:
            return "Emergency stop active. Reset required."

        if self.paused:
            return "Robot is paused."

        # 1. STANDBY
        if self.state == "STANDBY":

            if gesture == "Mute":
                self.state = "APPROACHING"
                return "Approaching customer."

            return "Waiting at service counter."

        # 2. APPROACHING
        elif self.state == "APPROACHING":
            return "Moving towards customer."

        # 3. AT CUSTOMER
        elif self.state == "AT_CUSTOMER":

            if gesture == "Peace":
                self.state = "MENU_PRESENTED"
                return "Presenting menu."

            elif gesture == "Four_Fingers":
                return "Water requested."

            elif gesture == "I_Love_You":
                return "Human assistance requested."

            elif gesture == "Shaka":
                self.state = "RETURNING"
                return "Returning to service counter."

            return "Waiting for customer."

        # 4. MENU PRESENTED
        elif self.state == "MENU_PRESENTED":

            if gesture == "Three_Fingers":
                self.state = "ORDER_TAKING"
                self.order = {}
                self.last_selected_item = None
                self.last_item_confirmed = False
                return "Order-taking mode started."

            elif gesture == "Shaka":
                self.state = "RETURNING"
                return "Returning to service counter."

            return "Menu is displayed. Waiting for order."

        # 5. ORDER TAKING
        elif self.state == "ORDER_TAKING":

            # Select menu item
            if gesture in self.menu:

                item = self.menu[gesture]

                self.order[item] = self.order.get(item, 0) + 1

                self.last_selected_item = item
                self.last_item_confirmed = False

                return f"{item} added. Quantity: {self.order[item]}"

            # Confirm latest selection
            elif gesture == "Thumbs_Up":

                if self.last_selected_item is None:
                    return "No item selected yet."

                self.last_item_confirmed = True
                return f"{self.last_selected_item} confirmed."

            # Cancel latest selection
            elif gesture == "Thumbs_Down":

                if self.last_selected_item is None:
                    return "No item to cancel."

                item = self.last_selected_item

                self.order[item] -= 1

                if self.order[item] == 0:
                    del self.order[item]

                self.last_selected_item = None
                self.last_item_confirmed = False

                return f"Latest selection of {item} cancelled."

            # Submit complete order
            elif gesture == "Ok":

                if not self.order:
                    return "Order is empty."

                if not self.last_item_confirmed:
                    return "Please confirm the latest item first."

                self.state = "ORDER_CONFIRMED"
                return f"Order submitted: {self.order}"

            return "Select an item, confirm, cancel, or finish order."

        # 6. ORDER CONFIRMED
        elif self.state == "ORDER_CONFIRMED":

            if gesture == "Palm":
                self.state = "SERVING"
                return "Going to kitchen to collect food."

            return "Order confirmed. Waiting to serve."

        # 7. SERVING
        elif self.state == "SERVING":
            return "Robot is serving the customer."

        # 8. RETURNING
        elif self.state == "RETURNING":
            return "Robot is returning to counter."

        return "Unknown state."

    # Physical navigation callbacks

    def robot_reached_customer(self):

        if self.state == "APPROACHING":
            self.state = "AT_CUSTOMER"
            return "Robot reached customer."

        return "Robot was not approaching."

    def robot_finished_serving(self):

        if self.state == "SERVING":
            self.state = "AT_CUSTOMER"
            return "Food delivered successfully."

        return "Robot is not currently serving."

    def robot_reached_counter(self):

        if self.state == "RETURNING":
            self.state = "STANDBY"
            return "Robot reached service counter."

        return "Robot was not returning."

    # Emergency reset
    def reset_emergency(self):

        self.emergency_stop = False
        self.paused = False

        return "Emergency stop reset."

    # Display current order
    def show_order(self):
        return self.order
