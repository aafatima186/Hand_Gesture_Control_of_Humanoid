from pathlib import Path

import numpy as np
import tensorflow as tf


MODEL_PATH = Path(__file__).resolve().with_name("keypoint_classifier_16class_nopoint.tflite")


class KeyPointClassifier:
    """Run the trained 16-class hand gesture model with TensorFlow Lite."""

    def __init__(self, model_path=MODEL_PATH, num_threads=1):
        self.interpreter = tf.lite.Interpreter(
            model_path=str(model_path),
            num_threads=num_threads,
        )
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.num_classes = int(self.output_details[0]["shape"][-1])

    def predict(self, landmark_list):
        """Return (class id, confidence between 0 and 1)."""
        input_index = self.input_details[0]["index"]
        input_data = np.asarray([landmark_list], dtype=np.float32)
        self.interpreter.set_tensor(input_index, input_data)
        self.interpreter.invoke()

        output_index = self.output_details[0]["index"]
        result = np.squeeze(self.interpreter.get_tensor(output_index))
        class_id = int(np.argmax(result))
        return class_id, float(result[class_id])

    def __call__(self, landmark_list):
        return self.predict(landmark_list)[0]
