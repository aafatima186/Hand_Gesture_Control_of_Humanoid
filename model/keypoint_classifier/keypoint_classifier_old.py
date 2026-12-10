from pathlib import Path

import numpy as np
import tensorflow as tf


MODEL_PATH = Path(__file__).resolve().with_name("keypoint_classifier_9class.tflite")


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

    def __call__(self, landmark_list):
        input_index = self.input_details[0]["index"]
        input_data = np.asarray([landmark_list], dtype=np.float32)
        self.interpreter.set_tensor(input_index, input_data)
        self.interpreter.invoke()

        output_index = self.output_details[0]["index"]
        result = self.interpreter.get_tensor(output_index)
        return int(np.argmax(np.squeeze(result)))
