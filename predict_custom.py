# predict_custom.py
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("mnist_cnn_model.h5")


def predict_digit(image_path):
    """
    Function to predict handwritten digit from an image.
    :param image_path: Path to the image file
    """
    # 1. Read the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # 2. Resize to 28x28 (MNIST standard)
    img = cv2.resize(img, (28, 28))

    # 3. Invert colors if background is black (MNIST digits are white on black)
    if np.mean(img) > 127:  # checks brightness
        img = 255 - img

        # 4. Normalize and reshape
    img = img / 255.0
    img = img.reshape(1, 28, 28, 1)

    # 5. Predict
    prediction = model.predict(img)
    digit = np.argmax(prediction)

    print(f"🖼 Predicted Digit: {digit}")
    return digit


# Example usage
if __name__ == "__main__":
    # Replace with your own digit image path
    predict_digit("my_digit.png")
