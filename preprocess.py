# Step 3: Data Preprocessing
# Importing Libraries
import tensorflow as tf
from tensorflow.keras.utils import to_categorical

# 1. Load the MNIST dataset (comes built-in with Keras/TensorFlow)
# X_train - for 60k training images, y_train - corresponds to labels(0-9), X_test - 10k test images and y_test - Test labels
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Checking original Data Shape
print("Original Training Data Shape:", X_train.shape)
print("Original Testing Data Shape:", X_test.shape)

# 2. Normalize pixel values (0–255 → 0–1)
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# 3. Reshape data to fit CNN (samples, height, width, channels)
# MNIST is grayscale → channels = 1
X_train = X_train.reshape(X_train.shape[0], 28, 28, 1)
X_test = X_test.reshape(X_test.shape[0], 28, 28, 1)

print("Reshaped Training Data Shape:", X_train.shape)
print("Reshaped Testing Data Shape:", X_test.shape)

# 4. One-hot encode labels (0–9 → vector of length 10)
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Final check for testing
print("Encoded Training Labels Shape:", y_train.shape)
print("Encoded Testing Labels Shape:", y_test.shape)

