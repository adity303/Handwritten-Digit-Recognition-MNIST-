# Step 6: Train the CNN Model

# Import preprocessed data and CNN model
from preprocess import X_train, y_train, X_test, y_test
from model import create_cnn_model

import matplotlib.pyplot as plt
import tensorflow as tf

# 1. Create the CNN model
model = create_cnn_model()

# 2. Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# 3. Train the model
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=10,          # Number of training iterations
    batch_size=128,     # Number of samples processed before updating weights
    verbose=1           # Show training progress
)

# 4. Save the trained model
model.save("mnist_cnn_model.h5")
print("✅ Model trained and saved as mnist_cnn_model.h5")

# 5. Plot Accuracy & Loss curves
def plot_training_curves(history):
    plt.figure(figsize=(12, 4))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Model Loss")
    plt.legend()

    plt.show()

# Call the function
plot_training_curves(history)
