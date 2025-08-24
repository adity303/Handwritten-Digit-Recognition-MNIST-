# model.py
# Step 4: Build the CNN Model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout


def create_cnn_model():
    # Initializing the CNN model
    model = Sequential()

    # 1. Convolution Layer + ReLU
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))

    # 2. MaxPooling Layer
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # 3. Second Convolution Layer + ReLU
    model.add(Conv2D(64, (3, 3), activation='relu'))

    # 4. MaxPooling Layer
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # 5. Flattening Layer
    model.add(Flatten())

    # 6. Fully Connected Layer (Dense Layer)
    model.add(Dense(128, activation='relu'))

    # 7. Dropout Layer (to prevent overfitting)
    model.add(Dropout(0.5))

    # 8. Output Layer (10 classes for digits 0–9)
    model.add(Dense(10, activation='softmax'))

    return model
