🧠 Handwritten Digit Recognition with CNN (MNIST)
📌 Objective
Build a Convolutional Neural Network (CNN) to accurately recognize handwritten digits (0–9) using the MNIST dataset.

🚀 Tech Stack
Technology	Purpose
Python	Primary language for ML/AI development
TensorFlow & Keras	Deep learning frameworks for building and training CNN models
NumPy, OpenCV, Matplotlib	Data manipulation, image processing, and visualization
Seaborn	Model performance visualization
📊 Dataset: MNIST
Source: Built-in with TensorFlow/Keras

Images: 70,000 grayscale digit images

Training: 60,000

Testing: 10,000

Size: 28×28 pixels

Labels: Digits from 0 to 9

🧪 Project Workflow
1. 📥 Data Preprocessing
Normalize pixel values (0–255 → 0–1)

Reshape to (28, 28, 1) for CNN input

One-hot encode labels

2. 🏗️ Model Architecture
Conv2D → ReLU → MaxPooling

Flatten → Dense → Softmax (10 classes)

3. 🎯 Training
Loss: categorical_crossentropy

Optimizer: Adam

Metric: accuracy

4. 📈 Evaluation
Achieves >98% accuracy on test set

Demonstrates strong generalization

5. 💾 Model Saving
Saved as mnist_cnn_model.h5 for reuse

6. 🖼️ Custom Prediction
Load custom image (e.g., digit.png)

Preprocess: grayscale, resize, normalize

Predict digit using trained model

✨ Highlights
Real-time digit prediction on custom images

Strong performance with minimal code

Scalable and reusable model

📚 Learning Outcomes
Practical ML pipeline: data → preprocessing → model → evaluation

Deep understanding of CNNs and image classification

Resume-worthy project with real-world application

📸 Sample Prediction
python
Predicted digit: 7
📎 License
This project is open-source and available under the MIT License.
