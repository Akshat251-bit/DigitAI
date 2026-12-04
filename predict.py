
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Force CPU
tf.config.set_visible_devices([], 'GPU')

# Load trained model
model = tf.keras.models.load_model("mnist_cnn.keras")

# Load test dataset
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize
x_test = x_test.astype("float32") / 255.0

# Select random image
index = np.random.randint(0, len(x_test))

image = x_test[index]

# Prepare input
image_input = image.reshape(1, 28, 28, 1)

# Make prediction
predictions = model.predict(image_input, verbose=0)[0]

predicted_digit = np.argmax(predictions)
confidence = predictions[predicted_digit] * 100

actual_digit = y_test[index]

# Print results
print("Actual digit:", actual_digit)
print("Predicted digit:", predicted_digit)
print(f"Confidence: {confidence:.2f}%")

# Display image
plt.imshow(image, cmap="gray")
plt.title(
    f"Actual: {actual_digit} | Predicted: {predicted_digit}"
)
plt.axis("off")
plt.show()

# Display probabilities
plt.bar(range(10), predictions)
plt.xticks(range(10))
plt.xlabel("Digit")
plt.ylabel("Probability")
plt.title("Prediction Probabilities")
plt.show()
