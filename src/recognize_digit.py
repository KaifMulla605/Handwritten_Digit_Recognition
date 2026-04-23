import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt

model = tf.keras.models.load_model("models/cnn_model.h5")

img = Image.open("test_images/digit.png").convert("L")

img = img.resize((28,28))

img_array = np.array(img)

img_array = 255 - img_array

img_array = img_array / 255.0

img_array = img_array.reshape(1,28,28,1)

prediction = model.predict(img_array)
digit = np.argmax(prediction)

print("Predicted Digit:", digit)

plt.imshow(img_array.reshape(28,28), cmap="gray")
plt.title(f"Predicted: {digit}")
plt.axis("off")
plt.show()