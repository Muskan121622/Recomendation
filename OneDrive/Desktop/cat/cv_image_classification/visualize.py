import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import os

# Class names for Fashion-MNIST
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

def plot_image(i, predictions_array, true_label, img):
    true_label, img = true_label[i], img[i]
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])

    plt.imshow(img.squeeze(), cmap=plt.cm.binary)

    predicted_label = np.argmax(predictions_array)
    if predicted_label == true_label:
        color = 'blue'
    else:
        color = 'red'

    plt.xlabel("{} {:2.0f}% ({})".format(class_names[predicted_label],
                                  100*np.max(predictions_array),
                                  class_names[true_label]),
                                  color=color)

def visualize_predictions():
    model_path = 'saved_models/fashion_mnist_model.h5'
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run model.py first.")
        return

    print("Loading model...")
    model = tf.keras.models.load_model(model_path)
    
    print("Loading test dataset...")
    fashion_mnist = tf.keras.datasets.fashion_mnist
    (_, _), (test_images, test_labels) = fashion_mnist.load_data()
    test_images = test_images / 255.0
    test_images_expanded = tf.expand_dims(test_images, -1)

    print("Making predictions...")
    predictions = model.predict(test_images_expanded)

    # Plot the first 15 test images, their predicted labels, and the true labels.
    num_rows = 5
    num_cols = 3
    num_images = num_rows*num_cols
    plt.figure(figsize=(2*2*num_cols, 2*num_rows))
    for i in range(num_images):
        plt.subplot(num_rows, 2*num_cols, 2*i+1)
        plot_image(i, predictions[i], test_labels, test_images)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_predictions()
