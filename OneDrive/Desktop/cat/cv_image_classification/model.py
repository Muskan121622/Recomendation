import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

def load_and_preprocess_data():
    """Loads Fashion-MNIST dataset and preprocesses the images."""
    print("Loading Fashion-MNIST dataset...")
    fashion_mnist = tf.keras.datasets.fashion_mnist
    (train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

    # Normalize pixel values to be between 0 and 1
    train_images, test_images = train_images / 255.0, test_images / 255.0
    
    # Reshape for CNN (add channel dimension)
    train_images = tf.expand_dims(train_images, -1)
    test_images = tf.expand_dims(test_images, -1)
    
    return (train_images, train_labels), (test_images, test_labels)

def build_model():
    """Builds a Convolutional Neural Network for image classification."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    (train_images, train_labels), (test_images, test_labels) = load_and_preprocess_data()
    
    model = build_model()
    model.summary()
    
    print("Training model...")
    history = model.fit(train_images, train_labels, epochs=5, 
                        validation_data=(test_images, test_labels))
    
    print("Evaluating model...")
    test_loss, test_acc = model.evaluate(test_images,  test_labels, verbose=2)
    print(f'\nTest accuracy: {test_acc}')

    # Save model
    os.makedirs('saved_models', exist_ok=True)
    model.save('saved_models/fashion_mnist_model.h5')
    print("Model saved to saved_models/fashion_mnist_model.h5")

if __name__ == "__main__":
    main()
