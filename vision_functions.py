import cv2
import pyttsx3
import numpy as np
import tensorflow as tf

# Load MobileNet model
model = tf.keras.applications.MobileNetV2(weights='imagenet')

# Load decoding function
decode_predictions = tf.keras.applications.mobilenet_v2.decode_predictions
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

# Text-to-speech engine
engine = pyttsx3.init()

def speak(text):
    print("Speaking:", text)
    engine.say(text)
    engine.runAndWait()

def recognize_object(frame):
    # Resize image to 224x224
    img = cv2.resize(frame, (224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    predictions = model.predict(img_array)
    label = decode_predictions(predictions, top=1)[0][0][1]  # Get label
    return label
