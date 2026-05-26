import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from data_preprocessing import load_and_prep_dual_images

MODEL_PATH = 'dual_stream_model.keras'
IMG_SIZE = (224, 224)
CLASS_NAMES = ['Healthy', 'Stressed']

def predict_image(model, image_path):
    
    original_img, rgb_input, thermal_input = load_and_prep_dual_images(image_path)
    if rgb_input is None:
        return

    prediction = model.predict({'rgb_input': rgb_input, 'thermal_input': thermal_input})
    score = prediction[0][0]

    if score > 0.5:
        label = CLASS_NAMES[1]
        confidence = score
    else:
        label = CLASS_NAMES[0]
        confidence = 1 - score

    print(f"\n--- Prediction Result ---")
    print(f"Image: {image_path}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    
    return label, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict plant stress from a thermal image.')
    parser.add_argument('image_path', type=str, help='Path to the thermal image file')
    args = parser.parse_args()

    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    predict_image(model, args.image_path)