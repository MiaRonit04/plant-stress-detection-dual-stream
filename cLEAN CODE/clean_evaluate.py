import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import tensorflow as tf
import cv2
from data_preprocessing import create_paired_dataframe, split_data, get_dual_data_generators, load_and_prep_dual_images
from gradcam import get_gradcam_heatmap, save_and_display_gradcam

THERMAL_PATH = 'Thermal_Dataset'
RGB_PATH = 'RGB_Dataset'
MODEL_PATH = 'dual_stream_model.keras'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    plt.show()

def plot_roc_curve(y_true, y_pred_prob):
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    plt.show()

def analyze_errors(model, test_gen, y_true, y_pred):
    
    print("\n--- Analyzing Errors ---")
    error_indices = np.where(y_true != y_pred)[0]
    
    if len(error_indices) == 0:
        print("No errors found! Perfect accuracy.")
        return

    output_dir = 'error_analysis'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Found {len(error_indices)} misclassified images. Generating Grad-CAMs in '{output_dir}'...")
    
    for i in error_indices[:10]:
        filepath = test_gen.filepaths[i]
        true_label = "Stressed" if y_true[i] == 1 else "Healthy"
        pred_label = "Stressed" if y_pred[i] == 1 else "Healthy"
        
        filename = os.path.basename(filepath)
        base_name = os.path.splitext(filename)[0]
        
        original_thermal, rgb_input, thermal_input = load_and_prep_dual_images(filepath)
        
        if rgb_input is not None:
            inputs = {'rgb_input': rgb_input, 'thermal_input': thermal_input}
            
            try:
                heatmap_thermal = get_gradcam_heatmap(model, inputs, 'thermal_branch')
                save_path_th = os.path.join(output_dir, f"{base_name}_Thermal_True_{true_label}_Pred_{pred_label}.jpg")
                save_and_display_gradcam(original_thermal, heatmap_thermal, save_path_th)
            except Exception as e:
                print(f"Error generating Thermal CAM for {filename}: {e}")

            try:
                heatmap_rgb = get_gradcam_heatmap(model, inputs, 'rgb_branch')
                
                rgb_path = filepath.replace('Thermal_Dataset', 'RGB_Dataset')
                original_rgb = tf.keras.utils.load_img(rgb_path, target_size=IMG_SIZE)
                
                save_path_rgb = os.path.join(output_dir, f"{base_name}_RGB_True_{true_label}_Pred_{pred_label}.jpg")
                save_and_display_gradcam(original_rgb, heatmap_rgb, save_path_rgb)
            except Exception as e:
                print(f"Error generating RGB CAM for {filename}: {e}")

def main():
    if not os.path.exists(THERMAL_PATH) or not os.path.exists(RGB_PATH):
        print(f"Datasets not found.")
        return

    df = create_paired_dataframe(RGB_PATH, THERMAL_PATH)
    _, _, test_df = split_data(df)
    
    _, _, test_gen, _, _, test_steps = get_dual_data_generators(
        test_df, test_df, test_df, 
        img_size=IMG_SIZE, 
        batch_size=BATCH_SIZE
    )
    
    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}. Please run train.py first.")
        return
        
    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    print("Evaluating on test set...")
    
    predictions = model.predict(test_gen, steps=test_steps, verbose=1)
    
    y_pred = (predictions > 0.5).astype(int).reshape(-1)
    y_true = test_gen.classes
    
    class_names = ['Healthy', 'Stressed'] 
    
    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    plot_confusion_matrix(y_true, y_pred, class_names)
    plot_roc_curve(y_true, predictions.reshape(-1))
    
    analyze_errors(model, test_gen, y_true, y_pred)

if __name__ == '__main__':
    main()