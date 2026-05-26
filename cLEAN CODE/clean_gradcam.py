import argparse
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import cv2
from data_preprocessing import load_and_prep_dual_images


def get_gradcam_heatmap(model, model_input, branch_name, pred_index=None):
    

    branch_model = None
    for layer in model.layers:
        if layer.name == branch_name:
            branch_model = layer
            break
    if branch_model is None:
        raise ValueError(f"Branch '{branch_name}' not found. "
                         f"Available: {[l.name for l in model.layers]}")

    backbone = None
    for layer in branch_model.layers:
        if hasattr(layer, 'layers') and len(layer.layers) > 10:
            backbone = layer
            break
    if backbone is None:
        raise ValueError(f"Could not find backbone sub-model inside '{branch_name}'.")

    print(f"  [{branch_name}] using backbone '{backbone.name}' "
          f"output shape={backbone.output_shape}")

    rgb_t     = tf.cast(model_input['rgb_input'],     tf.float32)
    thermal_t = tf.cast(model_input['thermal_input'], tf.float32)
    branch_input = rgb_t if branch_name == 'rgb_branch' else thermal_t

    with tf.GradientTape() as tape:
        tape.watch(branch_input)

        conv_outputs = backbone(branch_input, training=False)

        full_preds = model([rgb_t, thermal_t], training=False)

        if pred_index is None:
            pred_index = int(tf.round(full_preds[0, 0]))
        class_score = full_preds[:, 0]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise ValueError(
            f"Gradients are None. The backbone output may not be connected "
            "to the final prediction in the gradient graph. "
            "Try running with tf.config.run_functions_eagerly(True)."
        )

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    return heatmap.numpy()


def save_and_display_gradcam(original_img, heatmap, cam_path="cam.jpg", alpha=0.4):
    
    img = keras.utils.img_to_array(original_img)
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    jet_colors = plt.get_cmap("jet")(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_uint8]
    jet_heatmap_img = keras.utils.array_to_img(jet_heatmap)
    jet_heatmap_img = jet_heatmap_img.resize((img.shape[1], img.shape[0]))
    jet_heatmap_arr = keras.utils.img_to_array(jet_heatmap_img)
    superimposed = keras.utils.array_to_img(jet_heatmap_arr * alpha + img)
    superimposed.save(cam_path)
    print(f"  Saved: {cam_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('image_path', type=str)
    args = parser.parse_args()

    MODEL_PATH = 'dual_stream_model.keras'
    if not os.path.exists(MODEL_PATH):
        print(f"Model {MODEL_PATH} not found.")
        exit()

    model = tf.keras.models.load_model(MODEL_PATH)

    original_thermal, rgb_input, thermal_input = load_and_prep_dual_images(args.image_path)
    if rgb_input is None:
        print("Failed to load images.")
        exit()

    inputs = {'rgb_input': rgb_input, 'thermal_input': thermal_input}

    try:
        heatmap_thermal = get_gradcam_heatmap(model, inputs, 'thermal_branch')
        save_and_display_gradcam(original_thermal, heatmap_thermal, "gradcam_thermal.jpg")
    except Exception as e:
        print(f"Thermal CAM error: {e}")

    try:
        rgb_path = args.image_path.replace('Thermal_Dataset', 'RGB_Dataset')
        original_rgb = keras.utils.load_img(rgb_path, target_size=(224, 224))
        heatmap_rgb = get_gradcam_heatmap(model, inputs, 'rgb_branch')
        save_and_display_gradcam(original_rgb, heatmap_rgb, "gradcam_rgb.jpg")
    except Exception as e:
        print(f"RGB CAM error: {e}")