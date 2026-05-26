import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image
import tensorflow as tf

def create_dataframe(dataset_path):
    filepaths = []
    labels = []
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
    print(f"Scanning directory: {dataset_path}")
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                file_path = os.path.join(root, file)
                folder_name = os.path.basename(root)
                if 'Healthy' in folder_name:
                    label = 'Healthy'
                elif 'Stressed' in folder_name or 'stressed' in folder_name:
                    label = 'Stressed'
                else:
                    continue
                filepaths.append(file_path)
                labels.append(label)
    df = pd.DataFrame({'filepath': filepaths, 'label': labels})
    print("\n--- Class Distribution ---")
    print(df['label'].value_counts())
    return df

def create_paired_dataframe(rgb_path, thermal_path):
    if not os.path.exists(rgb_path):
        raise FileNotFoundError(f"RGB Dataset path not found: {rgb_path}")
    if not os.path.exists(thermal_path):
        raise FileNotFoundError(f"Thermal Dataset path not found: {thermal_path}")
    data = []
    debug_attempts = []
    for root, dirs, files in os.walk(thermal_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                thermal_file_path = os.path.join(root, file)
                rel_path = os.path.relpath(thermal_file_path, thermal_path)
                folder_name = os.path.dirname(rel_path)
                filename = os.path.basename(rel_path)
                name_stem = os.path.splitext(filename)[0]
                rgb_folder_path = os.path.join(rgb_path, folder_name)
                match_found = None
                potential_rgb_path = os.path.join(rgb_path, rel_path)
                if os.path.exists(potential_rgb_path):
                    match_found = potential_rgb_path
                flir_match = re.search(r'(FLIR)(\d+)', filename, re.IGNORECASE)
                rgb_filename_flir = None
                if not match_found and flir_match:
                    prefix = flir_match.group(1)
                    digits = flir_match.group(2)
                    new_digits = str(int(digits) + 1).zfill(len(digits))
                    rgb_filename_flir = filename.replace(f"{prefix}{digits}", f"{prefix}{new_digits}")
                    potential_rgb_path_flir = os.path.join(rgb_folder_path, rgb_filename_flir)
                    if os.path.exists(potential_rgb_path_flir):
                        match_found = potential_rgb_path_flir
                if not match_found and os.path.exists(rgb_folder_path):
                    try:
                        rgb_files = os.listdir(rgb_folder_path)
                        for f in rgb_files:
                            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                                f_stem = os.path.splitext(f)[0]
                                if f_stem.lower() == name_stem.lower():
                                    match_found = os.path.join(rgb_folder_path, f)
                                    break
                                if rgb_filename_flir:
                                    rgb_stem_flir = os.path.splitext(rgb_filename_flir)[0]
                                    if f_stem.lower() == rgb_stem_flir.lower():
                                        match_found = os.path.join(rgb_folder_path, f)
                                        break
                    except OSError:
                        pass
                if match_found:
                    folder_name_base = os.path.basename(root)
                    if 'Healthy' in folder_name_base:
                        label = 'Healthy'
                    elif 'Stressed' in folder_name_base or 'stressed' in folder_name_base:
                        label = 'Stressed'
                    else:
                        continue
                    data.append({'rgb_path': match_found, 'thermal_path': thermal_file_path, 'label': label})
                else:
                    if len(debug_attempts) < 5:
                        debug_attempts.append(f"Thermal: {rel_path} -> RGB Not Found (Looked in {rgb_folder_path})")
    if not data:
        debug_msg = "\n".join(debug_attempts)
        raise ValueError(
            f"No paired images found in '{rgb_path}' and '{thermal_path}'.\n"
            f"Debug info (First 5 failures):\n{debug_msg}\n\n"
            "Ensure that:\n"
            "1. Filenames match (ignoring extensions) between RGB and Thermal datasets.\n"
            "2. Folder structures (class names) are identical."
        )
    df = pd.DataFrame(data)
    print("\n--- Paired Data Distribution ---")
    print(df['label'].value_counts())
    print(f"Total paired images: {len(df)}")
    return df

def split_data(df, train_size=0.7, val_size=0.15, test_size=0.15, random_state=42):
    train_df, temp_df = train_test_split(
        df, train_size=train_size, stratify=df['label'], random_state=random_state)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df['label'], random_state=random_state)
    print(f"\n--- Data Splits ---")
    print(f"Train set size: {len(train_df)}")
    print(f"Val set size:   {len(val_df)}")
    print(f"Test set size:  {len(test_df)}")
    return train_df, val_df, test_df

def remove_background(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masked = cv2.bitwise_and(image, image, mask=thresh)
    return masked

def apply_clahe_preprocessing(image):
    
    image = np.clip(image, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    channels = cv2.split(image)
    clahe_channels = [clahe.apply(c) for c in channels]
    result = cv2.merge(clahe_channels).astype(np.float32)
    result = preprocess_input(result)
    return result

def load_and_prep_dual_images(thermal_path, img_size=(224, 224)):
    rgb_path_guess = thermal_path.replace('Thermal_Dataset', 'RGB_Dataset')
    rgb_path = None
    if os.path.exists(rgb_path_guess):
        rgb_path = rgb_path_guess
    else:
        dirname = os.path.dirname(rgb_path_guess)
        filename = os.path.basename(rgb_path_guess)
        candidates = [filename]
        flir_match = re.search(r'(FLIR)(\d+)', filename, re.IGNORECASE)
        if flir_match:
            prefix = flir_match.group(1)
            digits = flir_match.group(2)
            new_digits = str(int(digits) + 1).zfill(len(digits))
            flir_filename = filename.replace(f"{prefix}{digits}", f"{prefix}{new_digits}")
            candidates.insert(0, flir_filename)
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG']
        for cand in candidates:
            base_path = os.path.join(dirname, os.path.splitext(cand)[0])
            for ext in extensions:
                if os.path.exists(base_path + ext):
                    rgb_path = base_path + ext
                    break
            if rgb_path:
                break
    if not rgb_path:
        print(f"Error: Corresponding RGB image not found for {thermal_path}")
        return None, None, None
    try:
        thermal_img = keras_image.load_img(thermal_path, target_size=img_size)
        thermal_arr = keras_image.img_to_array(thermal_img)
        thermal_arr = apply_clahe_preprocessing(thermal_arr)
        thermal_arr = np.expand_dims(thermal_arr, axis=0)
        rgb_img = keras_image.load_img(rgb_path, target_size=img_size)
        rgb_arr = keras_image.img_to_array(rgb_img)
        rgb_arr = preprocess_input(rgb_arr)
        rgb_arr = np.expand_dims(rgb_arr, axis=0)
        return thermal_img, rgb_arr, thermal_arr
    except Exception as e:
        print(f"Error loading image: {e}")
        return None, None, None


class DualDataGenerator(tf.keras.utils.Sequence):
    
    def __init__(self, rgb_gen, thermal_gen):
        self.rgb_gen = rgb_gen
        self.thermal_gen = thermal_gen
        self.classes = None
        self.filepaths = None

    def __len__(self):
        return len(self.rgb_gen)

    def __getitem__(self, index):
        x_rgb, y = self.rgb_gen[index]
        x_thermal, _ = self.thermal_gen[index]
        return {'rgb_input': x_rgb, 'thermal_input': x_thermal}, y

    def on_epoch_end(self):
        if hasattr(self.rgb_gen, 'on_epoch_end'):
            self.rgb_gen.on_epoch_end()
        if hasattr(self.thermal_gen, 'on_epoch_end'):
            self.thermal_gen.on_epoch_end()


def get_data_generators(train_df, val_df, test_df, img_size=(224, 224), batch_size=32):
    train_datagen = ImageDataGenerator(
        preprocessing_function=apply_clahe_preprocessing,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        brightness_range=[0.8, 1.2],
        channel_shift_range=10.0,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest'
    )
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    train_gen = train_datagen.flow_from_dataframe(
        dataframe=train_df, x_col='filepath', y_col='label',
        target_size=img_size, batch_size=batch_size, class_mode='binary', shuffle=True)
    val_gen = test_datagen.flow_from_dataframe(
        dataframe=val_df, x_col='filepath', y_col='label',
        target_size=img_size, batch_size=batch_size, class_mode='binary', shuffle=False)
    test_gen = test_datagen.flow_from_dataframe(
        dataframe=test_df, x_col='filepath', y_col='label',
        target_size=img_size, batch_size=batch_size, class_mode='binary', shuffle=False)
    return train_gen, val_gen, test_gen


def get_dual_data_generators(train_df, val_df, test_df, img_size=(224, 224), batch_size=32):
    
    aug_args = dict(
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest'
    )

    rgb_datagen        = ImageDataGenerator(preprocessing_function=preprocess_input, **aug_args)
    rgb_test_datagen   = ImageDataGenerator(preprocessing_function=preprocess_input)
    thermal_datagen      = ImageDataGenerator(preprocessing_function=apply_clahe_preprocessing, **aug_args)
    thermal_test_datagen = ImageDataGenerator(preprocessing_function=apply_clahe_preprocessing)

    def create_flow(df, rgb_gen_obj, thermal_gen_obj, shuffle=True):
        seed = 42 if shuffle else None
        gen_rgb = rgb_gen_obj.flow_from_dataframe(
            dataframe=df, x_col='rgb_path', y_col='label',
            target_size=img_size, batch_size=batch_size,
            class_mode='binary', shuffle=shuffle, seed=seed)
        gen_thermal = thermal_gen_obj.flow_from_dataframe(
            dataframe=df, x_col='thermal_path', y_col='label',
            target_size=img_size, batch_size=batch_size,
            class_mode='binary', shuffle=shuffle, seed=seed)
        dual = DualDataGenerator(gen_rgb, gen_thermal)
        return dual, len(gen_rgb)

    train_gen, train_steps = create_flow(train_df, rgb_datagen,      thermal_datagen,      shuffle=True)
    val_gen,   val_steps   = create_flow(val_df,   rgb_test_datagen, thermal_test_datagen, shuffle=False)
    test_gen,  test_steps  = create_flow(test_df,  rgb_test_datagen, thermal_test_datagen, shuffle=False)

    label_map = {'Healthy': 0, 'Stressed': 1}
    train_gen.classes  = train_df['label'].map(label_map).values
    val_gen.classes    = val_df['label'].map(label_map).values
    test_gen.classes   = test_df['label'].map(label_map).values
    test_gen.filepaths = test_df['thermal_path'].values

    return train_gen, val_gen, test_gen, train_steps, val_steps, test_steps