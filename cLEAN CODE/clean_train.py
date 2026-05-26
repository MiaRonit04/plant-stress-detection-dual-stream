import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from data_preprocessing import create_paired_dataframe, split_data, get_dual_data_generators
from model import build_dual_stream_model

THERMAL_PATH = 'Thermal_Dataset'
RGB_PATH = 'RGB_Dataset'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-4
MODEL_SAVE_PATH = 'dual_stream_model.keras'

def plot_history(history):
    
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def main():
    try:
        df = create_paired_dataframe(RGB_PATH, THERMAL_PATH)
    except FileNotFoundError as e:
        print(e)
        return

    train_df, val_df, test_df = split_data(df)
    
    train_gen, val_gen, _, train_steps, val_steps, _ = get_dual_data_generators(
        train_df, val_df, test_df, 
        img_size=IMG_SIZE, 
        batch_size=BATCH_SIZE
    )
    
    model = build_dual_stream_model(input_shape=IMG_SIZE + (3,), num_classes=1, learning_rate=LEARNING_RATE)
    model.summary()
    
    checkpoint = ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    print("\n--- Stage 1: Training Head (Frozen Base) ---")
    history = model.fit(
        train_gen,
        steps_per_epoch=train_steps,
        epochs=EPOCHS,
        validation_data=val_gen,
        validation_steps=val_steps,
        callbacks=[checkpoint, early_stopping, reduce_lr]
    )
    
        
    plot_history(history)
    print(f"Training complete. Best model saved to {MODEL_SAVE_PATH}")

if __name__ == '__main__':
    main()