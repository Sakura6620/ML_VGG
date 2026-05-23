import os
import sys
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model import VGG
from data_loaders.data_loader import get_datasets, EMOTION_LABELS

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

OUTPUT_DIR = '/root/autodl-tmp/VGG/outputs/baseline'
CHECKPOINT_DIR = '/root/autodl-tmp/VGG/checkpoints'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

EPOCHS = 70
BATCH_SIZE = 64
LEARNING_RATE = 0.01


def train():
    print("Loading data...")
    train_ds, val_ds, test_ds = get_datasets(batch_size=BATCH_SIZE, augment=False)

    print("Building model...")
    model = VGG(num_classes=7)
    model.build(input_shape=(None, 40, 40, 1))
    model.summary()

    optimizer = SGD(
        learning_rate=LEARNING_RATE,
        momentum=0.9,
        nesterov=True
    )
    loss_fn = SparseCategoricalCrossentropy(from_logits=True)

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=['accuracy']
    )

    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(CHECKPOINT_DIR, 'best_model.h5'),
            monitor='val_accuracy', mode='max',
            save_best_only=True, save_weights_only=True, verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy', mode='max',
            patience=15, min_delta=0.005,
            restore_best_weights=True, verbose=1
        )
    ]

    print(f"Training on GPU: {tf.config.list_physical_devices('GPU')}")
    print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}, LR: {LEARNING_RATE}")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    save_history(history.history)
    plot_curves(history.history)

    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test Accuracy: {test_acc*100:.4f}%")
    print(f"Test Loss: {test_loss:.6f}")

    plot_confusion_matrix(model, test_ds)

    model.save_weights(os.path.join(CHECKPOINT_DIR, 'final_weights.h5'))
    print("Training complete. Results saved to:", OUTPUT_DIR)


def save_history(history):
    import pandas as pd
    history_path = os.path.join(OUTPUT_DIR, 'training_history.json')
    csv_path = os.path.join(OUTPUT_DIR, 'training_history.csv')

    serializable = {k: [float(v) for v in vals] for k, vals in history.items()}
    with open(history_path, 'w') as f:
        json.dump(serializable, f, indent=2)

    df = pd.DataFrame(serializable)
    df.index.name = 'epoch'
    df.index = df.index + 1
    df.to_csv(csv_path)

    print(f"Training history saved to {csv_path}")


def plot_curves(history):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], 'g', label='Train Accuracy')
    plt.plot(history['val_accuracy'], 'b', label='Val Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], 'g', label='Train Loss')
    plt.plot(history['val_loss'], 'b', label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
    plt.close()
    print("Training curves saved.")


def plot_confusion_matrix(model, test_ds):
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model(images, training=False)
        pred_labels = tf.argmax(predictions, axis=1).numpy()
        y_true.extend(labels.numpy())
        y_pred.extend(pred_labels)

    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(10, 8))
    plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()

    tick_marks = np.arange(len(EMOTION_LABELS))
    plt.xticks(tick_marks, EMOTION_LABELS, rotation=45)
    plt.yticks(tick_marks, EMOTION_LABELS)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f'{cm[i, j]}',
                     ha='center', va='center',
                     color='white' if cm_normalized[i, j] > 0.5 else 'black')

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print("Confusion matrix saved.")


if __name__ == '__main__':
    train()
