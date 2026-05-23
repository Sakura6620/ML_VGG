import os
import sys
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, EarlyStopping
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model_v2 import VGG_v2
from data_loaders.data_loader_v2 import get_datasets_v2, EMOTION_LABELS

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

OUTPUT_DIR = '/root/autodl-tmp/VGG/outputs/improved'
CHECKPOINT_DIR = '/root/autodl-tmp/VGG/checkpoints_v2'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.01
DROP_RATE = 0.4


def train():
    print("Loading data...")
    train_ds, val_ds, test_ds = get_datasets_v2(batch_size=BATCH_SIZE)

    print("Building VGG_v2 model...")
    model = VGG_v2(num_classes=7, drop_rate=DROP_RATE, l2_reg=1e-4)
    model.build(input_shape=(None, 40, 40, 1))
    model.summary()

    optimizer = SGD(
        learning_rate=LEARNING_RATE,
        momentum=0.9,
        nesterov=True
    )
    loss_fn = SparseCategoricalCrossentropy(from_logits=True)

    model.compile(optimizer=optimizer, loss=loss_fn, metrics=['accuracy'])

    callbacks = [
        ReduceLROnPlateau(
            monitor='val_accuracy', mode='max',
            factor=0.75, patience=5, verbose=1
        ),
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
    print(f"Epochs: {EPOCHS}, BS: {BATCH_SIZE}, LR: {LEARNING_RATE}, Dropout: {DROP_RATE}")
    print("Features: TenCrop inference, Full augmentation, Mixed precision, L2 reg")

    # 自定义训练循环以支持TenCrop验证
    train_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
    train_loss_metric = tf.keras.metrics.Mean()

    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}
    best_val_acc = 0.0
    patience_counter = 0
    current_lr = LEARNING_RATE
    lr_patience_counter = 0

    for epoch in range(EPOCHS):
        train_acc_metric.reset_states()
        train_loss_metric.reset_states()

        # 训练阶段
        for images, labels in train_ds:
            with tf.GradientTape() as tape:
                logits = model(images, training=True)
                loss = loss_fn(labels, logits)
                loss += sum(model.losses)  # L2 regularization
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            train_acc_metric.update_state(labels, logits)
            train_loss_metric.update_state(loss)

        # TenCrop验证阶段
        val_acc, val_loss = evaluate_tencrop(model, val_ds, loss_fn)

        train_acc = train_acc_metric.result().numpy()
        train_loss = train_loss_metric.result().numpy()
        history['loss'].append(float(train_loss))
        history['accuracy'].append(float(train_acc))
        history['val_loss'].append(float(val_loss))
        history['val_accuracy'].append(float(val_acc))
        history['lr'].append(float(optimizer.learning_rate.numpy()))

        print(f"Epoch {epoch+1}/{EPOCHS} - "
              f"loss: {train_loss:.4f} - acc: {train_acc:.4f} - "
              f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")

        # ModelCheckpoint
        if val_acc > best_val_acc:
            if val_acc - best_val_acc > 0.005:
                patience_counter = 0
                lr_patience_counter = 0
            best_val_acc = val_acc
            model.save_weights(os.path.join(CHECKPOINT_DIR, 'best_model.h5'))
            print(f"  val_accuracy improved to {val_acc:.4f}, saving model.")
        else:
            patience_counter += 1
            lr_patience_counter += 1

        # ReduceLROnPlateau
        if lr_patience_counter >= 5:
            current_lr *= 0.75
            optimizer.learning_rate.assign(current_lr)
            lr_patience_counter = 0
            print(f"  Reducing LR to {current_lr:.6f}")

        # EarlyStopping
        if patience_counter >= 15:
            print(f"  Early stopping at epoch {epoch+1}.")
            model.load_weights(os.path.join(CHECKPOINT_DIR, 'best_model.h5'))
            break

    save_history(history)
    plot_curves(history)

    print("\nEvaluating on test set (TenCrop)...")
    test_acc, test_loss = evaluate_tencrop(model, test_ds, loss_fn)
    print(f"Test Accuracy: {test_acc*100:.4f}%")
    print(f"Test Loss: {test_loss:.6f}")

    plot_confusion_matrix(model, test_ds)
    model.save_weights(os.path.join(CHECKPOINT_DIR, 'final_weights.h5'))
    print("Training complete. Results saved to:", OUTPUT_DIR)


def evaluate_tencrop(model, dataset, loss_fn):
    """
    TenCrop推理: 对每张图的10个裁剪分别预测，取平均作为最终结果。
    """
    total_correct = 0
    total_loss = 0.0
    total_samples = 0

    for crops, labels in dataset:
        bs = crops.shape[0]
        # crops shape: (batch, 10, 40, 40, 1)
        crops_flat = tf.reshape(crops, [-1, 40, 40, 1])  # (batch*10, 40, 40, 1)
        logits = model(crops_flat, training=False)        # (batch*10, 7)
        logits = tf.reshape(logits, [bs, 10, -1])         # (batch, 10, 7)
        avg_logits = tf.reduce_mean(logits, axis=1)       # (batch, 7)

        loss = loss_fn(labels, avg_logits)
        preds = tf.argmax(avg_logits, axis=1, output_type=tf.int32)
        total_correct += tf.reduce_sum(
            tf.cast(tf.equal(preds, labels), tf.int32)
        ).numpy()
        total_loss += loss.numpy() * bs
        total_samples += bs

    acc = total_correct / total_samples
    avg_loss = total_loss / total_samples
    return acc, avg_loss


def save_history(history):
    import pandas as pd
    csv_path = os.path.join(OUTPUT_DIR, 'training_history.csv')
    json_path = os.path.join(OUTPUT_DIR, 'training_history.json')

    serializable = {k: [float(v) for v in vals] for k, vals in history.items()}
    with open(json_path, 'w') as f:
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
    plt.title('Accuracy (v2)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], 'g', label='Train Loss')
    plt.plot(history['val_loss'], 'b', label='Val Loss')
    plt.title('Loss (v2)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
    plt.close()
    print("Training curves saved.")


def plot_confusion_matrix(model, test_ds):
    from data_loader_v2 import EMOTION_LABELS
    y_true = []
    y_pred = []

    for crops, labels in test_ds:
        bs = crops.shape[0]
        crops_flat = tf.reshape(crops, [-1, 40, 40, 1])
        logits = model(crops_flat, training=False)
        logits = tf.reshape(logits, [bs, 10, -1])
        avg_logits = tf.reduce_mean(logits, axis=1)
        preds = tf.argmax(avg_logits, axis=1).numpy()
        y_true.extend(labels.numpy())
        y_pred.extend(preds)

    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(10, 8))
    plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (v2 - TenCrop)')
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
