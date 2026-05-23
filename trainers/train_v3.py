import os
import sys
import json
import gc
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import SGD, Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model_v3 import FER_ResNet50, IMG_SIZE
from data_loaders.data_loader_v3 import get_datasets_v3, EMOTION_LABELS

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

OUTPUT_DIR = '/root/autodl-tmp/VGG/outputs/transfer'
CHECKPOINT_DIR = '/root/autodl-tmp/VGG/checkpoints_v3'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

PHASE1_EPOCHS = 20
PHASE2_EPOCHS = 60
TRAIN_BATCH = 128
EVAL_BATCH = 64
PHASE1_LR = 1e-3
PHASE2_LR = 1e-4
DROP_RATE = 0.4
EVAL_EVERY = 1


@tf.function
def augment_on_gpu(images):
    """GPU上执行的增强：随机翻转 + 每张图独立随机遮挡(p=0.5)"""
    images = tf.image.random_flip_left_right(images)
    bs = tf.shape(images)[0]
    eh, ew = 12, 12
    tops = tf.random.uniform([bs], 0, IMG_SIZE - eh, dtype=tf.int32)
    lefts = tf.random.uniform([bs], 0, IMG_SIZE - ew, dtype=tf.int32)
    row_idx = tf.range(IMG_SIZE)
    col_idx = tf.range(IMG_SIZE)
    row_mask = tf.logical_and(
        row_idx[tf.newaxis, :] >= tops[:, tf.newaxis],
        row_idx[tf.newaxis, :] < tops[:, tf.newaxis] + eh
    )
    col_mask = tf.logical_and(
        col_idx[tf.newaxis, :] >= lefts[:, tf.newaxis],
        col_idx[tf.newaxis, :] < lefts[:, tf.newaxis] + ew
    )
    mask_2d = tf.logical_and(
        row_mask[:, :, tf.newaxis], col_mask[:, tf.newaxis, :]
    )
    apply_prob = tf.random.uniform([bs]) < 0.5
    mask_2d = tf.logical_and(mask_2d, apply_prob[:, tf.newaxis, tf.newaxis])
    erase = 1.0 - tf.cast(mask_2d, images.dtype)[:, :, :, tf.newaxis]
    images = images * erase
    return images


def train():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

    policy = tf.keras.mixed_precision.Policy('mixed_float16')
    tf.keras.mixed_precision.set_global_policy(policy)
    print(f"Mixed precision: {policy.name}")

    print("Loading data...")
    train_ds, val_ds, test_ds = get_datasets_v3(
        train_batch=TRAIN_BATCH, eval_batch=EVAL_BATCH
    )

    print("Building FER_ResNet50 model...")
    model = FER_ResNet50(num_classes=7, drop_rate=DROP_RATE)
    model.build(input_shape=(None, IMG_SIZE, IMG_SIZE, 3))
    model.summary()

    loss_fn = SparseCategoricalCrossentropy(from_logits=True)

    print(f"GPU: {gpus}")
    print(f"Phase 1: {PHASE1_EPOCHS} epochs, batch={TRAIN_BATCH}, LR={PHASE1_LR}")
    print(f"Phase 2: {PHASE2_EPOCHS} epochs, batch={TRAIN_BATCH}, LR={PHASE2_LR}")

    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}
    best_val_acc = 0.0

    # === Phase 1: 冻结骨干，训练分类头 ===
    print("\n=== Phase 1: Training head (backbone frozen) ===")
    optimizer = Adam(learning_rate=PHASE1_LR)
    best_val_acc = run_training_loop(
        model, train_ds, val_ds, loss_fn, optimizer,
        PHASE1_EPOCHS, history, best_val_acc, augment=True
    )

    # === Phase 2: 解冻骨干最后30层，微调 ===
    print("\n=== Phase 2: Fine-tuning backbone ===")
    model.load_weights(os.path.join(CHECKPOINT_DIR, 'best_model'))
    model.unfreeze(num_layers=30)
    optimizer = SGD(learning_rate=PHASE2_LR, momentum=0.9, nesterov=True)
    best_val_acc = run_training_loop(
        model, train_ds, val_ds, loss_fn, optimizer,
        PHASE2_EPOCHS, history, best_val_acc, augment=True
    )

    model.load_weights(os.path.join(CHECKPOINT_DIR, 'best_model'))
    save_history(history)
    plot_curves(history)

    print("\nEvaluating on test set (TenCrop)...")
    test_acc, test_loss = evaluate_tencrop(model, test_ds, loss_fn)
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

    plot_confusion_matrix(model, test_ds)
    print("Done. Results:", OUTPUT_DIR)


def make_train_step(model, loss_fn, optimizer, augment):
    """创建编译的训练步函数"""
    @tf.function
    def train_step(images, labels):
        if augment:
            images = augment_on_gpu(images)
        with tf.GradientTape() as tape:
            logits = model(images, training=True)
            loss = loss_fn(labels, logits)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss, logits
    return train_step


def run_training_loop(model, train_ds, val_ds, loss_fn, optimizer,
                      num_epochs, history, best_val_acc, augment=True):
    train_step = make_train_step(model, loss_fn, optimizer, augment)
    train_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
    train_loss_metric = tf.keras.metrics.Mean()
    patience_counter = 0

    for epoch in range(num_epochs):
        train_acc_metric.reset_states()
        train_loss_metric.reset_states()

        for images, labels in train_ds:
            loss, logits = train_step(images, labels)
            train_acc_metric.update_state(labels, logits)
            train_loss_metric.update_state(loss)

        train_acc = train_acc_metric.result().numpy()
        train_loss = train_loss_metric.result().numpy()
        total_epoch = len(history['loss']) + 1

        # 只在每EVAL_EVERY个epoch或最后一个epoch评估
        if epoch % EVAL_EVERY == 0 or epoch == num_epochs - 1:
            val_acc, val_loss = evaluate_tencrop(model, val_ds, loss_fn)
        else:
            val_acc = history['val_accuracy'][-1] if history['val_accuracy'] else 0
            val_loss = history['val_loss'][-1] if history['val_loss'] else 0

        history['loss'].append(float(train_loss))
        history['accuracy'].append(float(train_acc))
        history['val_loss'].append(float(val_loss))
        history['val_accuracy'].append(float(val_acc))
        history['lr'].append(float(optimizer.learning_rate.numpy()))

        print(f"Epoch {total_epoch} - "
              f"loss: {train_loss:.4f} - acc: {train_acc:.4f} - "
              f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")

        if epoch % EVAL_EVERY == 0 or epoch == num_epochs - 1:
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                model.save_weights(os.path.join(CHECKPOINT_DIR, 'best_model'))
                print(f"  Improved to {val_acc:.4f}, saved.")
            else:
                patience_counter += 1

        if patience_counter >= 10:
            print(f"  Early stopping.")
            break

    return best_val_acc


def evaluate_tencrop(model, dataset, loss_fn):
    """TenCrop推理"""
    total_correct = 0
    total_loss = 0.0
    total_samples = 0

    for crops, labels in dataset:
        bs = crops.shape[0]
        crops_flat = tf.reshape(crops, [-1, IMG_SIZE, IMG_SIZE, 3])
        logits = model(crops_flat, training=False)
        logits = tf.reshape(logits, [bs, 10, -1])
        avg_logits = tf.reduce_mean(logits, axis=1)

        loss = loss_fn(labels, avg_logits)
        preds = tf.argmax(avg_logits, axis=1, output_type=tf.int32)
        total_correct += tf.reduce_sum(
            tf.cast(tf.equal(preds, labels), tf.int32)
        ).numpy()
        total_loss += loss.numpy() * bs
        total_samples += bs

    return total_correct / total_samples, total_loss / total_samples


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
    print(f"History saved to {csv_path}")


def plot_curves(history):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], 'g', label='Train')
    plt.plot(history['val_accuracy'], 'b', label='Val')
    plt.title('Accuracy (v3)')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], 'g', label='Train')
    plt.plot(history['val_loss'], 'b', label='Val')
    plt.title('Loss (v3)')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
    plt.close()


def plot_confusion_matrix(model, test_ds):
    y_true, y_pred = [], []
    for crops, labels in test_ds:
        bs = crops.shape[0]
        crops_flat = tf.reshape(crops, [-1, IMG_SIZE, IMG_SIZE, 3])
        logits = model(crops_flat, training=False)
        logits = tf.reshape(logits, [bs, 10, -1])
        avg_logits = tf.reduce_mean(logits, axis=1)
        y_true.extend(labels.numpy())
        y_pred.extend(tf.argmax(avg_logits, axis=1).numpy())

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(10, 8))
    plt.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (v3)')
    plt.colorbar()
    ticks = np.arange(len(EMOTION_LABELS))
    plt.xticks(ticks, EMOTION_LABELS, rotation=45)
    plt.yticks(ticks, EMOTION_LABELS)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f'{cm[i,j]}', ha='center', va='center',
                     color='white' if cm_norm[i,j] > 0.5 else 'black')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()


if __name__ == '__main__':
    train()
