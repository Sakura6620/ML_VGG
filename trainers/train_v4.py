import os
import sys
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import SGD
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model_v4 import VGG_SE
from data_loaders.data_loader_v4 import (
    get_datasets_v4, mixup_batch, gpu_augment_batch, EMOTION_LABELS, NUM_CLASSES
)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

OUTPUT_DIR = '/root/autodl-tmp/VGG/outputs/v4'
CHECKPOINT_DIR = '/root/autodl-tmp/VGG/checkpoints_v4'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

EPOCHS = 80
BATCH_SIZE = 256
INIT_LR = 0.01
MIN_LR = 1e-5
DROP_RATE = 0.5
L2_REG = 1e-4
MIXUP_ALPHA = 0.4
PATIENCE = 20
EVAL_EVERY = 3
INPUT_SHAPE = (40, 40, 1)


def cosine_lr(epoch, total_epochs, init_lr, min_lr):
    return min_lr + 0.5 * (init_lr - min_lr) * (1 + np.cos(np.pi * epoch / total_epochs))


def soft_cross_entropy(y_true, logits):
    log_probs = tf.nn.log_softmax(logits, axis=-1)
    return -tf.reduce_mean(tf.reduce_sum(y_true * log_probs, axis=-1))


def train():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

    policy = tf.keras.mixed_precision.Policy('mixed_float16')
    tf.keras.mixed_precision.set_global_policy(policy)

    print(f"GPU: {gpus}, Mixed Precision: {policy.name}")
    print(f"Config: epochs={EPOCHS}, batch={BATCH_SIZE}, lr={INIT_LR}, mixup={MIXUP_ALPHA}")

    train_ds, val_ds, test_ds = get_datasets_v4(batch_size=BATCH_SIZE)

    model = VGG_SE(num_classes=NUM_CLASSES, drop_rate=DROP_RATE, l2_reg=L2_REG)
    model.build(input_shape=(None, *INPUT_SHAPE))
    model.summary()

    optimizer = SGD(learning_rate=INIT_LR, momentum=0.9, nesterov=True)
    ckpt_path = os.path.join(CHECKPOINT_DIR, 'best_model')

    @tf.function
    def train_step(images, labels):
        with tf.GradientTape() as tape:
            logits = model(images, training=True)
            logits = tf.cast(logits, tf.float32)
            loss = soft_cross_entropy(labels, logits)
            loss += tf.add_n(model.losses)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss, logits

    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': [], 'lr': []}
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(EPOCHS):
        lr = cosine_lr(epoch, EPOCHS, INIT_LR, MIN_LR)
        optimizer.learning_rate.assign(lr)

        train_loss_sum, train_correct, train_total = 0.0, 0, 0
        for images, labels in train_ds:
            images = gpu_augment_batch(images)
            images, labels = mixup_batch(images, labels, MIXUP_ALPHA)
            loss, logits = train_step(images, labels)
            preds = tf.argmax(logits, axis=1, output_type=tf.int32)
            true_cls = tf.argmax(labels, axis=1, output_type=tf.int32)
            train_correct += tf.reduce_sum(
                tf.cast(tf.equal(preds, true_cls), tf.int32)).numpy()
            train_loss_sum += loss.numpy() * images.shape[0]
            train_total += images.shape[0]

        train_acc = train_correct / train_total
        train_loss = train_loss_sum / train_total

        # 每EVAL_EVERY个epoch做TenCrop评估，其余epoch跳过
        if epoch % EVAL_EVERY == 0 or epoch == EPOCHS - 1:
            val_acc, val_loss = evaluate_tencrop(model, val_ds)
        else:
            val_acc = history['val_accuracy'][-1] if history['val_accuracy'] else 0
            val_loss = history['val_loss'][-1] if history['val_loss'] else 0

        history['loss'].append(float(train_loss))
        history['accuracy'].append(float(train_acc))
        history['val_loss'].append(float(val_loss))
        history['val_accuracy'].append(float(val_acc))
        history['lr'].append(float(lr))

        print(f"Epoch {epoch+1:3d} | lr={lr:.5f} | "
              f"loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if epoch % EVAL_EVERY == 0 or epoch == EPOCHS - 1:
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                model.save_weights(ckpt_path)
                print(f"  -> New best: {val_acc:.4f}, saved.")
            else:
                patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"  Early stopping at epoch {epoch+1}.")
            break

    # 加载最优模型，测试集评估
    model.load_weights(ckpt_path)
    test_acc, test_loss = evaluate_tencrop(model, test_ds)
    print(f"\nBest val_acc={best_val_acc:.4f}, Test acc={test_acc:.4f}")

    save_results(history, model, test_ds, test_acc)
    print(f"Done. Results saved to: {OUTPUT_DIR}")


def evaluate_tencrop(model, dataset):
    total_correct = 0
    total_loss = 0.0
    total_samples = 0
    for crops, labels in dataset:
        bs = crops.shape[0]
        crops_flat = tf.reshape(crops, [-1, 40, 40, 1])
        logits = model(crops_flat, training=False)
        logits = tf.cast(logits, tf.float32)
        logits = tf.reshape(logits, [bs, 10, -1])
        avg_logits = tf.reduce_mean(logits, axis=1)
        loss = soft_cross_entropy(labels, avg_logits)
        preds = tf.argmax(avg_logits, axis=1, output_type=tf.int32)
        true_cls = tf.argmax(labels, axis=1, output_type=tf.int32)
        total_correct += tf.reduce_sum(
            tf.cast(tf.equal(preds, true_cls), tf.int32)).numpy()
        total_loss += loss.numpy() * bs
        total_samples += bs
    return total_correct / total_samples, total_loss / total_samples


def save_results(history, model, test_ds, test_acc):
    """保存训练历史、曲线图、混淆矩阵"""
    # 保存history
    with open(os.path.join(OUTPUT_DIR, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # 训练曲线
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], 'g', label='Train')
    plt.plot(history['val_accuracy'], 'b', label='Val')
    plt.title('Accuracy (v4)')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], 'g', label='Train')
    plt.plot(history['val_loss'], 'b', label='Val')
    plt.title('Loss (v4)')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
    plt.close()

    # 混淆矩阵
    y_true, y_pred = [], []
    for crops, labels in test_ds:
        bs = crops.shape[0]
        crops_flat = tf.reshape(crops, [-1, 40, 40, 1])
        logits = model(crops_flat, training=False)
        logits = tf.cast(logits, tf.float32)
        logits = tf.reshape(logits, [bs, 10, -1])
        avg_logits = tf.reduce_mean(logits, axis=1)
        y_true.extend(tf.argmax(labels, axis=1).numpy())
        y_pred.extend(tf.argmax(avg_logits, axis=1).numpy())

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(10, 8))
    plt.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix (v4) - Test Acc: {test_acc*100:.2f}%')
    plt.colorbar()
    ticks = np.arange(NUM_CLASSES)
    plt.xticks(ticks, EMOTION_LABELS, rotation=45)
    plt.yticks(ticks, EMOTION_LABELS)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f'{cm[i,j]}', ha='center', va='center',
                     color='white' if cm_norm[i, j] > 0.5 else 'black')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print(f"Confusion matrix saved.")


if __name__ == '__main__':
    train()
