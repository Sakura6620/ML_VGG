import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

DATA_PATH = '/root/autodl-tmp/ML_Finalwork0.2/data/FER-2013/fer2013.csv'
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
IMG_SIZE = 96


def load_fer2013(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def prepare_data(data):
    images = np.zeros((len(data), 48, 48, 1), dtype=np.float32)
    labels = np.array(list(map(int, data['emotion'])), dtype=np.int32)
    for i, row in enumerate(data.index):
        pixels = np.array(data.loc[row, 'pixels'].split(), dtype=int)
        images[i] = pixels.reshape(48, 48, 1).astype(np.float32) / 255.0
    return images, labels


def batch_to_rgb(images, target_size):
    """批量 resize + 灰度转RGB + ResNet50 caffe预处理"""
    resized = tf.image.resize(images, [target_size, target_size]).numpy()
    rgb = np.repeat(resized, 3, axis=-1)
    rgb = preprocess_input(rgb * 255.0)
    return rgb.astype(np.float32)


def ten_crop_precompute(images, crop_size=40):
    """预计算TenCrop -> 96x96 RGB float32"""
    n = len(images)
    h, w, cs = 48, 48, crop_size
    offsets = [
        (0, 0), (0, w-cs), (h-cs, 0), (h-cs, w-cs),
        ((h-cs)//2, (w-cs)//2)
    ]
    result = np.zeros((n, 10, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    for j, (top, left) in enumerate(offsets):
        crop = images[:, top:top+cs, left:left+cs, :]
        flip = crop[:, :, ::-1, :]
        result[:, 2*j] = batch_to_rgb(crop, IMG_SIZE)
        result[:, 2*j+1] = batch_to_rgb(flip, IMG_SIZE)
    print(f"  TenCrop done: {n} images, {result.nbytes/1e9:.1f} GB")
    return result


def get_datasets_v3(path=DATA_PATH, train_batch=512, eval_batch=64):
    """
    高吞吐数据加载:
    - 全部预计算为float32，from_tensor_slices直接喂GPU
    - 无tf.data.map，零CPU开销
    - 增强在GPU训练步内执行
    """
    df = load_fer2013(path)

    x_train, y_train = prepare_data(df[df['Usage'] == 'Training'])
    x_val, y_val = prepare_data(df[df['Usage'] == 'PrivateTest'])
    x_test, y_test = prepare_data(df[df['Usage'] == 'PublicTest'])
    del df

    print("Pre-computing training data -> 96x96 RGB...")
    train_rgb = batch_to_rgb(x_train, IMG_SIZE)
    del x_train
    print(f"  Done: {len(train_rgb)} images, {train_rgb.nbytes/1e9:.1f} GB")

    print("Pre-computing val TenCrop...")
    val_crops = ten_crop_precompute(x_val)
    del x_val

    print("Pre-computing test TenCrop...")
    test_crops = ten_crop_precompute(x_test)
    del x_test

    train_ds = tf.data.Dataset.from_tensor_slices((train_rgb, y_train))
    train_ds = (train_ds
                .shuffle(len(train_rgb))
                .batch(train_batch, drop_remainder=True)
                .prefetch(tf.data.AUTOTUNE))
    del train_rgb

    val_ds = tf.data.Dataset.from_tensor_slices((val_crops, y_val))
    val_ds = val_ds.batch(eval_batch).prefetch(tf.data.AUTOTUNE)
    del val_crops

    test_ds = tf.data.Dataset.from_tensor_slices((test_crops, y_test))
    test_ds = test_ds.batch(eval_batch).prefetch(tf.data.AUTOTUNE)
    del test_crops

    return train_ds, val_ds, test_ds
