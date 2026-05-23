import numpy as np
import pandas as pd
import tensorflow as tf


DATA_PATH = '/root/autodl-tmp/ML_Finalwork0.2/data/FER-2013/fer2013.csv'
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']


def load_fer2013(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def prepare_data(data):
    images = np.zeros((len(data), 48, 48, 1), dtype=np.float32)
    labels = np.array(list(map(int, data['emotion'])), dtype=np.int32)

    for i, row in enumerate(data.index):
        pixels = np.fromstring(data.loc[row, 'pixels'], dtype=int, sep=' ')
        images[i] = pixels.reshape(48, 48, 1).astype(np.float32) / 255.0

    return images, labels


def augment_image(image, label):
    image = tf.image.random_crop(image, size=[40, 40, 1])
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    return image, label


def preprocess_test(image, label):
    image = tf.image.resize_with_crop_or_pad(image, 40, 40)
    return image, label


def get_datasets(path=DATA_PATH, batch_size=64, augment=True):
    df = load_fer2013(path)

    x_train, y_train = prepare_data(df[df['Usage'] == 'Training'])
    x_val, y_val = prepare_data(df[df['Usage'] == 'PrivateTest'])
    x_test, y_test = prepare_data(df[df['Usage'] == 'PublicTest'])

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val))
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))

    if augment:
        train_ds = train_ds.shuffle(10000).map(
            augment_image, num_parallel_calls=tf.data.AUTOTUNE
        ).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    else:
        train_ds = train_ds.shuffle(10000).map(
            preprocess_test, num_parallel_calls=tf.data.AUTOTUNE
        ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_ds = val_ds.map(
        preprocess_test, num_parallel_calls=tf.data.AUTOTUNE
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test_ds = test_ds.map(
        preprocess_test, num_parallel_calls=tf.data.AUTOTUNE
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds
