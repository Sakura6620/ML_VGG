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


def ten_crop_batch(images, crop_size=40):
    """
    TenCrop: 从48x48图像裁剪10个40x40子图(4角+中心+各自水平翻转)。
    推理时对10个预测取平均，减少随机性，提升约2-3%准确率。
    """
    n = len(images)
    h, w, cs = 48, 48, crop_size
    offsets = [
        (0, 0), (0, w-cs), (h-cs, 0), (h-cs, w-cs),
        ((h-cs)//2, (w-cs)//2)
    ]
    crops = np.zeros((n, 10, cs, cs, 1), dtype=np.float32)
    for i, img in enumerate(images):
        for j, (top, left) in enumerate(offsets):
            crop = img[top:top+cs, left:left+cs, :]
            crops[i, 2*j] = crop
            crops[i, 2*j+1] = crop[:, ::-1, :]
    return crops


def augment_train(image, label):
    """
    原论文完整数据增强（纯TF操作）:
    1. RandomResizedCrop - 随机缩放裁剪，模拟不同尺度人脸
    2. RandomTranslate - 随机平移，增强空间位置不变性
    3. RandomHorizontalFlip - 水平翻转，利用人脸对称性
    4. RandomErasing - 随机遮挡，迫使网络学习多个局部特征
    """
    # 1. RandomResizedCrop: 随机缩放后裁剪回48x48
    scale = tf.random.uniform([], 0.8, 1.2)
    new_h = tf.cast(48.0 * scale, tf.int32)
    new_w = tf.cast(48.0 * scale, tf.int32)
    image = tf.image.resize(image, [new_h, new_w])
    image = tf.image.resize_with_crop_or_pad(image, 48, 48)

    # 2. RandomTranslate: 随机平移 (±20%)
    if tf.random.uniform([]) < 0.5:
        padded = tf.image.pad_to_bounding_box(image, 10, 10, 68, 68)
        image = tf.image.random_crop(padded, size=[48, 48, 1])

    # 3. RandomHorizontalFlip
    image = tf.image.random_flip_left_right(image)

    # 4. 裁剪到40x40 (随机位置)
    image = tf.image.random_crop(image, size=[40, 40, 1])

    # 5. RandomErasing: 随机遮挡一个矩形区域
    if tf.random.uniform([]) < 0.5:
        eh = tf.random.uniform([], 4, 12, dtype=tf.int32)
        ew = tf.random.uniform([], 4, 12, dtype=tf.int32)
        et = tf.random.uniform([], 0, 40 - eh, dtype=tf.int32)
        el = tf.random.uniform([], 0, 40 - ew, dtype=tf.int32)
        pad_top = et
        pad_bottom = 40 - et - eh
        pad_left = el
        pad_right = 40 - el - ew
        erase_block = tf.zeros([eh, ew, 1])
        erase_mask = tf.pad(erase_block, [
            [pad_top, pad_bottom], [pad_left, pad_right], [0, 0]
        ], constant_values=1.0)
        image = image * erase_mask

    return image, label


def get_datasets_v2(path=DATA_PATH, batch_size=64):
    """加载数据集，训练集使用完整增强，验证/测试集使用TenCrop。"""
    df = load_fer2013(path)

    x_train, y_train = prepare_data(df[df['Usage'] == 'Training'])
    x_val, y_val = prepare_data(df[df['Usage'] == 'PrivateTest'])
    x_test, y_test = prepare_data(df[df['Usage'] == 'PublicTest'])

    # 训练集: 完整数据增强
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(10000).map(
        augment_train, num_parallel_calls=tf.data.AUTOTUNE
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # 验证/测试集: TenCrop预处理
    print("Preparing TenCrop for val/test sets...")
    val_crops = ten_crop_batch(x_val)
    test_crops = ten_crop_batch(x_test)

    val_ds = tf.data.Dataset.from_tensor_slices((val_crops, y_val))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((test_crops, y_test))
    test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds
