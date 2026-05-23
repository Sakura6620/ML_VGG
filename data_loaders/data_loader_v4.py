import numpy as np
import pandas as pd
import tensorflow as tf

FER2013_PATH = '/root/autodl-tmp/ML_Finalwork0.2/data/FER-2013/fer2013.csv'
FERPLUS_PATH = '/root/autodl-tmp/FERPlus_repo/fer2013new.csv'

EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
NUM_CLASSES = 7


def load_ferplus(fer_path=FER2013_PATH, ferplus_path=FERPLUS_PATH):
    """加载FER2013图像 + FER+软标签，过滤NF和unknown主导的样本"""
    fer_df = pd.read_csv(fer_path)
    fp_df = pd.read_csv(ferplus_path)

    vote_cols = ['anger', 'disgust', 'fear', 'happiness',
                 'sadness', 'surprise', 'neutral']
    votes = fp_df[vote_cols].values.astype(np.float32)

    nf_votes = fp_df['NF'].values
    unknown_votes = fp_df['unknown'].values

    valid_mask = (nf_votes < 3) & (unknown_votes < 3) & (votes.sum(axis=1) >= 4)

    result = {}
    for usage in ['Training', 'PrivateTest', 'PublicTest']:
        usage_mask = (fer_df['Usage'] == usage).values & valid_mask
        subset_pixels = fer_df.loc[usage_mask, 'pixels']
        subset_votes = votes[usage_mask]

        n = usage_mask.sum()
        images = np.zeros((n, 48, 48, 1), dtype=np.float32)
        for i, pixels_str in enumerate(subset_pixels):
            pixels = np.fromstring(pixels_str, dtype=int, sep=' ')
            images[i] = pixels.reshape(48, 48, 1).astype(np.float32) / 255.0

        vote_sums = subset_votes.sum(axis=1, keepdims=True)
        vote_sums = np.maximum(vote_sums, 1.0)
        soft_labels = subset_votes / vote_sums

        result[usage] = (images, soft_labels)
        print(f"  {usage}: {n} samples (filtered "
              f"{(fer_df['Usage']==usage).sum()-n} noisy)")

    return result


def ten_crop_batch(images, crop_size=40):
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


@tf.function
def gpu_augment_batch(images):
    """全部增强在GPU上批量执行：随机裁剪48->40 + 翻转 + 随机遮挡"""
    bs = tf.shape(images)[0]
    # 随机裁剪 48x48 -> 40x40
    images = tf.image.random_crop(
        images, size=[bs, 40, 40, 1])
    # 随机水平翻转
    images = tf.image.random_flip_left_right(images)
    # RandomErasing
    eh, ew = 10, 10
    tops = tf.random.uniform([bs], 0, 30, dtype=tf.int32)
    lefts = tf.random.uniform([bs], 0, 30, dtype=tf.int32)
    row_idx = tf.range(40)
    col_idx = tf.range(40)
    row_mask = tf.logical_and(
        row_idx[tf.newaxis, :] >= tops[:, tf.newaxis],
        row_idx[tf.newaxis, :] < tops[:, tf.newaxis] + eh
    )
    col_mask = tf.logical_and(
        col_idx[tf.newaxis, :] >= lefts[:, tf.newaxis],
        col_idx[tf.newaxis, :] < lefts[:, tf.newaxis] + ew
    )
    mask_2d = tf.logical_and(row_mask[:, :, tf.newaxis], col_mask[:, tf.newaxis, :])
    apply_prob = tf.random.uniform([bs]) < 0.5
    mask_2d = tf.logical_and(mask_2d, apply_prob[:, tf.newaxis, tf.newaxis])
    erase = 1.0 - tf.cast(mask_2d, images.dtype)[:, :, :, tf.newaxis]
    return images * erase


def mixup_batch(images, labels, alpha=0.4):
    """Mixup: Beta分布采样混合系数"""
    batch_size = tf.shape(images)[0]
    gamma1 = tf.random.gamma([batch_size], alpha, 1.0)
    gamma2 = tf.random.gamma([batch_size], alpha, 1.0)
    lam = gamma1 / (gamma1 + gamma2 + 1e-8)
    lam_img = tf.reshape(lam, [batch_size, 1, 1, 1])
    lam_lbl = tf.reshape(lam, [batch_size, 1])
    indices = tf.random.shuffle(tf.range(batch_size))
    images = lam_img * images + (1.0 - lam_img) * tf.gather(images, indices)
    labels = lam_lbl * labels + (1.0 - lam_lbl) * tf.gather(labels, indices)
    return images, labels


def get_datasets_v4(batch_size=256):
    """高吞吐数据加载：训练集直接喂48x48原图，增强全在GPU做"""
    print("Loading FER+ dataset...")
    data = load_ferplus()

    x_train, y_train = data['Training']
    x_val, y_val = data['PrivateTest']
    x_test, y_test = data['PublicTest']

    # 训练集：不做CPU增强，直接batch喂GPU
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = (train_ds
                .shuffle(len(x_train))
                .batch(batch_size, drop_remainder=True)
                .prefetch(tf.data.AUTOTUNE))

    # 验证/测试集：预计算TenCrop
    print("Preparing TenCrop for val/test sets...")
    val_crops = ten_crop_batch(x_val)
    test_crops = ten_crop_batch(x_test)

    val_ds = tf.data.Dataset.from_tensor_slices((val_crops, y_val))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((test_crops, y_test))
    test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds
