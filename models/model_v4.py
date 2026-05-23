import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers


class SEBlock(layers.Layer):
    """Squeeze-and-Excitation: 学习通道间依赖关系，自动加权重要通道"""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.gap = layers.GlobalAveragePooling2D()
        self.fc1 = layers.Dense(channels // reduction, activation='relu')
        self.fc2 = layers.Dense(channels, activation='sigmoid')

    def call(self, x):
        w = self.gap(x)
        w = self.fc1(w)
        w = self.fc2(w)
        return x * w[:, tf.newaxis, tf.newaxis, :]


class VGG_SE(Model):
    """VGG + SE注意力 + 更宽通道，用于FER2013表情识别"""
    def __init__(self, num_classes=7, drop_rate=0.5, l2_reg=1e-4):
        super(VGG_SE, self).__init__()
        reg = regularizers.l2(l2_reg)

        # Block 1: 40x40 -> 20x20
        self.conv1a = layers.Conv2D(64, 3, padding='same', kernel_regularizer=reg)
        self.bn1a = layers.BatchNormalization()
        self.conv1b = layers.Conv2D(64, 3, padding='same', kernel_regularizer=reg)
        self.bn1b = layers.BatchNormalization()
        self.se1 = SEBlock(64)

        # Block 2: 20x20 -> 10x10
        self.conv2a = layers.Conv2D(128, 3, padding='same', kernel_regularizer=reg)
        self.bn2a = layers.BatchNormalization()
        self.conv2b = layers.Conv2D(128, 3, padding='same', kernel_regularizer=reg)
        self.bn2b = layers.BatchNormalization()
        self.se2 = SEBlock(128)

        # Block 3: 10x10 -> 5x5
        self.conv3a = layers.Conv2D(256, 3, padding='same', kernel_regularizer=reg)
        self.bn3a = layers.BatchNormalization()
        self.conv3b = layers.Conv2D(256, 3, padding='same', kernel_regularizer=reg)
        self.bn3b = layers.BatchNormalization()
        self.se3 = SEBlock(256)

        # Block 4: 5x5 -> 2x2
        self.conv4a = layers.Conv2D(512, 3, padding='same', kernel_regularizer=reg)
        self.bn4a = layers.BatchNormalization()
        self.conv4b = layers.Conv2D(512, 3, padding='same', kernel_regularizer=reg)
        self.bn4b = layers.BatchNormalization()
        self.se4 = SEBlock(512)

        self.pool = layers.MaxPooling2D(pool_size=2, strides=2)
        self.flatten = layers.Flatten()

        self.fc1 = layers.Dense(2048, kernel_regularizer=reg)
        self.bn_fc1 = layers.BatchNormalization()
        self.fc2 = layers.Dense(1024, kernel_regularizer=reg)
        self.bn_fc2 = layers.BatchNormalization()
        self.fc3 = layers.Dense(num_classes)

        self.dropout = layers.Dropout(drop_rate)

    def call(self, x, training=False):
        x = tf.nn.relu(self.bn1a(self.conv1a(x), training=training))
        x = tf.nn.relu(self.bn1b(self.conv1b(x), training=training))
        x = self.se1(x)
        x = self.pool(x)

        x = tf.nn.relu(self.bn2a(self.conv2a(x), training=training))
        x = tf.nn.relu(self.bn2b(self.conv2b(x), training=training))
        x = self.se2(x)
        x = self.pool(x)

        x = tf.nn.relu(self.bn3a(self.conv3a(x), training=training))
        x = tf.nn.relu(self.bn3b(self.conv3b(x), training=training))
        x = self.se3(x)
        x = self.pool(x)

        x = tf.nn.relu(self.bn4a(self.conv4a(x), training=training))
        x = tf.nn.relu(self.bn4b(self.conv4b(x), training=training))
        x = self.se4(x)
        x = self.pool(x)

        x = self.flatten(x)
        x = tf.nn.relu(self.bn_fc1(self.fc1(x), training=training))
        x = self.dropout(x, training=training)
        x = tf.nn.relu(self.bn_fc2(self.fc2(x), training=training))
        x = self.dropout(x, training=training)
        x = self.fc3(x)
        return x
