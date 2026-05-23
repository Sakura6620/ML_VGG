import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50

IMG_SIZE = 96


class FER_ResNet50(Model):
    def __init__(self, num_classes=7, drop_rate=0.4):
        super(FER_ResNet50, self).__init__()
        self.base = ResNet50(
            weights='imagenet', include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        self.base.trainable = False
        self.gap = layers.GlobalAveragePooling2D()
        self.fc1 = layers.Dense(512)
        self.bn1 = layers.BatchNormalization()
        self.dropout = layers.Dropout(drop_rate)
        self.fc2 = layers.Dense(num_classes, dtype='float32')

    def call(self, x, training=False):
        x = self.base(x, training=training)
        x = self.gap(x)
        x = tf.nn.relu(self.bn1(self.fc1(x), training=training))
        x = self.dropout(x, training=training)
        x = self.fc2(x)
        return x

    def unfreeze(self, num_layers=20):
        """解冻骨干网络最后num_layers层用于微调"""
        self.base.trainable = True
        for layer in self.base.layers[:-num_layers]:
            layer.trainable = False
