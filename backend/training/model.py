"""Custom lightweight 4-block Convolutional Neural Network (Functional API).

No pretrained external backbones (e.g., MobileNetV2) are used.
Using the Keras Functional API ensures clean input/output graph access for
genuine TensorFlow GradientTape Grad-CAM on layer `conv4_conv`.
"""

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import Model, layers

from app.config import CLASS_NAMES, GRADCAM_LAYER_NAME, INPUT_SHAPE


def build_neuroscan_cnn(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = len(CLASS_NAMES),
    learning_rate: float = 1e-3,
) -> Model:
    """Build and compile the custom NeuroScan AI 4-block CNN."""
    inputs = layers.Input(shape=input_shape, name="input_mri")

    # Block 1: 32 filters (strides=2 for efficient CPU training & 14x14 Grad-CAM map)
    x = layers.Conv2D(
        32, (3, 3), strides=(2, 2), padding="same", use_bias=False, name="conv1_conv"
    )(inputs)
    x = layers.BatchNormalization(name="conv1_bn")(x)
    x = layers.Activation("relu", name="conv1_relu")(x)
    x = layers.MaxPooling2D((2, 2), name="conv1_pool")(x)

    # Block 2: 64 filters
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2_conv")(x)
    x = layers.BatchNormalization(name="conv2_bn")(x)
    x = layers.Activation("relu", name="conv2_relu")(x)
    x = layers.MaxPooling2D((2, 2), name="conv2_pool")(x)

    # Block 3: 128 filters
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3_conv")(x)
    x = layers.BatchNormalization(name="conv3_bn")(x)
    x = layers.Activation("relu", name="conv3_relu")(x)
    x = layers.MaxPooling2D((2, 2), name="conv3_pool")(x)

    # Block 4: 256 filters — identifiable final Conv2D layer for Grad-CAM
    x = layers.Conv2D(
        256, (3, 3), padding="same", use_bias=False, name=GRADCAM_LAYER_NAME
    )(x)
    x = layers.BatchNormalization(name="conv4_bn")(x)
    x = layers.Activation("relu", name="conv4_relu")(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.4, name="head_dropout")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.3, name="head_dense_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="NeuroScan_Custom_CNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    cnn = build_neuroscan_cnn()
    cnn.summary()
