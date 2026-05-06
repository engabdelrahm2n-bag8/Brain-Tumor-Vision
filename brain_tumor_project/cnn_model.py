import tensorflow as tf
from config import IMG_SIZE, LEARNING_RATE


def build_cnn(input_shape=(*IMG_SIZE, 3)):
    inputs = tf.keras.Input(shape=input_shape, name="input")

    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", name="conv1")(inputs)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.Activation("relu", name="relu1")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool1")(x)

    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.Activation("relu", name="relu2")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool2")(x)

    x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", name="conv3")(x)
    x = tf.keras.layers.BatchNormalization(name="bn3")(x)
    x = tf.keras.layers.Activation("relu", name="relu3")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool3")(x)

    x = tf.keras.layers.Conv2D(256, (3, 3), padding="same", name="conv4")(x)
    x = tf.keras.layers.BatchNormalization(name="bn4")(x)
    x = tf.keras.layers.Activation("relu", name="relu4")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool4")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="fc1")(x)
    x = tf.keras.layers.Dropout(0.5, name="drop1")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="fc2")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop2")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="BrainTumorCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


if __name__ == "__main__":
    m = build_cnn()
    m.summary()
