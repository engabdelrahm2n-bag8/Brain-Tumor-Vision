import tensorflow as tf
import os
from config import PROCESSED_DIR, IMG_SIZE, BATCH_SIZE, SEED


def make_dataset(split, augment=False, batch_size=BATCH_SIZE):
    directory = os.path.join(PROCESSED_DIR, split)

    ds = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="binary",
        class_names=["no_tumor", "tumor"],
        color_mode="rgb",
        batch_size=batch_size,
        image_size=IMG_SIZE,
        shuffle=(split == "train"),
        seed=SEED,
    )

    normalization = tf.keras.layers.Rescaling(1.0 / 255.0)

    if augment:
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomBrightness(0.15),
            tf.keras.layers.RandomContrast(0.15),
        ])
        ds = ds.map(
            lambda x, y: (augmentation(normalization(x), training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.map(
            lambda x, y: (normalization(x), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.prefetch(buffer_size=tf.data.AUTOTUNE)


def get_class_names(split="train"):
    directory = os.path.join(PROCESSED_DIR, split)
    ds = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="binary",
        class_names=["no_tumor", "tumor"],
        batch_size=1,
        image_size=IMG_SIZE,
        shuffle=False,
    )
    return ds.class_names
