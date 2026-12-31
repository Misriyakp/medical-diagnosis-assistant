import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

def overlay(model, arr):
    """arr: 224x224x3 image with values 0-255. Returns an RGB heatmap image."""
    rescale = next(l for l in model.layers if isinstance(l, layers.Rescaling))
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    gap = next(l for l in model.layers
               if isinstance(l, layers.GlobalAveragePooling2D))
    dense = next(l for l in model.layers if isinstance(l, layers.Dense))

    x = tf.convert_to_tensor(arr[None], dtype=tf.float32)
    with tf.GradientTape() as tape:
        fmap = base(rescale(x), training=False)
        tape.watch(fmap)
        score = dense(gap(fmap))[:, 0]
    grads = tape.gradient(score, fmap)

    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(fmap * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam).numpy()
    cam = cam / (cam.max() + 1e-8)

    cam = cv2.resize(cam, (224, 224))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(arr.astype("uint8"), 0.6, heat, 0.4, 0)