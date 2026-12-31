import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

def embed(model, batch):
    """Image features (0-255 images in, one unit vector per image out)."""
    rescale = next(l for l in model.layers if isinstance(l, layers.Rescaling))
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    gap = next(l for l in model.layers
               if isinstance(l, layers.GlobalAveragePooling2D))
    f = gap(base(rescale(tf.convert_to_tensor(batch, tf.float32)),
                 training=False)).numpy()
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)