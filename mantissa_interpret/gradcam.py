"""Grad-CAM (Selvaraju et al., 2017).

Saliency is per-pixel and noisy; Grad-CAM is per-region and class-
discriminative. It works at a convolutional layer, where each channel is a
learned feature detector over a coarse spatial grid. For a target class we
weight every channel by how much its activation *increasing* would raise the
class score (the average gradient), sum the channels with those weights, and
keep the positive part. The result is a coarse map of "where the evidence for
this class lives", which we upsample back to the image.

We reuse exactly the forward/backward the model trains with: capture the target
conv layer's output on the way up, backpropagate the target logit down to that
same layer to get its gradient, and combine.
"""
import numpy as np
from mantissa_cnn.layers import Conv2D, MaxPool2D

from ._common import backward, check_class, check_image, forward, scale_to_peak

__all__ = ["grad_cam"]


def _grid(layers, axis):
    """(first, step): the pixel that cell 0 of the last layer's output is
    centered on, and the distance between neighbouring cells, along one axis
    (0 = height). An unpadded 5-wide kernel, for example, moves the first cell
    two pixels in."""
    first, step = 0.0, 1
    for layer in layers:
        if isinstance(layer, Conv2D):
            size, pad = (layer.kh, layer.kw)[axis], layer.pad
        elif isinstance(layer, MaxPool2D):
            size, pad = layer.pool, 0
        else:
            raise ValueError(f"cannot place {type(layer).__name__} on the image")
        first += step * ((size - 1) / 2 - pad)
        step *= layer.stride
    return first, step


def _upsample(cam, grids, out_hw):
    """Bilinear interpolation of the cells at their true positions; pixels
    beyond the outermost centers take the nearest cell's value."""
    for axis, ((first, step), size) in enumerate(zip(grids, out_hw)):
        n = cam.shape[axis]
        at = np.clip((np.arange(size) - first) / step, 0, n - 1)
        low = np.floor(at).astype(int)
        high = np.minimum(low + 1, n - 1)
        part = (at - low).reshape((-1, 1) if axis == 0 else (1, -1))
        cam = cam.take(low, axis) * (1 - part) + cam.take(high, axis) * part
    return cam


def grad_cam(model, image, target_class=None, target_layer=None, normalize=True):
    """Grad-CAM heatmap for one image.

    Parameters
    ----------
    model : fitted ``mantissa_cnn.Sequential``
    image : array (C, H, W), float32 (or uint8, scaled to [0, 1])
    target_class : int, optional
        Class to explain. ``None`` uses the predicted class.
    target_layer : int or Conv2D, optional
        Which convolutional layer to read. ``None`` uses the *last* Conv2D
        (the standard, most class-specific choice). A number is an index into
        ``model.layers`` and may be negative.
    normalize : bool
        False returns the weighted activations themselves; the default scales
        their peak to 1.

    Returns
    -------
    heat : array (H, W), float32
    """
    image = check_image(model, image)
    layers = model.layers
    if target_layer is None:
        convs = [i for i, l in enumerate(layers) if isinstance(l, Conv2D)]
        if not convs:
            raise ValueError("model has no Conv2D layer to run Grad-CAM on")
        target = convs[-1]
    elif isinstance(target_layer, Conv2D):
        target = layers.index(target_layer)
    else:
        target = range(len(layers))[target_layer]
        if not isinstance(layers[target], Conv2D):
            raise ValueError(f"target_layer {target_layer} is a "
                             f"{type(layers[target]).__name__}, not a Conv2D")

    logits, A = forward(model, image, keep=target)                  # (K, h, w)
    target_class = check_class(target_class, logits)
    dA = backward(model, target_class, len(logits), down_to=target + 1)

    alpha = dA.mean(axis=(1, 2))                                    # (K,)
    cam = np.maximum(np.tensordot(alpha, A, axes=1), 0.0)           # (h, w)
    grids = [_grid(layers[:target + 1], axis) for axis in (0, 1)]
    cam = _upsample(cam, grids, image.shape[1:])
    return scale_to_peak(cam) if normalize else cam.astype(np.float32)
