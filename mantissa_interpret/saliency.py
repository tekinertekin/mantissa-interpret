"""Vanilla gradient saliency (Simonyan, Vedaldi & Zisserman, 2014).

The first-order answer to "which input pixels would change this class score
the most?" is simply the gradient of that score with respect to the input.
We run one forward pass to prime the layers, seed the gradient of the target
logit, and backpropagate all the way to the pixels — using the same layer
``backward`` passes the model trains with, only carried one step further (to
the input instead of stopping at the first layer's weights).
"""
import numpy as np

from ._common import backward, check_class, check_image, forward, scale_to_peak

__all__ = ["saliency_map"]


def saliency_map(model, image, target_class=None, normalize=True):
    """Gradient-magnitude saliency heatmap for one image.

    Parameters
    ----------
    model : fitted ``mantissa_cnn.Sequential``
    image : array (C, H, W), float32 (or uint8, scaled to [0, 1])
    target_class : int, optional
        Class whose score to differentiate. ``None`` uses the predicted class.
    normalize : bool
        False returns the gradient magnitudes themselves; the default scales
        their peak to 1.

    Returns
    -------
    heat : array (H, W), float32
        Per-pixel ``|d score_c / d pixel|``, reduced over channels by max.

    Notes
    -----
    Differentiates the raw class *logit* (pre-softmax), the standard choice:
    it isolates evidence for the class without the softmax coupling every class
    into the gradient.
    """
    image = check_image(model, image)
    logits, _ = forward(model, image)
    target_class = check_class(target_class, logits)
    # All the way to the pixels; training stops at the first layer's weights.
    grad = backward(model, target_class, len(logits), down_to=0)     # (C, H, W)
    heat = np.abs(grad).max(axis=0)
    return scale_to_peak(heat) if normalize else heat
