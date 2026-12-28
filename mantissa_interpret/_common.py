"""Input checks, forward/backward passes and scaling shared by the methods."""
import numpy as np

from mantissa_nn.batches import as_samples, check_finite

__all__ = ["check_image", "check_class", "forward", "backward", "scale_to_peak"]


def check_image(model, image):
    """One (C, H, W) image as float32, of the shape the model was built for."""
    expect = getattr(model.layers[0], "in_shape", None)
    if expect is None:
        raise ValueError("model has no parameters — call build(in_shape) or fit() first")
    image = as_samples(image, uint8_images=True)
    if image.shape != tuple(expect):
        raise ValueError(f"image must have shape {tuple(expect)} (C, H, W), "
                         f"got {image.shape}")
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    check_finite(image, "image")
    return image


def check_class(target_class, logits) -> int:
    """target_class, or the predicted one for None."""
    if target_class is None:
        return int(logits.argmax())
    if not 0 <= int(target_class) < len(logits):
        raise ValueError(f"target_class must be in [0, {len(logits)}), "
                         f"got {target_class}")
    return int(target_class)


def forward(model, image, keep=None):
    """Run one image up. Returns (logits, copy of layer ``keep``'s output)."""
    h = image[None]
    kept = None
    for i, layer in enumerate(model.layers):
        h = layer.forward(h, model._backend)
        if i == keep:
            kept = np.array(h[0])
    return np.array(h[0]), kept


def backward(model, target_class, n_classes, down_to):
    """Gradient of one class logit with respect to the input of layer
    ``down_to``, after forward()."""
    grad = np.zeros((1, n_classes), dtype=np.float32)
    grad[0, target_class] = 1.0
    for layer in reversed(model.layers[down_to:]):
        grad = layer.backward(grad, model._backend, need_dx=True)
    return np.array(grad[0])


def scale_to_peak(heat):
    """Divide by the maximum, so the strongest pixel is 1; all-zero stays."""
    peak = heat.max()
    return (heat / peak if peak > 0 else heat).astype(np.float32)
