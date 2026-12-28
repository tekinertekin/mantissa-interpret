"""Occlusion sensitivity maps (Zeiler & Fergus, 2014).

Slide a small patch over the image, blank it out, and watch the target class
probability. Wherever hiding a region makes the class probability fall the
most, that region mattered most to the prediction. It needs nothing but the
model's forward pass, so it works for any classifier — no gradients, no
assumptions about the architecture.
"""
import numpy as np

from mantissa_nn.batches import infer

from ._common import check_class, check_image, scale_to_peak

__all__ = ["occlusion_map"]

# Most images per forward pass, the untouched one included. On minivgg 32 takes
# about 5% longer, and 128 is no faster but needs twice the memory.
_BATCH = 64


def _positions(size, patch, stride):
    """Window offsets, always ending flush with the far edge."""
    at = list(range(0, size - patch + 1, stride))
    if at[-1] != size - patch:
        at.append(size - patch)
    return at


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def occlusion_map(model, image, target_class=None, patch=7, stride=3, fill=0.0,
                  score="prob", normalize=True):
    """Occlusion sensitivity heatmap for one image.

    Parameters
    ----------
    model : fitted ``mantissa_cnn.Sequential``
    image : array (C, H, W), float32 (or uint8, scaled to [0, 1])
    target_class : int, optional
        Class to explain. ``None`` uses the model's own predicted class.
    patch : int
        Side length of the square occluding window.
    stride : int
        Step between window positions (smaller = finer + slower).
    fill : float
        Value written into the occluded window. ``0.0`` blacks it out; the
        image mean is a common neutral choice.
    score : {"prob", "logit"}
        What must fall: the class probability, as in the paper, or its logit.
        A probability close to 1 hardly moves even when the model has become
        much less sure; the logit does.
    normalize : bool
        False returns the average drop itself, negative where hiding the
        pixels *helps* the class. The default keeps the positive part and
        scales its peak to 1, which makes a drop of 0.9 and one of 0.0001
        look the same.

    Returns
    -------
    heat : array (H, W), float32
    """
    image = check_image(model, image)
    C, H, W = image.shape
    patch, stride = int(patch), int(stride)
    if patch < 1 or stride < 1:
        raise ValueError(f"patch and stride must be at least 1, got {patch}, {stride}")
    if patch > H or patch > W:
        raise ValueError(f"patch {patch} larger than image {H}x{W}")
    if score not in ("prob", "logit"):
        raise ValueError(f"score must be 'prob' or 'logit', got {score!r}")

    windows = [(y, x) for y in _positions(H, patch, stride)
               for x in _positions(W, patch, stride)]
    # Row 0 of every batch is the untouched image, and batches keep their size
    # to the end, so the reference is computed like the rows it is compared with.
    n_batches = -(-len(windows) // (_BATCH - 1))
    per_batch = -(-len(windows) // n_batches)       # even split, rounded up
    batch = np.empty((per_batch + 1, C, H, W), dtype=np.float32)
    heat = np.zeros((H, W), dtype=np.float64)
    count = np.zeros((H, W), dtype=np.int64)
    for s in range(0, len(windows), per_batch):
        part = windows[s:s + per_batch]
        batch[...] = image
        for row, (y, x) in enumerate(part, start=1):
            batch[row, :, y:y + patch, x:x + patch] = fill
        z = infer(model.layers, batch, (model.n_classes_,), model._backend,
                  chunk=len(batch)).astype(np.float64)
        target_class = check_class(target_class, z[0])
        value = (z if score == "logit" else _softmax(z))[:, target_class]
        for row, (y, x) in enumerate(part, start=1):
            # Some BLAS kernels round a row by its place in the batch, and
            # scaling to the peak would turn that noise into a map.
            if not np.array_equal(batch[row], image):
                heat[y:y + patch, x:x + patch] += value[0] - value[row]
            count[y:y + patch, x:x + patch] += 1

    # Average over the windows that covered a pixel. With stride > patch some
    # pixels were never covered; they stay 0.
    heat /= np.maximum(count, 1)
    if normalize:
        return scale_to_peak(np.maximum(heat, 0.0))
    return heat.astype(np.float32)
