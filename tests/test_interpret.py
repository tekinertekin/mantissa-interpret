"""Each method against something computed independently of it."""
import numpy as np
import pytest

import mantissa_cnn._engine as eng
from mantissa_cnn import Conv2D, Dense, Flatten, MaxPool2D, Sequential, models
from mantissa_interpret import grad_cam, occlusion_map, saliency_map
from mantissa_interpret.gradcam import _grid, _upsample

METHODS = [occlusion_map, saliency_map, grad_cam]


def _engine_ready() -> bool:
    try:
        eng.cnn_engine()
        return True
    except (ImportError, OSError):       # absent; too old is a real failure
        return False


def small_net(backend="numpy"):
    return Sequential([Conv2D(4, 3, pad=1), MaxPool2D(2), Conv2D(6, 3),
                       Flatten(), Dense(3, act="identity")],
                      seed=1, backend=backend).build((2, 12, 12))


def picture(shape=(2, 12, 12), seed=0):
    return np.random.default_rng(seed).random(shape, dtype=np.float32)


def logit(net, image, c):
    return float(net._logits(image[None])[0, c])


def test_saliency_is_the_input_gradient():
    net, image, h = small_net(), picture(), 1e-3
    heat = saliency_map(net, image, target_class=2, normalize=False)
    for y, x in [(0, 0), (3, 7), (6, 5), (11, 11)]:
        slopes = []
        for channel in range(2):
            up, down = image.copy(), image.copy()
            up[channel, y, x] += h
            down[channel, y, x] -= h
            slopes.append(abs(logit(net, up, 2) - logit(net, down, 2)) / (2 * h))
        assert heat[y, x] == pytest.approx(max(slopes), abs=2e-3)


def test_grad_cam_weights():
    """In a net that averages channel k and multiplies by w[k], the Grad-CAM
    weight of channel k is w[k] / (cells per channel) (Selvaraju et al., 2017,
    section 3.1)."""
    net = Sequential([Conv2D(3, 1), Flatten(), Dense(2, act="identity")],
                     backend="numpy").build((1, 6, 6))
    w = np.array([1.0, -2.0, 0.5], dtype=np.float32)
    net.layers[2].W[0] = np.repeat(w, 36) / 36
    image = picture((1, 6, 6))
    A = net.layers[0].forward(image[None], net._backend)[0]
    want = np.maximum(np.tensordot(w / 36, A, axes=1), 0)
    assert np.allclose(grad_cam(net, image, 0, normalize=False), want, atol=1e-6)


@pytest.mark.parametrize("name,shape,first,step", [
    ("lenet5", (1, 28, 28), 4.5, 2), ("minivgg", (3, 32, 32), 0.5, 2),
    ("alexnet_small", (3, 32, 32), 1.5, 4)])
def test_cells_land_where_the_convolutions_look(name, shape, first, step):
    net = getattr(models, name)(in_shape=shape, backend="numpy")
    last = max(i for i, l in enumerate(net.layers) if isinstance(l, Conv2D))
    grid = _grid(net.layers[:last + 1], 0)
    assert grid == (first, step)
    n = net.layers[last].out_shape[1]
    # Symmetric nets see a symmetric image: the last cell mirrors the first.
    assert first + step * (n - 1) == shape[1] - 1 - first
    cam = np.zeros((n, n))
    cam[2, 3] = 1.0
    heat = _upsample(cam, [grid, grid], shape[1:])
    rows, cols = heat.sum(axis=1), heat.sum(axis=0)
    at = np.arange(shape[1])
    assert (rows @ at) / rows.sum() == pytest.approx(first + 2 * step)
    assert (cols @ at) / cols.sum() == pytest.approx(first + 3 * step)


def test_grid_against_a_moved_dot():
    """The cell that reacts most to a single bright pixel is the one the grid
    puts closest to it."""
    net = Sequential([Conv2D(1, 5), MaxPool2D(2), Conv2D(1, 3), Flatten(),
                      Dense(2, act="identity")], backend="numpy").build((1, 28, 28))
    bump = np.outer([1, 2, 3, 2, 1], [1, 2, 3, 2, 1])
    net.layers[0].K[...] = bump
    net.layers[2].K[...] = bump[1:4, 1:4]
    first, step = _grid(net.layers[:3], 0)
    for y in (8, 13, 20):
        image = np.zeros((1, 28, 28), dtype=np.float32)
        image[0, y, 14] = 1.0
        h = image[None]
        for layer in net.layers[:3]:
            h = layer.forward(h, net._backend)
        assert abs(first + step * h[0, 0].max(axis=1).argmax() - y) <= step / 2 + 0.5


@pytest.mark.parametrize("score", ["prob", "logit"])
def test_occlusion_against_one_window_at_a_time(score):
    net, image = small_net(), picture()

    def value(im):
        return logit(net, im, 1) if score == "logit" else \
            float(net.predict_proba(im[None])[0, 1])
    heat, count = np.zeros((12, 12)), np.zeros((12, 12))
    offsets = [0, 2, 4, 6, 7]                      # stride 2, then the edge
    for y in offsets:
        for x in offsets:
            hidden = image.copy()
            hidden[:, y:y + 5, x:x + 5] = 0.3
            heat[y:y + 5, x:x + 5] += value(image) - value(hidden)
            count[y:y + 5, x:x + 5] += 1
    got = occlusion_map(net, image, 1, patch=5, stride=2, fill=0.3,
                        score=score, normalize=False)
    assert np.allclose(got, heat / count, atol=1e-5)


def test_hiding_nothing_changes_nothing():
    backends = ["numpy"] + ["mantissa"] * _engine_ready()
    for backend in backends:
        net = models.lenet5(backend=backend)
        image = np.full((1, 28, 28), 0.25, dtype=np.float32)
        heat = occlusion_map(net, image, stride=1, fill=0.25, normalize=False)
        assert not heat.any()


def test_rounding_noise_between_rows_is_not_a_map(monkeypatch):
    def noisy(layers, X, shape, *args, **kwargs):
        z = np.zeros((len(X),) + shape, dtype=np.float32)
        z[:, 0] = np.arange(len(X)) * -1e-3
        return z
    monkeypatch.setattr("mantissa_interpret.occlusion.infer", noisy)
    image = np.full((1, 28, 28), 0.25, dtype=np.float32)
    assert not occlusion_map(models.lenet5(backend="numpy"), image, 0, fill=0.25).any()


@pytest.mark.parametrize("method", METHODS)
def test_common_contract(method):
    net, image = small_net(), picture()
    predicted = int(net.predict(image[None])[0])
    heat = method(net, image)
    assert heat.shape == (12, 12) and heat.dtype == np.float32
    assert heat.min() >= 0 and heat.max() in (0, 1)
    assert np.array_equal(heat, method(net, image, predicted))
    pixels = (image * 255).astype(np.uint8)
    assert np.array_equal(method(net, pixels),
                          method(net, pixels.astype(np.float32) / 255))


@pytest.mark.parametrize("method", METHODS)
def test_bad_input_is_refused(method):
    net, image = small_net(), picture()
    with pytest.raises(ValueError, match="shape"):
        method(net, image.transpose(1, 2, 0))      # channels last, same size
    with pytest.raises(ValueError, match="target_class"):
        method(net, image, target_class=3)
    with pytest.raises(ValueError, match="target_class"):
        method(net, image, target_class=-1)
    image[1, 2, 3] = np.nan
    with pytest.raises(ValueError, match="nan"):
        method(net, image)
    with pytest.raises(ValueError, match="build"):
        method(Sequential([Flatten(), Dense(2)], backend="numpy"), picture())


def test_target_layer():
    net, image = small_net(), picture()
    last = grad_cam(net, image)
    assert np.array_equal(last, grad_cam(net, image, target_layer=2))
    assert np.array_equal(last, grad_cam(net, image, target_layer=-3))
    assert np.array_equal(last, grad_cam(net, image, target_layer=net.layers[2]))
    assert grad_cam(net, image, target_layer=0).shape == (12, 12)
    with pytest.raises(ValueError, match="MaxPool2D"):
        grad_cam(net, image, target_layer=1)


@pytest.mark.skipif(not _engine_ready(), reason="mantissa engine not available")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name,shape", [("lenet5", (1, 28, 28)),
                                        ("minivgg", (3, 32, 32))])
def test_backend_parity(method, name, shape):
    image = picture(shape)
    a, b = (method(getattr(models, name)(in_shape=shape, backend=k), image, 1,
                   normalize=False) for k in ("mantissa", "numpy"))
    assert np.allclose(a, b, atol=1e-4 * max(1e-3, abs(b).max()) + 1e-7)
