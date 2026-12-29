# Changelog

Release notes for **mantissa-interpret**, newest first.

---

## v0.2.0 (December 29, 2026)

- Grad-CAM cells are placed where their convolutions look. They used to be
  stretched to the image edges, up to 4.5 pixels off on LeNet-5.
- An image with its axes in the wrong order is refused. With the right number of
  values it used to give a plausible, meaningless map. So are nan and classes
  that do not exist.
- `normalize=False` on all three methods, `score="logit"` for occlusion.
- Occlusion runs in batches of fixed size, each with the untouched image in it:
  on `minivgg` a stride-1 map adds about 30 MiB instead of 450 in the same time,
  and a window that hides nothing now scores exactly 0.
- uint8 images are accepted. First tests.
- Needs mantissa-cnn 0.3.0 and mantissa-nn 0.2.0.

## v0.1.0

First release.
