"""End-to-end checks of scan loading, classification, and segmentation.

Run from the project root:  python -m unittest discover -s tests -v
"""

import io
import json
import os
import sys
import unittest
import zipfile

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tensorflow import keras  # noqa: E402

from utils.gradcam import find_last_conv_layer, make_gradcam_heatmap, preprocess_for_classifier  # noqa: E402
from utils.imaging import load_scan  # noqa: E402
from utils.segmentation import load_segmentation_meta, predict_tumor_probability, segment_tumor_unet  # noqa: E402

MODELS = os.path.join(ROOT, "models")
with open(os.path.join(MODELS, "class_indices.json"), encoding="utf-8") as f:
    CLASSES = [name for name, _ in sorted(json.load(f).items(), key=lambda kv: kv[1])]


def labeled_scans() -> list[tuple[str, str, Image.Image]]:
    """All scans in assets/samples and test_samples.zip as (name, true class, image)."""
    scans = []
    folder = os.path.join(ROOT, "assets", "samples")
    for name in sorted(os.listdir(folder)):
        scans.append((name, os.path.splitext(name)[0], load_scan(os.path.join(folder, name))))
    archive = os.path.join(ROOT, "test_samples.zip")
    if os.path.exists(archive):
        with zipfile.ZipFile(archive) as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".jpg")):
                base = os.path.basename(name)
                scans.append((base, base.split("_")[0], load_scan(io.BytesIO(zf.read(name)))))
    return scans


def as_16bit(img: Image.Image) -> Image.Image:
    """The same scan as a 16-bit PNG, the way MRI software often exports it."""
    arr = np.asarray(img.convert("L"), dtype=np.uint16) * 20
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)
    return load_scan(buf)


class ImagingTest(unittest.TestCase):
    def test_16bit_scan_keeps_its_contrast(self):
        ramp = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (32, 1)))
        out = np.asarray(as_16bit(ramp))
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out[0, :, 0], np.arange(256))

    def test_8bit_scan_is_unchanged(self):
        img = Image.fromarray(np.random.default_rng(0).integers(0, 200, (20, 30, 3), dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        np.testing.assert_array_equal(np.asarray(load_scan(buf)), np.asarray(img))


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = keras.models.load_model(os.path.join(MODELS, "resnet50_classifier.keras"), compile=False)
        cls.unet = keras.models.load_model(os.path.join(MODELS, "unet_segmentation.keras"), compile=False)
        cls.meta = load_segmentation_meta(os.path.join(MODELS, "segmentation_meta.json"))
        cls.scans = labeled_scans()

    def classify(self, images):
        batch = np.concatenate([preprocess_for_classifier(i) for i in images])
        return [CLASSES[i] for i in self.classifier.predict(batch, batch_size=8, verbose=0).argmax(axis=1)]

    def test_every_sample_is_classified_correctly(self):
        found = self.classify([img for _, _, img in self.scans])
        wrong = [(name, true, got) for (name, true, _), got in zip(self.scans, found) if got != true]
        self.assertEqual(wrong, [])

    def test_every_sample_is_classified_correctly_as_16bit(self):
        found = self.classify([as_16bit(img) for _, _, img in self.scans])
        wrong = [(name, true, got) for (name, true, _), got in zip(self.scans, found) if got != true]
        self.assertEqual(wrong, [])

    def test_every_tumor_sample_gets_an_outline(self):
        for name, true, img in self.scans:
            if true == "notumor":
                continue
            with self.subTest(name):
                mask, overlay, area, regions = segment_tumor_unet(
                    self.unet, img, threshold=self.meta["threshold"], tta=self.meta["tta"]
                )
                self.assertEqual(mask.size, overlay.size)
                self.assertGreater(regions, 0)
                self.assertTrue(0 < area < 25, area)

    def test_averaged_views_are_aligned(self):
        """Averaging must follow the scan when it is flipped; a misaligned view would break this."""
        img = self.scans[1][2]
        a = predict_tumor_probability(self.unet, img)
        b = predict_tumor_probability(self.unet, img.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        np.testing.assert_allclose(a, b[:, ::-1], atol=0.02)

    def test_gradcam_heatmap(self):
        layer = find_last_conv_layer(self.classifier)
        for name, _, img in self.scans:
            with self.subTest(name):
                heatmap = make_gradcam_heatmap(preprocess_for_classifier(img), self.classifier, layer)
                self.assertEqual(heatmap.shape, (7, 7))
                self.assertAlmostEqual(float(heatmap.max()), 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
