"""End-to-end regression tests. Set OPENBIM_ONNX_MODEL or OPENBIM_TORCH_MODEL to run."""
import os
import re
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from deploy.floorplan_onnx import FloorplanSegmenterONNX
from mask_to_ifc import mask_to_ifc


class AnnotationPipelineChecks:
    def test_residential_cad_keeps_visible_wall_and_empty_corner(self):
        image = Path(__file__).resolve().parents[1] / 'test_commercial/cad_dark_residential_1.jpg'
        if not image.exists():
            self.skipTest("Optional v1 CAD image available in the upstream checkout only")
        mask = self.segmenter.predict(str(image))['mask']
        # Fixed regions on the original 852 x 834 drawing (no resized coordinates).
        # The horizontal wall above the lift and the blank patch below the SE corner.
        self.assertGreater(np.mean(mask[369:375, 196:285] == 1), 0.8)
        self.assertFalse((mask[632:640, 665:677] == 1).any())

    def test_colored_dimensions_stay_out_of_exported_walls(self):
        image = np.zeros((512, 512, 3), np.uint8)
        cv2.rectangle(image, (64, 85), (445, 417), (235, 235, 235), 9)
        cv2.line(image, (235, 85), (235, 297), (235, 235, 235), 8)
        marked = image.copy()
        cv2.line(marked, (70, 49), (440, 49), (0, 255, 0), 2)
        cv2.line(marked, (70, 468), (440, 468), (255, 0, 255), 2)
        base = self.segmenter.predict(image)['mask']
        mask = self.segmenter.predict(marked)['mask']
        np.testing.assert_array_equal(mask, base)
        self.assertFalse((mask[(marked != image).any(axis=2)] == 1).any())

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'walls.ifc'
            mask_to_ifc(mask, output)
            self.assertRegex(output.read_text(), re.compile(r'^#\d+=IFCWALL(?:STANDARDCASE)?\(', re.M))


@unittest.skipUnless(os.getenv('OPENBIM_ONNX_MODEL'), 'set OPENBIM_ONNX_MODEL for CPU inference')
class OnnxAnnotationTests(AnnotationPipelineChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.segmenter = FloorplanSegmenterONNX(os.environ['OPENBIM_ONNX_MODEL'])


@unittest.skipUnless(os.getenv('OPENBIM_TORCH_MODEL'), 'set OPENBIM_TORCH_MODEL for CPU inference')
class TorchAnnotationTests(AnnotationPipelineChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from inference_api import FloorplanSegmenter
        cls.segmenter = FloorplanSegmenter(os.environ['OPENBIM_TORCH_MODEL'], device='cpu')
