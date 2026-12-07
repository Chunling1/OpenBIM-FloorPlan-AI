import unittest

import numpy as np

from deploy.floorplan_onnx import FloorplanSegmenterONNX


class AnnotationWallFilterTests(unittest.TestCase):
    def setUp(self):
        self.segmenter = FloorplanSegmenterONNX.__new__(FloorplanSegmenterONNX)
        self.raw = np.zeros((64, 64), dtype=np.uint8)
        self.raw[28:34, 10:54] = 1
        self.annotation = np.zeros_like(self.raw)
        self.annotation[28:34, 30:54] = 255
        self.probs = np.zeros((4, *self.raw.shape), dtype=np.float32)
        self.probs[0] = 1
        self.set_wall_probability(0.48)

    def set_wall_probability(self, probability):
        wall = self.raw == 1
        self.probs[:, wall] = np.asarray(
            [(1 - probability) * 0.9, probability, (1 - probability) * 0.05, (1 - probability) * 0.05]
        )[:, None]

    def filter(self, annotation, image=None):
        return self.segmenter.postprocess_mask(
            self.raw, self.probs, self.raw.shape, annotation, source_bgr=image
        )

    def test_removing_uncertain_colored_line_preserves_connected_wall(self):
        expected = self.raw.copy()
        expected[self.annotation > 0] = 0
        np.testing.assert_array_equal(self.filter(self.annotation), expected)

    def test_annotation_color_does_not_erase_confident_wall(self):
        self.set_wall_probability(0.9)
        np.testing.assert_array_equal(self.filter(self.annotation), self.raw)

    def test_isolated_low_confidence_annotation_still_clears(self):
        np.testing.assert_array_equal(self.filter(self.raw * 255), np.zeros_like(self.raw))

    def test_without_annotation_keeps_wall(self):
        for annotation in (None, np.zeros_like(self.raw)):
            with self.subTest(empty=annotation is None):
                np.testing.assert_array_equal(self.filter(annotation), self.raw)

    def test_confidence_boundary_is_inclusive(self):
        self.set_wall_probability(0.5)
        expected = self.raw.copy()
        expected[self.annotation > 0] = 0
        np.testing.assert_array_equal(self.filter(self.annotation), expected)

    def test_exactly_thirty_percent_overlap_is_unchanged(self):
        self.raw.fill(0)
        self.raw[30:34, 10:50] = 1
        self.set_wall_probability(0.48)
        self.annotation.fill(0)
        self.annotation[30:34, 10:22] = 255
        np.testing.assert_array_equal(self.filter(self.annotation), self.raw)

    def test_dark_canvas_only_trims_the_affected_component(self):
        image = np.zeros((*self.raw.shape, 3), dtype=np.uint8)
        image[28:34, 10:35] = 85
        self.raw[40:44, 10:54] = 1   # Separate, unannotated wall
        self.set_wall_probability(0.9)
        mask = self.filter(self.annotation, image)
        self.assertTrue((mask[29:33, 12:35] == 1).all())
        self.assertTrue((mask[29:33, 38:53] == 0).all())
        self.assertTrue((mask[40:44, 10:54] == 1).all())

    def test_light_canvas_preserves_confident_wall_interiors(self):
        image = np.full((*self.raw.shape, 3), 255, dtype=np.uint8)
        self.set_wall_probability(0.9)
        np.testing.assert_array_equal(self.filter(self.annotation, image), self.raw)

    def test_edge_artifact_stays_removed_and_openings_are_preserved(self):
        self.raw[0:2, 30:34] = 1
        self.annotation[0:2, 30:34] = 255
        self.raw[25, 20:22] = [2, 3]
        self.set_wall_probability(0.9)
        expected = self.raw.copy()
        expected[0:2, 30:34] = 0
        np.testing.assert_array_equal(self.filter(self.annotation), expected)


if __name__ == "__main__":
    unittest.main()
