"""Meaningful synthetic integrity/geometry contracts; no model inference or AP."""

import json
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cache_frozen_cropformer import matching_completed_frames, tree_record, verify_tree
from entity_cache import (file_record, pixel_labels, read_cache, sha_json,
                          validate_arrays, write_cache)
from source_entity_evidence import (array_sha256, frame_entity_support,
                                   point_observation_row, project_measured_pixels)


class IndependentEntityContracts(unittest.TestCase):
    def fixture(self, directory):
        rgb = directory / "rgb_fixture.png"
        rgb.write_bytes(b"synthetic byte-binding fixture, not a model input")
        frame = dict(frame_id="opaque original ID", rgb=file_record(rgb))
        model = dict(test_fixture_only=True)
        model["model_signature"] = sha_json(model)
        # These flags exercise the provenance parser in temporary fixtures only.
        runtime = dict(test_fixture_only=True, strict_checkpoint_load=True,
                       all_parameters_frozen=True, full_model_image_forward=True)
        masks = np.zeros((3, 3, 9), bool)
        masks[0, :2, :4] = True
        masks[1, 1:, 5:] = True
        scores = np.asarray([.47, .82, 0], np.float32)
        write_cache(directory / "cache", frame=frame, model_record=model,
                    runtime_record=runtime, masks=masks, scores=scores, image_shape=(3, 9))
        return frame, model, masks, scores

    def test_cache_preserves_official_rows_scores_and_absent_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            frame, model, masks, scores = self.fixture(path)
            loaded, receipt = read_cache(path / "cache/entities.json", expected_rgb=frame["rgb"],
                                         expected_model_signature=model["model_signature"])
            np.testing.assert_array_equal(loaded["masks"], masks)
            np.testing.assert_array_equal(loaded["scores"], scores)
            self.assertEqual(len(loaded["masks"]), 3)  # Empty official row is retained.
            self.assertIsNone(receipt["features"])
            self.assertFalse(receipt["can_prove_no_common_raw_whole"])
            self.assertFalse(receipt["crop_views_are_independent_observations"])

    def test_changed_rgb_npz_signature_and_model_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            frame, _, _, _ = self.fixture(path)
            with self.assertRaises(ValueError):
                read_cache(path / "cache/entities.json", expected_model_signature="wrong")
            data = path / "cache/entities.npz"
            original = data.read_bytes()
            data.write_bytes(original + b"changed")
            with self.assertRaises(ValueError):
                read_cache(path / "cache/entities.json")
            data.write_bytes(original)
            Path(frame["rgb"]["path"]).write_bytes(b"new image")
            with self.assertRaises(ValueError):
                read_cache(path / "cache/entities.json")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            self.fixture(path)
            receipt_path = path / "cache/entities.json"
            receipt = json.loads(receipt_path.read_text())
            receipt["features"] = "invented embedding"
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                read_cache(receipt_path)

    def test_source_config_binary_closure_detects_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "source.py").write_text("official fixture")
            (root / "config.yaml").write_text("TEST: original")
            record = tree_record(root, ["."], {".py", ".yaml"})
            verify_tree(record)
            (root / "config.yaml").write_text("TEST: changed")
            with self.assertRaises(ValueError):
                verify_tree(record)

    def test_overlap_or_missing_actual_scores_cannot_be_silently_arbitrated(self):
        masks = np.ones((2, 1, 1), bool)
        with self.assertRaises(ValueError):
            validate_arrays(masks, np.asarray([.8, .7], np.float32), (1, 1))
        with self.assertRaises(ValueError):
            pixel_labels(masks, np.asarray([[0, 0]]))
        with self.assertRaises(ValueError):
            validate_arrays(np.zeros((1, 1, 1), bool), np.asarray([np.nan], np.float32), (1, 1))

    def test_depth_unknown_occlusion_and_rigid_transform_contract(self):
        xyz = np.asarray([[0, 0, 2], [.1, 0, 2], [0, 0, 3], [0, 0, -1]], float)
        pose = np.eye(4)
        k = np.asarray([[10, 0, 2], [0, 10, 2], [0, 0, 1]], float)
        depth = np.full((5, 5), 2000, np.uint16)
        indices, uv = project_measured_pixels(xyz, pose, k, k, depth, 1000, (5, 5))
        np.testing.assert_array_equal(indices, [0, 1])
        rotation = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
        translation = np.asarray([17, -8, 4], float)
        transformed = xyz @ rotation.T + translation
        transformed_pose = np.eye(4)
        transformed_pose[:3, :3], transformed_pose[:3, 3] = rotation, translation
        changed_indices, changed_uv = project_measured_pixels(
            transformed, transformed_pose, k, k, depth, 1000, (5, 5))
        np.testing.assert_array_equal(changed_indices, indices)
        np.testing.assert_array_equal(changed_uv, uv)
        depth[:] = 0
        unknown, _ = project_measured_pixels(xyz, pose, k, k, depth, 1000, (5, 5))
        self.assertEqual(len(unknown), 0)

    def test_repeated_vertices_are_one_pixel_not_independent_entity_support(self):
        source = np.ones((1, 2, 2), bool)
        final = np.ones((1, 100), bool)
        result = frame_entity_support(final, np.arange(100), np.zeros((100, 2), int), source)
        self.assertEqual(result["visible_unique_pixels"][0], 1)
        self.assertEqual(result["dominant_local_entity"][0], -1)

    def test_entity_row_and_point_permutation_preserve_positive_relations(self):
        source = np.zeros((2, 2, 20), bool)
        source[0, :, :10], source[1, :, 10:] = True, True
        uv = np.asarray([[x, y] for y in range(2) for x in range(20)])
        final = np.stack([uv[:, 0] < 10, uv[:, 0] >= 10])
        original = frame_entity_support(final, np.arange(40), uv, source)
        self.assertTrue(original["distinct_independent_source_entities"][0, 1])
        # Opaque source IDs and measured-point indices may change without changing identity relations.
        permutation = np.random.default_rng(5).permutation(40)
        changed = frame_entity_support(final[:, permutation], np.arange(40), uv[permutation], source[::-1])
        for key in ["same_independent_source_entity", "distinct_independent_source_entities",
                    "visible_unique_pixels", "assigned_unique_pixels"]:
            np.testing.assert_array_equal(original[key], changed[key])

    def test_point_labels_bind_unknown_and_original_pixel_duplicates(self):
        source = np.zeros((2, 2, 3), bool)
        source[0, 0, 0], source[1, 1, 2] = True, True
        labels, pixels = point_observation_row(5, np.asarray([0, 2, 3, 4]),
                                               np.asarray([[0, 0], [0, 0], [2, 1], [1, 0]]), source)
        np.testing.assert_array_equal(labels, [1, -1, 1, 2, 0])
        np.testing.assert_array_equal(pixels, [0, -1, 0, 5, 1])
        np.testing.assert_array_equal(labels < 0, pixels < 0)
        self.assertEqual(labels.dtype, np.int32)
        self.assertEqual(pixels.dtype, np.int64)
        with self.assertRaises(ValueError):
            point_observation_row(5, np.asarray([0, 0]), np.asarray([[0, 0], [2, 1]]), source)

    def test_streamed_point_binding_matches_bundle_canonical_digest(self):
        value = np.asarray([[1, -1, 0], [2, 0, 1]], np.int32)
        prefix = json.dumps([value.dtype.str, list(value.shape)], separators=(",", ":")).encode()
        self.assertEqual(array_sha256(value), hashlib.sha256(prefix + value.tobytes()).hexdigest())

    def test_resume_keeps_signed_success_bytes_and_refuses_wrong_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            frame, model, _, _ = self.fixture(path)
            directory = path / "resume"
            directory.mkdir()
            (path / "cache").rename(directory / "frame_000000")
            # The original NPZ remains signed at its initial absolute location.
            # A real resume never moves files; rebuild this fixture's data binding.
            receipt_path = directory / "frame_000000/entities.json"
            receipt = json.loads(receipt_path.read_text())
            receipt["data"] = file_record(directory / "frame_000000/entities.npz")
            receipt["cache_signature"] = sha_json({key: value for key, value in receipt.items() if key != "cache_signature"})
            receipt_path.write_text(json.dumps(receipt))
            original = receipt_path.read_bytes()
            rows = matching_completed_frames(directory, dict(frames=[frame]), model)
            self.assertEqual(rows[0]["frame_id"], frame["frame_id"])
            self.assertEqual(receipt_path.read_bytes(), original)
            with self.assertRaises(ValueError):
                matching_completed_frames(directory, dict(frames=[frame]), dict(model_signature="different"))

    def test_resume_refuses_failed_or_unfinished_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "failure.json").write_text('{"complete": false}')
            with self.assertRaises(ValueError):
                matching_completed_frames(path, dict(frames=[]), dict(model_signature="fixture"))
            (path / "failure.json").unlink()
            (path / "frame_000000").mkdir()
            with self.assertRaises(ValueError):
                matching_completed_frames(path, dict(frames=[dict(frame_id="opaque", rgb={})]),
                                          dict(model_signature="fixture"))


if __name__ == "__main__":
    unittest.main()
