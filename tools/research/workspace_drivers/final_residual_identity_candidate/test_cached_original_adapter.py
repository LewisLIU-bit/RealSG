"""Synthetic PNG/depth/pose/raw-SAM adapter contracts, not scene AP tests."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from cached_original_adapter import (SCHEMA, prepare, project_original,
                                     raw_whole_on_final_masks, sha_file)


def signed(path):
    return dict(path=str(path.resolve()), sha256=sha_file(path))


def make_capture(root):
    grid = np.asarray([(column * .07, row * .07) for row in range(10) for column in range(10)])
    native_xyz = np.column_stack([grid + [-1., -.4], np.full(100, 2.)])
    residual_xyz = np.column_stack([grid + [.3, -.4], np.full(100, 2.)])
    xyz = np.concatenate([native_xyz, residual_xyz])
    native = np.zeros((1, 200), bool)
    native[0, :100] = True
    residual = np.zeros((1, 200), bool)
    residual[0, 100:] = True
    package = root / "exact_final_masks.npz"
    np.savez_compressed(package, xyz=xyz, native_masks=native, final_residuals=residual,
                        native_keys=np.array(["opaque-native"]), source_peer_indices=np.array([19]))
    tracks_path = root / "cached_native_tracks.json"
    tracks_path.write_text(json.dumps({"opaque-native": {"observations": [
        {"frame_id": "original-0", "local_id": 7}, {"frame_id": "original-1", "local_id": 7}]}}))
    intrinsic = np.array([[32., 0., 32.], [0., 32., 32.], [0., 0., 1.]])
    frames = []
    for frame in range(2):
        pose = np.eye(4)
        pose[0, 3] = frame * .2
        pose_path = root / f"pose-{frame}.txt"
        np.savetxt(pose_path, pose)
        depth = np.full((64, 64), 2000, np.uint16)
        depth_path = root / f"depth-{frame}.png"
        Image.fromarray(depth).save(depth_path)
        indices, uv = project_original(xyz, pose, intrinsic, intrinsic, depth, 1000., 64, 64)
        image = np.zeros((64, 64), np.uint16)
        image[uv[indices < 100, 1], uv[indices < 100, 0]] = 7
        image[uv[indices >= 100, 1], uv[indices >= 100, 0]] = 8
        image_path = root / f"original-{frame}.png"
        Image.fromarray(image).save(image_path)
        raw = np.stack([image == 7, image == 8])
        raw_path = root / f"raw-{frame}.npz"
        np.savez_compressed(raw_path, packed_masks=np.packbits(raw, axis=2), shape=np.array(raw.shape))
        frames.append(dict(frame_id=f"original-{frame}", pose=signed(pose_path), depth=signed(depth_path),
                           original_mask=signed(image_path), raw_mask_cache=signed(raw_path)))
    capture = dict(schema=SCHEMA, coordinate_frame="world_meters", pose_convention="camera_to_world",
                   rgb_depth_registered=True, depth_scale=1000., intrinsics_depth=intrinsic.tolist(),
                   intrinsics_color=intrinsic.tolist(), native_keys=["opaque-native"],
                   final_package=signed(package), native_tracks=signed(tracks_path), frames=frames,
                   construction_contract=dict(GT_used=False, new_API_calls=0, training=False,
                                               original_cached_views=True))
    capture_path = root / "capture.json"
    capture_path.write_text(json.dumps(capture))
    return capture_path, capture, residual


class CachedOriginalAdapterTests(unittest.TestCase):
    def test_signed_exact_final_original_evidence_end_to_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture, _, residual = make_capture(root)
            receipt = prepare(capture, root / "candidate")
            self.assertTrue(receipt["complete"])
            self.assertFalse(receipt["full_geometry_replay"])
            self.assertEqual(receipt["audit"]["fresh_residual_indices"], [0])
            with np.load(root / "candidate/final_residual_identity.npz", allow_pickle=False) as saved:
                self.assertTrue(np.array_equal(saved["fresh_masks"], residual))
                self.assertTrue(np.array_equal(saved["final_residual_expected"], [[8, 8]]))
                self.assertTrue(saved["raw_audited"].all())
            self.assertTrue((root / "candidate/publication_identity_plan.json").is_file())
            with self.assertRaises(FileExistsError):
                prepare(capture, root / "candidate")

    def test_changed_original_input_fails_before_result_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture_path, capture, _ = make_capture(root)
            Path(capture["frames"][0]["original_mask"]["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                prepare(capture_path, root / "candidate")
            self.assertFalse((root / "candidate").exists())

    def test_unsigned_or_unregistered_camera_convention_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture_path, capture, _ = make_capture(root)
            capture["rgb_depth_registered"] = False
            capture_path.write_text(json.dumps(capture))
            with self.assertRaisesRegex(ValueError, "contract"):
                prepare(capture_path, root / "candidate")

    def test_16_to_31_visible_points_are_raw_unknown_not_audited_separate(self):
        visible = np.arange(24)
        uv = np.column_stack([visible, np.zeros(24, int)])
        packed = np.packbits(np.ones((1, 1, 24), bool), axis=2)
        relation, audited = raw_whole_on_final_masks(packed, np.array([1, 1, 24]),
                                                    uv, visible, np.ones((1, 24), bool))
        self.assertFalse(audited.any())
        self.assertFalse(relation.any())

    def test_depth_occlusion_and_invalid_pose_do_not_become_positive(self):
        intrinsic = np.eye(3)
        points = np.array([[0., 0., 1.], [0., 0., 2.]])
        indices, _ = project_original(points, np.eye(4), intrinsic, intrinsic,
                                      np.array([[1000]], np.uint16), 1000., 1, 1)
        self.assertTrue(np.array_equal(indices, [0]))
        pose = np.eye(4)
        pose[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "pose"):
            project_original(points, pose, intrinsic, intrinsic,
                             np.array([[1000]], np.uint16), 1000., 1, 1)

    def test_projection_is_rigid_world_transform_invariant(self):
        intrinsic = np.array([[20., 0., 8.], [0., 20., 8.], [0., 0., 1.]])
        points = np.array([[0., 0., 2.], [.1, .1, 2.]])
        depth = np.full((16, 16), 2000, np.uint16)
        pose = np.eye(4)
        transform = np.eye(4)
        transform[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        transform[:3, 3] = [2., 3., -1.]
        first = project_original(points, pose, intrinsic, intrinsic, depth, 1000., 16, 16)
        changed_points = points @ transform[:3, :3].T + transform[:3, 3]
        other = project_original(changed_points, transform @ pose, intrinsic, intrinsic,
                                  depth, 1000., 16, 16)
        self.assertTrue(np.array_equal(first[0], other[0]))
        self.assertTrue(np.array_equal(first[1], other[1]))


if __name__ == "__main__":
    unittest.main()
