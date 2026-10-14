"""Actual callable publication path on synthetic signed original caches only."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import bundle_replay as bundle
from final_package_export import (calibration_proof, load_capture_files, project_original,
                                  raw_relation_from_unique_pixels, sign_file, sha_file,
                                  prepare_original_anchor_from_snapshot)


def loaded_legacy():
    old = Path(__file__).resolve().parent.parent / "native_anchor_candidate"
    modules = {}
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        for key, filename in [("adapter", "adapter_contract.py"),
                              ("proposer", "native_anchor_residual.py"), ("publication", "publication.py")]:
            specification = importlib.util.spec_from_file_location("synthetic_legacy_" + key, old / filename)
            module = importlib.util.module_from_spec(specification)
            specification.loader.exec_module(module)
            modules[key] = module
    finally:
        sys.dont_write_bytecode = previous
    return modules


def synthetic_capture(root):
    source = root / "frozen" / "synthetic" / "opaque-scene"
    target = root / "candidate" / "synthetic" / "opaque-scene"
    source.mkdir(parents=True); target.mkdir(parents=True)
    (source / "refined_instance").mkdir(); (source / "sam3_cache").mkdir()
    capture = root / "capture"; capture.mkdir()
    grid = np.asarray([(column * .07, row * .07) for row in range(10) for column in range(10)])
    xyz = np.concatenate([np.column_stack([grid + [-1., -.4], np.full(100, 2.)]),
                          np.column_stack([grid + [.3, -.4], np.full(100, 2.)])])
    native = np.zeros((1, 200), bool); native[0, :100] = True
    peer = np.zeros((1, 200), bool); peer[0, 100:] = True
    intrinsic = np.array([[32., 0., 32.], [0., 32., 32.], [0., 0., 1.]])
    camera = capture / "_info.txt"
    matrix_text = " ".join(map(str, intrinsic.ravel()))
    extrinsic_text = " ".join(map(str, np.eye(4).ravel()))
    camera.write_text("m_calibrationDepthIntrinsic = " + matrix_text + "\n"
                      "m_calibrationColorIntrinsic = " + matrix_text + "\n"
                      "m_depthShift = 1000\n"
                      "m_calibrationColorExtrinsic = " + extrinsic_text + "\n"
                      "m_calibrationDepthExtrinsic = " + extrinsic_text + "\n")
    jobs, frame_inputs, rgb_frames = [], [], []
    for frame in range(2):
        fid = "original-" + str(frame)
        pose = np.eye(4); pose[0, 3] = frame * .2
        pose_path, depth_path, rgb_path = capture / (fid + ".txt"), capture / (fid + ".depth.png"), capture / (fid + ".rgb.png")
        np.savetxt(pose_path, pose)
        depth = np.full((64, 64), 2000, np.uint16)
        Image.fromarray(depth).save(depth_path)
        Image.fromarray(np.full((64, 64, 3), 128, np.uint8)).save(rgb_path)
        indices, uv = project_original(xyz, pose, intrinsic, intrinsic, depth, 1000, 64, 64)
        labels = np.zeros((64, 64), np.uint16)
        labels[uv[indices < 100, 1], uv[indices < 100, 0]] = 7
        labels[uv[indices >= 100, 1], uv[indices >= 100, 0]] = 8
        mask_path, instance_path, raw_path = (source / "refined_instance" / (fid + ".png"),
                                             source / "refined_instance" / (fid + "_instance.json"),
                                             source / "sam3_cache" / (fid + ".npz"))
        Image.fromarray(labels).save(mask_path)
        instance_path.write_text(json.dumps([dict(frame_instance_id=7, object_name="existing-object"),
                                             dict(frame_instance_id=8, object_name="new-object")]))
        raw = np.stack([labels == 7, labels == 8])
        signature = bundle.sha_json(dict(synthetic_frame=fid))
        audit = dict(frame_id=fid, signature=signature, rgb_sha256=sha_file(rgb_path))
        np.savez_compressed(raw_path, packed_masks=np.packbits(raw, axis=2), shape=np.array(raw.shape),
                            signature=np.asarray(signature), audit=np.asarray(json.dumps(audit)))
        jobs.append(dict(frame_id=fid, rgb=rgb_path.name, depth=depth_path.name, pose=pose_path.name))
        frame_inputs.append(dict(frame_id=fid, pose=sign_file(pose_path), depth=sign_file(depth_path),
                                 original_mask=sign_file(mask_path), raw_mask_cache=sign_file(raw_path),
                                 instance_json=sign_file(instance_path)))
        rgb_frames.append(dict(frame_id=fid, image_sha256=sha_file(rgb_path)))
    manifest_path = capture / "manifest.json"
    manifest_path.write_text(json.dumps(dict(format="scannet_sg_input", pose_convention="T_world_from_camera",
                                            length_unit="meter", depth_type="optical_axis_z", depth_scale=1000,
                                            dataset="synthetic", scene_id="opaque-scene", camera_info=camera.name, frames=jobs)))
    graph = dict(object_nodes=dict(nodes={"1": dict(id="1", name="existing-object", structural_surface_recovery={"stale": True})}),
                 part_nodes={}, part_relations=[], object_relations=[],
                 geometry_provenance=dict(source="instance_cloud_cleaned.ply", observed_ply="instance_cloud_cleaned.ply"))
    tracks = {"1": dict(confidence=.8, observations=[dict(frame_id=job["frame_id"], local_id=7) for job in jobs])}
    for path, value in [(target / "topology_map.json", graph), (target / "validated_object_tracks.json", tracks),
                        (source / "topology_map.json", graph), (source / "validated_object_tracks.json", tracks)]:
        path.write_text(json.dumps(value))
    bundle.write_labeled_ply(target / "instance_cloud_cleaned.ply", xyz[:100], np.ones(100, np.int64))
    bundle.write_labeled_ply(source / "instance_cloud_cleaned.ply", xyz[:100], np.ones(100, np.int64))
    provenance = source / "recognition_provenance.json"
    provenance.write_text(json.dumps(dict(complete=True, request_fingerprint="a" * 64,
                                         expected_frame_ids=[job["frame_id"] for job in jobs], frames=rgb_frames)))
    domain = root / "domain.npz"; np.savez(domain, xyz=xyz)
    peer_path = root / "peer.npz"; np.savez(peer_path, masks=peer, scores=np.array([.99]))
    inputs = dict(manifest=sign_file(manifest_path), domain=sign_file(domain), peer=sign_file(peer_path),
                  graph=sign_file(target / "topology_map.json"), tracks=sign_file(target / "validated_object_tracks.json"),
                  cloud=sign_file(target / "instance_cloud_cleaned.ply"), observed_cloud=sign_file(target / "instance_cloud_cleaned.ply"),
                  recognition_provenance=sign_file(provenance))
    evidence = root / "anchors.npz"
    np.savez(evidence, native_anchor=native, peer_core=peer, peer_cannot_link=np.zeros((1, 1), bool),
             native_expected=np.array([[7, 7]]), peer_expected=np.array([[8, 8]]), camera_centers=np.array([[0., 0., 0.], [.2, 0., 0.]]))
    legacy = loaded_legacy()
    receipt = dict(complete=True, GT_in_construction=False, new_API_calls=0, independent_original_views=True,
                   dataset="synthetic", scene="opaque-scene", domain_kind="observed_rgbd_voxels",
                   native_keys=["1"], frame_ids=[job["frame_id"] for job in jobs], files=inputs,
                   frame_inputs=frame_inputs, evidence_sha256=sha_file(evidence), native_anchor_sha256=bundle.mask_sha256(native),
                   peer_core_sha256=bundle.mask_sha256(peer), native_masks_sha256=bundle.mask_sha256(native),
                   native_shape=list(native.shape), peer_shape=list(peer.shape),
                   pre_graph_identity_sha256=legacy["adapter"].semantic_sha(legacy["adapter"].graph_identity(graph)),
                   pre_tracks_identity_sha256=legacy["adapter"].semantic_sha(tracks))
    receipt_path = root / "anchor_receipt.json"; receipt_path.write_text(json.dumps(receipt))
    spec = dict(schema=bundle.SCHEMA, dataset="synthetic", scene="opaque-scene", domain_kind="observed_rgbd_voxels",
                source=str(source), target=str(target), inputs=inputs, anchor_receipt=sign_file(receipt_path),
                anchor_evidence=sign_file(evidence), camera_info=sign_file(camera),
                peer_provenance=dict(prediction_sha256=sha_file(peer_path), preparation=dict(manifest_sha256=sha_file(manifest_path))),
                independent_entity_receipts=None, construction_contract=dict(GT_used=False, new_API_calls=0, training=False),
                post_publication_policy="frozen_final_entity_publication", runtime_configuration={},
                runtime_sources=dict(source_agreement=sign_file(__file__), capture_loader=sign_file(Path(load_capture_files.__code__.co_filename)),
                                     part_ownership=sign_file(Path(bundle.guard_part_ownership.__code__.co_filename))))
    spec_path = root / "context.json"; spec_path.write_text(json.dumps(spec))
    def read_cloud(path):
        points, ids = bundle.read_labeled_ply(path)
        return SimpleNamespace(points=points, colors=np.column_stack([ids % 255, ids // 255 % 255, ids // 255**2]) / 255.)
    io = SimpleNamespace(read_point_cloud=read_cloud)
    fake_source = ModuleType("source_agreement")
    fake_source.__file__, fake_source.load_capture, fake_source.o3d = __file__, load_capture_files, SimpleNamespace(io=io)
    context = SimpleNamespace(scene=target, manifest=manifest_path, graph_geometry=target / "instance_cloud_cleaned.ply",
                              research_bundle_spec_path=spec_path, event=lambda *args, **kwargs: None, edge_threshold=2.)
    return spec, spec_path, context, legacy, fake_source, xyz


class BundleReplayTests(unittest.TestCase):
    def test_actual_voxel_callback_original_projection_identity_and_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            spec, spec_path, context, legacy, fake_source, xyz = synthetic_capture(Path(temporary))
            def runtime(specification, loaded=False):
                return legacy if loaded else None
            with patch.object(bundle, "validate_context_spec", return_value=spec), \
                    patch.object(bundle, "_check_runtime_sources", side_effect=runtime), \
                    patch.object(bundle, "_check_active_canonical"), \
                    patch.dict(sys.modules, source_agreement=fake_source):
                bundle.construct(context)
                graph = json.loads((context.scene / "topology_map.json").read_text())
                self.assertEqual(list(graph["object_nodes"]["nodes"]), ["1", "2"])
                self.assertEqual(graph["object_nodes"]["nodes"]["1"]["confidence"], .8)
                self.assertEqual(graph["object_nodes"]["nodes"]["2"]["name"], "new-object")
                self.assertEqual(graph["object_nodes"]["nodes"]["2"]["confidence"], 1.)
                self.assertNotIn("structural_surface_recovery", graph["object_nodes"]["nodes"]["1"])
                output_xyz, ids = bundle.read_labeled_ply(context.graph_geometry)
                self.assertTrue(np.array_equal(output_xyz, xyz))
                self.assertTrue(np.array_equal(ids, np.r_[np.ones(100), np.full(100, 2)]))
                # Simulate only the declared canonical geometry/provenance edits.
                observed = copy.deepcopy(graph)
                observed["geometry_provenance"]["source"] = "instance_cloud_cleaned.ply"
                (context.scene / "topology_map_observed.json").write_text(json.dumps(observed))
                self.assertTrue(bundle.validate_completed_publication(context.scene, spec_path)["complete"])
                # Same counts under permuted IDs are not the same ownership.
                corrupted_ids = ids[::-1].copy()
                bundle.write_labeled_ply(context.graph_geometry, xyz, corrupted_ids)
                with self.assertRaises(ValueError):
                    bundle.validate_completed_publication(context.scene, spec_path)

    def test_actual_mesh_callback_completes_final_segment_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            spec, spec_path, context, legacy, fake_source, xyz = synthetic_capture(Path(temporary))
            segments_path = Path(temporary) / "segments.json"
            segments_path.write_text(json.dumps(dict(segIndices=list(range(len(xyz))))))
            spec["domain_kind"] = "unlabeled_mesh"
            spec["inputs"]["segments"] = sign_file(segments_path)
            receipt_path = Path(spec["anchor_receipt"]["path"])
            receipt = json.loads(receipt_path.read_text())
            receipt["domain_kind"] = "unlabeled_mesh"
            receipt["files"] = spec["inputs"]
            receipt_path.write_text(json.dumps(receipt))
            spec["anchor_receipt"] = sign_file(receipt_path)
            spec_path.write_text(json.dumps(spec))
            fake_source.smooth = lambda labels, segments: labels.copy()
            fake_source.o3d.io.read_triangle_mesh = lambda path: SimpleNamespace(vertices=xyz)
            with patch.object(bundle, "validate_context_spec", return_value=spec), \
                    patch.object(bundle, "_check_runtime_sources", side_effect=lambda spec, loaded=False: legacy if loaded else None), \
                    patch.object(bundle, "_check_active_canonical"), patch.dict(sys.modules, source_agreement=fake_source):
                bundle.construct(context)
            proof = json.loads((context.scene / "bundle_publication_proof.json").read_text())
            self.assertEqual(proof["post_segment_restoration"]["policy"], "restore_only_positive_anchor_and_released_peer_core")
            self.assertTrue(proof["all_measured_domain_points_preserved"])

    def test_generic_anchor_producer_uses_actual_stage_and_original_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec, _, context, legacy, fake_source, xyz = synthetic_capture(root)
            source = Path(spec["source"])
            manifest, jobs, *_ = load_capture_files(spec["inputs"]["manifest"]["path"])
            anchor = json.loads(Path(spec["anchor_receipt"]["path"]).read_text())
            source_frames = [dict(frame_id=job["frame_id"], rgb=sign_file(job["rgb"]),
                                  **{key: frame[key] for key in ["pose", "depth", "original_mask", "raw_mask_cache", "instance_json"]})
                             for job, frame in zip(jobs, anchor["frame_inputs"])]
            snapshot = dict(schema="eviscene.cached_core_pre_stage.v1", complete=True,
                            actual_cached_fusion_and_graph_stage=True,
                            stage="after_v19_final_geometry_before_canonical_publication",
                            dataset=spec["dataset"], scene=spec["scene"], source=str(source),
                            manifest=spec["inputs"]["manifest"], recognition_provenance=spec["inputs"]["recognition_provenance"],
                            files={key: spec["inputs"][key] for key in ["graph", "tracks", "cloud", "observed_cloud"]},
                            frames=source_frames, GT_used=False, new_API_calls=0, training=False)
            snapshot_path = root / "actual_core_receipt.json"; snapshot_path.write_text(json.dumps(snapshot))
            old = Path(__file__).resolve().parent.parent / "native_anchor_candidate"
            runtime = dict(final_package_export=sign_file(Path(prepare_original_anchor_from_snapshot.__code__.co_filename)),
                           source_agreement=sign_file(__file__), legacy_adapter_contract=sign_file(old / "adapter_contract.py"),
                           legacy_native_anchor_residual=sign_file(old / "native_anchor_residual.py"))
            item = dict(dataset=spec["dataset"], scene=spec["scene"], domain_kind=spec["domain_kind"], source=str(source),
                        manifest=spec["inputs"]["manifest"]["path"], domain=spec["inputs"]["domain"]["path"],
                        peer=spec["inputs"]["peer"]["path"], segments=None,
                        input_hashes={key: spec["inputs"][key]["sha256"] for key in ["manifest", "domain", "peer"]})
            with patch.dict(sys.modules, source_agreement=fake_source):
                prepared = prepare_original_anchor_from_snapshot(item, snapshot_path, root / "prepared_anchors", runtime)
            self.assertTrue(prepared["complete"])
            self.assertTrue(prepared["proof"]["actual_same_stage_snapshot"])
            self.assertEqual(prepared["proof"]["minimum_raw_unique_original_pixels"], 32)
            with np.load(root / "prepared_anchors/positive_anchor_evidence.npz", allow_pickle=False) as saved:
                self.assertEqual(int(saved["native_anchor"].sum()), 100)
                self.assertEqual(int(saved["peer_core"].sum()), 100)
            self.assertFalse(any((root / "prepared_anchors").glob("*.incomplete.npy")))

    def test_existing_native_score_requires_consistent_signed_origin(self):
        graph = dict(object_nodes=dict(nodes={"opaque": dict(confidence=.7)}))
        with self.assertRaisesRegex(ValueError, "conflict"):
            bundle._scores_from_native(graph, {"opaque": dict(confidence=.8)}, ["opaque"])
        graph["object_nodes"]["nodes"]["opaque"].pop("confidence")
        values, origins = bundle._scores_from_native(graph, {"opaque": dict(confidence=.8)}, ["opaque"])
        self.assertTrue(np.array_equal(values, [.8]))
        self.assertEqual(origins, ["signed_same_stage_native_track"])

    def test_retention_is_measured_exclusive_and_changes_score_reference(self):
        xyz = np.column_stack([np.arange(20) * .1, np.zeros(20), np.ones(20)])
        native = np.zeros((1, 20), bool); native[0, :2] = True
        residual = np.zeros((1, 20), bool); residual[0, 10:] = True
        reference = native.copy()
        samples = np.array([[.02, 0., 1.], [1.02, 0., 1.], [.03, 0., 1.], [.03, 0., 1.]])
        ids = np.array([1, 1, 1, 2])
        legacy = loaded_legacy()
        expanded, owned, peers, ref, audit = bundle.augment_small_native_measurements(
            xyz, native, residual, reference, samples, ids, ["1"], tree_type=legacy["proposer"].cKDTree)
        self.assertEqual(len(expanded), 23)
        self.assertEqual(int(owned[:, 20:].sum()), 1)
        self.assertFalse(ref[:, 20:].any())
        self.assertFalse(peers[:, 20:].any())
        self.assertTrue(audit["restored_geometry_requires_recomputed_quality"])

    def test_original_pixel_raw_audit_cannot_be_inflated_by_vertex_duplicates(self):
        uv = np.zeros((200, 2), np.int64)
        packed = np.packbits(np.ones((1, 1, 8), bool), axis=2)
        relation, audited = raw_relation_from_unique_pixels(packed, np.array([1, 1, 8]), uv,
                                                            np.arange(200), np.ones((1, 200), bool))
        self.assertFalse(audited.any()); self.assertFalse(relation.any())

    def test_registration_is_not_a_dataset_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "camera.txt"
            path.write_text("m_depthShift = 1000\n")
            with self.assertRaisesRegex(ValueError, "unknown"):
                calibration_proof({"dataset": "scannet"}, path)

    def test_post_publication_guard_is_component_like(self):
        self.assertTrue(callable(bundle.final_publication_guard.construct))
        self.assertTrue(callable(bundle.core_pre_stage_capture.construct))


if __name__ == "__main__":
    unittest.main()
