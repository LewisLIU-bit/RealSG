import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from final_package_export import sign_file
from native_geometry_reuse import create_reference, apply_reference, validate_reference


def fixture(root):
    old = dict(id="73", position=[1., 2., 3.], shape=dict(length=1., width=.3, height=2.,
        orientation=dict(x=0., y=0., z=0., w=1.)), name="opaque")
    graph_path, cloud_path, snapshot = root / "source.json", root / "source.ply", root / "stage.json"
    graph_path.write_text(json.dumps(dict(object_nodes=dict(nodes={"73": old}))))
    cloud_path.write_bytes(b"synthetic actual geometry binding")
    snapshot.write_text("{}")
    completion_path = root / "completion.json"
    completion_path.write_text(json.dumps(dict(complete=True, actual_full_cached_core_replay=True,
        source="opaque-source", stage_receipt=sign_file(snapshot), GT_used=False, training=False,
        final_graph=sign_file(graph_path), final_cloud=sign_file(cloud_path))))
    spec = dict(completed_core_stage=sign_file(completion_path), source="opaque-source",
        inputs=dict(core_snapshot_receipt=sign_file(snapshot)))
    native = np.ones((1, 40), bool)
    return spec, native, old


class NativeGeometryTests(unittest.TestCase):
    def test_exact_unchanged_identity_retains_actual_source_not_refitted_voxels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); spec, native, original = fixture(root)
            ref = create_reference(spec, ["73"], native, native.copy(), np.array([0]))
            altered = copy.deepcopy(original); altered["shape"]["height"] = .2
            graph = dict(object_nodes=dict(nodes={"73": altered}), geometry_provenance=dict(source="measured.ply"),
                scene_graph=dict(nodes={}, edges=[]))
            (root / "topology_map.json").write_text(json.dumps(graph))
            apply_reference(root, ref, 2.)
            final = json.loads((root / "topology_map.json").read_text())
            validate_reference(final, ref)
            self.assertEqual(final["object_nodes"]["nodes"]["73"]["shape"], original["shape"])
            self.assertEqual(final["scene_graph"]["nodes"]["73"]["position"], original["position"])
            self.assertFalse(final["geometry_provenance"]["retained_native_shape_reference"]["prior_geometry_is_new_camera_measurement"])

    def test_changed_or_fresh_identity_cannot_inherit_native_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec, native, _ = fixture(Path(tmp)); changed = native.copy(); changed[0, -1] = False
            ref = create_reference(spec, ["73"], native, changed, np.array([0]))
            self.assertEqual(ref["rows"], {})
            ref = create_reference(spec, ["73"], native, native, np.array([-1]))
            self.assertEqual(ref["rows"], {})

    def test_final_source_hash_mismatch_stops_geometry_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); spec, native, _ = fixture(root)
            (root / "source.ply").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                create_reference(spec, ["73"], native, native, np.array([0]))

    def test_post_publication_shape_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); spec, native, original = fixture(root)
            ref = create_reference(spec, ["73"], native, native, np.array([0]))
            graph = dict(object_nodes=dict(nodes={"73": copy.deepcopy(original)}))
            graph["object_nodes"]["nodes"]["73"]["position"][0] += .1
            with self.assertRaises(ValueError):
                validate_reference(graph, ref)

    def test_no_completion_never_claims_reconstructed_reference(self):
        ref = create_reference({}, ["73"], np.ones((1, 40), bool), np.ones((1, 40), bool), np.array([0]))
        self.assertFalse(ref["complete"])
        self.assertEqual(ref["rows"], {})


if __name__ == "__main__":
    unittest.main()
