import copy
import json
from pathlib import Path
import tempfile
import unittest

from final_package_export import sign_file
from frozen_source_manifest import create_manifest, validate_manifest


class FrozenCompleteSourceClosure(unittest.TestCase):
    def setUp(self):
        self.method = sign_file(Path("/home/lewisliu/PartAware-SG/scannet/script/run_gpt_comparison.py"))

    def test_actual_original_fingerprint_covers_late_image_shape_source(self):
        manifest = create_manifest(self.method)
        image = sign_file(Path("/home/lewisliu/PartAware-SG/scannet/script/pipeline_components/image_shape.py"))
        self.assertIn(image, manifest["files"])
        self.assertTrue(manifest["enumerated_aggregate_equals_authoritative_method"])
        self.assertFalse(manifest["model_forward"])

    def test_omitting_late_file_cannot_keep_authenticated_membership(self):
        manifest = create_manifest(self.method)
        manifest["files"] = [row for row in manifest["files"] if not row["path"].endswith("/image_shape.py")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad_manifest.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "membership or bytes changed"):
                validate_manifest(sign_file(path))

    def test_foreign_file_cannot_be_added_under_the_original_fingerprint(self):
        manifest = create_manifest(self.method)
        manifest["files"].append(sign_file(__file__))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad_manifest.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "membership or bytes changed"):
                validate_manifest(sign_file(path))


if __name__ == "__main__":
    unittest.main()
