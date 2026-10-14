import ast
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import recover_core_capture as recovery


class RecoveryContracts(unittest.TestCase):
    def test_actual_patch_changes_only_capture_builtin_guards(self):
        here = Path(__file__).resolve().parent.parent / "coherent_identity_bundle"
        result = recovery.validate_capture_only_patch(
            here / "core_capture_failure_archive/bundle_replay.py", here / "bundle_replay.py")
        self.assertEqual(result["builtin_guards_added"], 2)
        self.assertFalse(result["candidate_identity_score_logic_changed"])

    def test_other_algorithm_change_cannot_hide_behind_metadata_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = '''def identity():
    return 7
def _capture_construct(context):
    for value in context:
        if inspect.ismodule(value):
            pass
    for component in context:
        if inspect.ismodule(component):
            pass
'''
            new = old.replace("if inspect.ismodule(value):", 'if inspect.ismodule(value) and getattr(value, "__file__", None):')
            new = new.replace("if inspect.ismodule(component):", 'if inspect.ismodule(component) and getattr(component, "__file__", None):')
            (root / "before.py").write_text(old)
            (root / "after.py").write_text(new.replace("return 7", "return 8"))
            with self.assertRaises(ValueError):
                recovery.validate_capture_only_patch(root / "before.py", root / "after.py")

    def test_capture_inventory_skips_builtin_in_direct_and_list_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "original/dataset/opaque", root / "control/dataset/opaque"
            for scene in [source, target]:
                (scene / "refined_instance").mkdir(parents=True)
                (scene / "recognition_provenance.json").write_text(json.dumps(dict(
                    complete=True, request_fingerprint="same", expected_frame_ids=["f"])))
                for suffix in [".png", "_instance.json", ".json"]:
                    (scene / "refined_instance" / ("f" + suffix)).write_bytes(b"unchanged source")
            (source / "sam3_cache").mkdir()
            (source / "sam3_cache/f.npz").write_bytes(b"signed original cache")
            graph = dict(object_nodes=dict(nodes={}), geometry_provenance=dict(observed_ply="observed.ply"))
            (target / "topology_map.json").write_text(json.dumps(graph))
            (target / "validated_object_tracks.json").write_text("{}")
            for filename in ["native.ply", "observed.ply"]:
                (target / filename).write_bytes(b"actual existing stage")
            manifest = root / "manifest.json"
            manifest.write_text("{}")
            job = dict(frame_id="f")
            for key in ["rgb", "pose", "depth"]:
                path = root / key
                path.write_bytes(b"original metric capture")
                job[key] = path
            registry = ModuleType("pipeline_components")
            registry.direct_builtin = sys
            registry.list_builtin = [sys]
            real_module = ModuleType("ordinary_file_module")
            real_module.__file__ = str(root / "ordinary.py")
            (root / "ordinary.py").write_text("VALUE = 1\n")
            registry.real = real_module
            bundle_path = Path(__file__).with_name("bundle_replay.py")
            tree = ast.parse(bundle_path.read_text())
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_capture_construct")
            globals_ = dict(Path=Path, inspect=inspect, sys=sys, shutil=shutil, json=json,
                            __file__=str(bundle_path), sign_file=recovery.sign, sha_file=recovery.sha,
                            _json=lambda p: json.loads(Path(p).read_text()),
                            load_capture_files=lambda *a, **k: (dict(dataset="dataset", scene_id="opaque"), [job], None, None, None, {}))
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(bundle_path), "exec"), globals_)
            context = SimpleNamespace(scene=target, manifest=manifest, graph_geometry=target / "native.ply",
                research_core_capture_source=source, research_core_capture_fingerprint=recovery.FROZEN_CORE,
                event=lambda *a, **k: None)
            with patch.dict(sys.modules, pipeline_components=registry):
                globals_["_capture_construct"](context)
            result = json.loads((target / "core_pre_stage_snapshot/core_pre_stage_receipt.json").read_text())
            self.assertEqual(set(result["executed_sources"]), {"ordinary_file_module"})
            self.assertEqual(len(result["files"]), 4)
            self.assertFalse(result["full_geometry_replay"])

    def test_archived_file_lookup_never_matches_basename_or_equal_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.py", root / "second.py"
            first.write_text("same")
            second.write_text("same")
            records = {str(first): recovery.sign(first)}
            with self.assertRaises(ValueError):
                recovery.archived_copy(records, str(second))

    def test_signed_pre_stage_change_rejects_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stage.json"
            path.write_text("original")
            record = recovery.sign(path)
            path.write_text("changed")
            with self.assertRaises(ValueError):
                recovery.verify(record)


if __name__ == "__main__":
    unittest.main()
