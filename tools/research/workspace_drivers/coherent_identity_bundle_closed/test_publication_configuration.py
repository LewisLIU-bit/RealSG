import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from publication_configuration import resolve_publication_fitting, validate_publication_configuration

REPO = Path("/home/lewisliu/PartAware-SG")
sys.path.insert(0, str(REPO / "scannet/script"))


class PublicationStageBinding(unittest.TestCase):
    def setUp(self):
        import run_pipeline
        from run_gpt_comparison import configure_profile
        configure_profile("v19", run_pipeline.components)
        self.registry = run_pipeline.components

    def test_actual_v19_transition_resolves_face_from_initial_plane(self):
        from pipeline_components import face_boxes, plane_boxes
        self.assertIs(self.registry.BOX_FITTING, plane_boxes)
        selected, proof = resolve_publication_fitting(self.registry)
        self.assertIs(selected, face_boxes)
        self.assertEqual(proof["initial"]["sha256"], plane_boxes.component_sha256())
        self.assertEqual(proof["publication"]["sha256"], face_boxes.component_sha256())
        self.assertEqual(len(proof["transitions"]), 1)

    def test_initial_plane_declaration_fails_before_any_scene_replay(self):
        from publication_configuration import record
        spec = dict(runtime_sources=dict(active_box_fitting=record(self.registry.BOX_FITTING)),
                    runtime_configuration=dict(box_fitting_component_sha256=self.registry.BOX_FITTING.component_sha256()))
        with self.assertRaisesRegex(ValueError, "actual configured stage transition"):
            validate_publication_configuration(self.registry, spec)

    def test_actual_publication_declaration_passes_without_changing_registry(self):
        initial = self.registry.BOX_FITTING
        selected, binding = resolve_publication_fitting(self.registry)
        spec = dict(runtime_sources=dict(active_box_fitting=binding["publication"]),
                    runtime_configuration=dict(box_fitting_component_sha256=selected.component_sha256()))
        self.assertIs(validate_publication_configuration(self.registry, spec)[0], selected)
        self.assertIs(self.registry.BOX_FITTING, initial)

    def test_unknown_dynamic_fitter_installation_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unknown.py"
            path.write_text("def construct(context):\n import pipeline_components as registry\n registry.BOX_FITTING = context.choice\n")
            spec = importlib.util.spec_from_file_location("unknown_publication_transition", path)
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            registry = SimpleNamespace(BOX_FITTING=None, FINAL_GEOMETRY=[module])
            with self.assertRaisesRegex(ValueError, "Unknown active"):
                resolve_publication_fitting(registry)


if __name__ == "__main__":
    unittest.main()
