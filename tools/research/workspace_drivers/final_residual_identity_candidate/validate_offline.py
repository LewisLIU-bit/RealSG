"""Small synthetic bundle validation and old-source preservation receipt."""

import json
from pathlib import Path
import sys
import time
import unittest

from cached_original_adapter import sha_file


def main():
    directory = Path(__file__).resolve().parent
    old = directory.parent / "native_anchor_candidate"
    frozen = old / "frozen_0011_adapter_sources"
    snapshot = json.loads((frozen / "local_snapshot_receipt.json").read_text(encoding="utf-8"))
    preservation = []
    for row in snapshot["copied_sources"]:
        for root, kind in [(old, "current_old_source"), (frozen, "frozen_0011_source")]:
            actual = sha_file(root / row["file"])
            preservation.append(dict(kind=kind, file=row["file"], sha256=actual,
                                     expected_sha256=row["sha256"], unchanged=actual == row["sha256"]))
    additional_baseline = {
        "prepare_original_evidence.py": "9ab41875667616c8d613b10accd380f82584a9094cd4e4d2c3e6cd859f370add",
        "observed_voxel_publication.py": "983c37a2f46a2a4bc18ee2cdd734a7bd79ef5d1e704ef4e058400084e17fdb36",
        "publication_provenance.py": "200f088336d60ffb9e7e9f47bb6bcd7b7b213a17138e329d2bef817eef8862d2",
        "reference_canonical_geometry.py": "7ab403a777de008be7155ba16297146d461170238633aac186191819c696bef1",
    }
    for name, expected in additional_baseline.items():
        actual = sha_file(old / name)
        preservation.append(dict(kind="current_old_source", file=name, sha256=actual,
                                 expected_sha256=expected, unchanged=actual == expected))
    start = time.monotonic()
    suite = unittest.defaultTestLoader.discover(str(directory), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    unchanged = all(row["unchanged"] for row in preservation)
    receipt = dict(complete=result.wasSuccessful() and unchanged,
                   phase="isolated_synthetic_bundle_validation",
                   tests_run=result.testsRun, test_failures=len(result.failures),
                   test_errors=len(result.errors), test_seconds=time.monotonic() - start,
                   preserved_old_source_records=preservation,
                   current_old_sources_verified_unchanged=sum(
                       row["kind"] == "current_old_source" and row["unchanged"] for row in preservation),
                   frozen_0011_sources_verified_unchanged=sum(
                       row["kind"] == "frozen_0011_source" and row["unchanged"] for row in preservation),
                   source_preservation_passed=unchanged,
                   candidate_files=[dict(file=path.name, sha256=sha_file(path))
                                    for path in sorted(directory.iterdir())
                                    if path.is_file() and path.suffix in {".py", ".md"}],
                   old_snapshot_verified_against_WSL_completion=snapshot["verified_against_WSL_completion"],
                   old_snapshot_scope="local copied source bytes only",
                   no_files_outside_this_candidate_written_by_validator=True,
                   synthetic_evidence_only=True, full_scene_AP_runs=0,
                   full_geometry_replay=False, new_graph_nodes_published=False,
                   production_registered=False, GT_used=False, new_API_calls=0,
                   new_model_initializations=0, training=False,
                   new_method_family_count_claimed=False)
    output = directory / "offline_validation_receipt.json"
    output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(complete=receipt["complete"], tests_run=result.testsRun,
                          source_preservation_passed=unchanged)))
    return 0 if receipt["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
