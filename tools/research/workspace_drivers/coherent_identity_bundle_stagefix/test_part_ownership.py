import tempfile
import unittest
from pathlib import Path

import numpy as np

from part_ownership import guard_part_ownership


def graph():
    return dict(object_nodes=dict(nodes={"8": {}, "17": {}}),
                part_nodes={"opaque_part": dict(id="opaque_part", parent_id="8", status="confirmed")},
                part_relations=[dict(source_id="opaque_part", target_id="8", description="part_of"),
                                dict(source_id="opaque_part", target_id="17", description="part_of")])


class PartOwnershipTests(unittest.TestCase):
    def test_mixed_final_owner_withholds_confirmed_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            scene = Path(temp)
            (scene / "parts").mkdir()
            points = np.array([[0., 0, 0], [.2, 0, 0]])
            path = scene / "parts/opaque_part.points.npy"
            np.save(path, points)
            before = path.read_bytes()
            result, receipt = guard_part_ownership(graph(), points, np.array([8, 17]), scene)
            self.assertEqual(result["part_nodes"]["opaque_part"]["status"], "provisional")
            self.assertEqual(result["part_relations"], [])
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(receipt["decisions"][0]["owned_by_parent"], 1)

    def test_known_parent_keeps_only_edge_to_actual_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            scene = Path(temp)
            (scene / "parts").mkdir()
            xyz = np.array([[0., 0, 0], [.2, 0, 0]])
            np.save(scene / "parts/opaque_part.points.npy", xyz)
            result, receipt = guard_part_ownership(graph(), xyz, np.array([8, 8]), scene)
            self.assertEqual(result["part_nodes"]["opaque_part"]["status"], "confirmed")
            self.assertEqual([r["target_id"] for r in result["part_relations"]], ["8"])
            self.assertEqual(receipt["confirmed_parts_retained"], ["opaque_part"])

    def test_missing_or_distant_points_remain_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            scene = Path(temp)
            xyz = np.array([[0., 0, 0]])
            result, _ = guard_part_ownership(graph(), xyz, np.array([8]), scene)
            self.assertEqual(result["part_nodes"]["opaque_part"]["status"], "provisional")
            (scene / "parts").mkdir()
            np.save(scene / "parts/opaque_part.points.npy", xyz + 1.)
            result, _ = guard_part_ownership(graph(), xyz, np.array([8]), scene)
            self.assertEqual(result["part_relations"], [])

    def test_tied_nearest_owners_are_unknown_under_point_reordering(self):
        with tempfile.TemporaryDirectory() as temp:
            scene = Path(temp)
            (scene / "parts").mkdir()
            xyz = np.array([[-.02, 0, 0], [.02, 0, 0]])
            np.save(scene / "parts/opaque_part.points.npy", np.array([[0., 0, 0]]))
            for order in [[0, 1], [1, 0]]:
                result, _ = guard_part_ownership(graph(), xyz[order], np.array([8, 17])[order], scene)
                self.assertEqual(result["part_nodes"]["opaque_part"]["status"], "provisional")
                self.assertEqual(result["part_relations"], [])

    def test_rigid_and_point_order_invariance_without_promoting_provisional(self):
        with tempfile.TemporaryDirectory() as temp:
            scene = Path(temp)
            (scene / "parts").mkdir()
            xyz = np.array([[0., 0, 0], [.2, .1, 0]])
            g = graph()
            g["part_nodes"]["opaque_part"]["status"] = "provisional"
            np.save(scene / "parts/opaque_part.points.npy", xyz)
            a, _ = guard_part_ownership(g, xyz, np.array([8, 8]), scene)
            rotated = xyz @ np.array([[0., -1, 0], [1., 0, 0], [0., 0, 1]]) + [20, -5, 13]
            np.save(scene / "parts/opaque_part.points.npy", rotated)
            b, _ = guard_part_ownership(g, rotated[::-1], np.array([8, 8]), scene)
            self.assertEqual(a["part_nodes"], b["part_nodes"])
            self.assertEqual(a["part_relations"], b["part_relations"])
            self.assertEqual(b["part_nodes"]["opaque_part"]["status"], "provisional")


if __name__ == "__main__":
    unittest.main()
