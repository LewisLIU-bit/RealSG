import unittest
import numpy as np
from native_measurement_ownership import provisional


class CompleteMeasuredNativeOwnership(unittest.TestCase):
    def data(self):
        xyz = np.array([[i / 100., 0., 0.] for i in range(12)])
        native = np.zeros((2, 12), bool); native[0, :4] = True; native[1, 4:7] = True
        peer = np.ones((2, 12), bool)
        core = np.zeros_like(peer); core[0, 7:9] = True; core[1, 10:] = True
        return native, peer, xyz, core

    def test_peers_never_erase_even_single_view_small_native_measurements(self):
        native, peer, xyz, core = self.data()
        masks, audit, _ = provisional(native, peer, xyz, core)
        self.assertTrue(np.array_equal(masks[:len(native)], native))
        self.assertFalse(masks[len(native):, native.any(0)].any())
        self.assertTrue(np.all(masks.sum(0) <= 1))
        self.assertFalse(audit["minimum_native_size_filter"])

    def test_rigid_transform_and_source_point_permutation_preserve_ownership(self):
        native, peer, xyz, core = self.data()
        masks, _, _ = provisional(native, peer, xyz, core)
        permutation = np.array([8, 2, 11, 0, 6, 10, 4, 1, 9, 3, 7, 5])
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        transformed, _, _ = provisional(native[:, permutation], peer[:, permutation],
            xyz[permutation] @ rotation.T + [13., -9., 2.], core[:, permutation])
        self.assertTrue(np.array_equal(transformed, masks[:, permutation]))

    def test_peer_row_reordering_cannot_steal_native_or_win_ambiguous_tie(self):
        native, peer, xyz, core = self.data()
        core[:] = False
        result, _, _ = provisional(native, peer, xyz, core)
        other, _, _ = provisional(native, peer[::-1], xyz, core[::-1])
        self.assertTrue(np.array_equal(result[:2], other[:2]))
        self.assertFalse(result[2:].any())


if __name__ == "__main__":
    unittest.main()
