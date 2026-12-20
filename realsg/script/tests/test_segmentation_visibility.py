"""Check the last MV3DIS pass after a partition rebuild."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import sparse

try:
    from realsg.frontends.mv3dis_run import MeasuredMV3DIS
except ModuleNotFoundError as error:
    if error.name != 'mv3dis_main':
        raise
    MeasuredMV3DIS = None


@unittest.skipIf(MeasuredMV3DIS is None, 'Requires the MV3DIS submodule')
class VisibilityTests(unittest.TestCase):
    def adapter(self):
        obj = object.__new__(MeasuredMV3DIS)
        obj._new_map = lambda name, dtype, shape: np.empty(shape, dtype=dtype)
        obj._working_dir = 'test'
        obj._working_maps = {}
        obj.scratch = SimpleNamespace(edges=0, skipped=0)
        obj.N, obj.M, obj.CH, obj.CW = 4, 1, 1, 4
        obj.max_neighbor_distance = 1
        obj._point_visibility_cache = None
        obj.mask_list = [np.array([[[1, 1, 0, 1]]], dtype=bool)]
        obj._current_points_seen = np.ones((4, 1), bool)
        return obj

    def test_reaggregate_on_new_partition(self):
        obj = self.adapter()
        x = np.arange(4).reshape(4, 1)
        args = (np.zeros_like(x), x, '2-norm', 0, [np.array([True])],
                np.ones((4, 1), np.uint8), np.ones((4, 1), np.float32))
        def confidence(ids):
            obj.seg_ids = np.array(ids)
            obj.seg_member_count = np.bincount(obj.seg_ids)
            obj.seg_num = len(obj.seg_member_count)
            obj.seg_indirect_neighbors = [sparse.csr_matrix(1-np.eye(obj.seg_num))]
            _, conf = obj.get_neighbor_seg_similar_confidence_matrix(*args)
            return conf.toarray()
        confidence([0, 1, 2, 3])
        actual = confidence([0, 0, 1, 1])
        self.assertEqual(actual[0, 1], .5)
        obj._point_visibility_cache = None
        np.testing.assert_array_equal(actual, confidence([0, 0, 1, 1]))
        self.assertEqual(confidence([0, 0, 1, 0])[0, 1], 0.)

    def test_labels_preserve_ties_and_mask_selection(self):
        obj = self.adapter()
        masks = np.array([[[1,1,0,0]], [[0,1,1,0]], [[1,1,1,1]]], dtype=bool)
        result = obj.update_masks_bounded([masks], [[True,True,False]], [[.5,.5,1.]])
        np.testing.assert_array_equal(result, [[[2,2,1,0]]])
        result = obj.update_masks_bounded([masks], [[False]*3], [[.5,.5,1.]])
        self.assertFalse(result.any())
