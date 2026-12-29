"""Offline regression checks for exact AMG prompt selection and graph fallback."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from realsg.frontends import adaptive_decode as decode
from realsg.frontends import amg_surface as surface
from realsg.frontends import granular_masks as gm


def reference_probes(saliency, limit, gap):
    points = []
    for _ in range(limit):
        _, peak, _, (x, y) = cv2.minMaxLoc(saliency)
        if peak <= 0 or (gap and peak < 1.9):
            break
        points.append((x+.5, y+.5))
        radius = max(6, min(16, round(.7*peak))) if gap else 7
        cv2.circle(saliency, (x, y), radius, 0, -1)
    return np.asarray(points).reshape(-1, 2)


class AMGTest(unittest.TestCase):
    def test_projected_masks_preserve_order_and_duplicates(self):
        # Two distinct cameras provide the same supported part. Duplicate
        # source pixels are legitimate under reprojection.
        shape = (32, 40)
        target = np.ones(shape, dtype=bool)
        plane = target.copy()
        plane[:, 20:] = False
        destination = np.arange(target.size, dtype=np.int32)
        source = destination.copy()
        source[1] = source[0]
        scene = SimpleNamespace(grid=lambda _: shape,
                                reference_masks=lambda _: plane.reshape(1, -1))
        refs = [(v, destination, source) for v in (2, 1)]
        result = surface.SurfaceViews.guides(scene, 0, [target], refs, max_guides=1)
        self.assertEqual(len(result), 1)
        index, pos, neg, cameras = result[0]
        self.assertEqual((index, cameras), (0, [2, 1]))
        np.testing.assert_array_equal(pos, plane)
        np.testing.assert_array_equal(neg, ~plane)
        for invalid in (-1, target.size):
            source[1] = invalid
            with self.assertRaisesRegex(ValueError, 'outside mask grid'):
                surface.SurfaceViews.guides(scene, 0, [target], refs, max_guides=1)

    def test_prompt_order_and_suppression(self):
        rng = np.random.default_rng(1024)
        ties = np.zeros((65, 121), np.float32)
        ties[0, -1] = ties[16, 0] = ties[-1, -1] = ties[-1, 0] = 22.5
        ties[32, 32:99] = 1.9
        for image in (ties, np.zeros_like(ties), np.ones((1, 18), np.float32),
                      rng.integers(0, 40, size=(317, 401)).astype(np.float32),
                      rng.random((200, 251), dtype=np.float32)*12):
            for gap in (True, False):
                ref, candidate = image.copy(), image.copy()
                expected = reference_probes(ref, 128, gap)
                actual = gm.probes(candidate, 128, gap=gap)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(candidate, ref)

    def test_refresh_all_feature_levels_and_reject_layout_changes(self):
        graph = decode._PromptGraph.__new__(decode._PromptGraph)
        graph.shape = (4, 6)
        graph.features = (torch.zeros(4), torch.zeros(3), torch.zeros(2))
        predictor = SimpleNamespace(_features=dict(image_embed=torch.ones(4),
                                    high_res_feats=[torch.full((3,), 2.), torch.full((2,), 3.)]))
        self.assertTrue(graph.bind(predictor, graph.shape))
        self.assertEqual([float(v[0]) for v in graph.features], [1., 2., 3.])
        self.assertFalse(graph.bind(predictor, (6, 4)))
        predictor._features['image_embed'].zero_()
        predictor._features['high_res_feats'][1] = torch.ones(3)
        self.assertFalse(graph.bind(predictor, graph.shape))
        self.assertEqual(float(graph.features[0][0]), 1.)

    def test_calibration_requires_equal_outputs_and_speed(self):
        decoder = type('MaskDecoderGra', (), {})()
        predictor = SimpleNamespace(model=SimpleNamespace(sam_mask_decoder=decoder))
        gen = SimpleNamespace(predictor=predictor, points_per_batch=16, binary_masks=True,
                              use_m2m=True, pred_iou_thresh=.82)
        amg = SimpleNamespace(build_point_grid=lambda _: np.ones((1024, 2)))
        for changed, elapsed, status in ((True, .4, 'changed'), (False, .99, 'slower'),
                                         (False, .7, 'enabled')):
            def batch(g, points, shape, gra):
                delta = int(changed and gra == .85 and g.prompt_graph is not None)
                return (torch.tensor([1]), torch.tensor([delta]))
            with patch.dict('sys.modules', {'sam2.utils.amg': amg}), \
                    patch.object(decode, 'headroom', return_value=8*decode.GIB), \
                    patch.object(decode, '_PromptGraph'), patch.object(decode, 'binary_batch', batch), \
                    patch.object(torch.cuda, 'synchronize'), \
                    patch.object(decode.time, 'perf_counter', side_effect=[0, 1, 2, 2+elapsed]):
                result = decode.probe_graph(gen, (968, 1296))
            self.assertEqual(result['status'], status)
            self.assertEqual(gen.prompt_graph is not None, status == 'enabled')
            self.assertEqual(gen.pred_iou_thresh, .82)

    def test_tail_and_failed_replay_return_to_predictor(self):
        shape = (5, 6)
        graph = SimpleNamespace(width=4, shape=shape, replay=Mock(side_effect=RuntimeError('unavailable')))
        predictor = Mock(device='cpu')
        gen = SimpleNamespace(predictor=predictor, multimask_output=True, points_per_batch=4,
                              prompt_graph=graph, refine_with_m2m=Mock(return_value='reference'))
        for count in (3, 4, 4):
            mask = torch.zeros(count, 1, 5, 6)
            predictor._predict.return_value = (mask, None, mask)
            self.assertEqual(decode._refine(gen, torch.ones(count, 2), shape, .45), 'reference')
            if count == 3:
                graph.replay.assert_not_called()
        graph.replay.assert_called_once()
        self.assertIsNone(gen.prompt_graph)
        self.assertEqual(gen.graph_trial['reason'], 'replay_error')

    def test_oom_retries_same_binary_recipe_first(self):
        gen = SimpleNamespace(predictor=Mock(), binary_masks=True, prompt_graph=Mock())
        retry = Mock()
        with patch.object(gm, 'proposals', side_effect=[torch.cuda.OutOfMemoryError(), ([], [0])]), \
                patch.object(torch.cuda, 'empty_cache'):
            result = gm.generate_frame(gen, np.zeros((5, 6, 3)), {}, 16, retry, raw=True)
        self.assertEqual(result, ([], [0], 16, True))
        self.assertIsNone(gen.prompt_graph)
        gen.predictor.reset_predictor.assert_called_once()
        retry.assert_not_called()


if __name__ == '__main__':
    unittest.main()
