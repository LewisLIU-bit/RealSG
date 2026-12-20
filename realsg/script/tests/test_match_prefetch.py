"""Test bounded, ordered mask prefetch without a GPU, a model or network access."""
from contextlib import closing
import sqlite3
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch, Mock

import numpy as np
from realsg import fine_joint_association as joint
from realsg.execution_tuning import GIB


class PrefetchTests(TestCase):
    def test_capacity(self):
        def width(free=8, slots=24, ram=32, seconds=.05):
            info = dict(cpu_slots=slots, available_bytes=ram*GIB)
            return joint._prefetch_width(info, free*GIB, GIB//2, .36, seconds)
        self.assertEqual(width(), 8)
        self.assertEqual(width(seconds=.2), 2)
        self.assertEqual(width(slots=3), 2)
        self.assertEqual(width(ram=6), 1)
        self.assertEqual(width(free=1), 0)
        self.assertEqual(width(slots=1), 0)
        self.assertEqual(width(ram=4), 0)

    def test_mask_bytes_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.npz'
            masks = np.random.default_rng(77).integers(0, 2, (8, 57, 91)).astype(bool)
            np.savez_compressed(path, masks=masks)
            ix = np.arange(13) * 57 // 13
            iy = np.arange(13) * 91 // 13
            grid = ix[:,None]*91 + iy[None,:]
            packed, _ = joint._read_mask_planes(path, (57,91), grid)
            actual = np.unpackbits(packed, axis=2, count=13)
            np.testing.assert_array_equal(actual, masks[:,ix[:,None],iy])
            with self.assertRaisesRegex(ValueError, 'shape changed'):
                joint._read_mask_planes(path, (91,57), grid)

    def test_order_and_resume(self):
        with closing(sqlite3.connect(':memory:')) as db:
            db.execute('create table todo (a text,b text,done integer)')
            db.executemany('insert into todo values(?,?,?)', [(f"{i:04d}",f"{i+1:04d}",i%5==0) for i in range(331)])
            loader = SimpleNamespace(backend=SimpleNamespace(cache_masks=False, pair_batch=8))
            loader.get_many = lambda keys: keys
            result = []
            with closing(joint._MaskPrefetch(loader)) as pf:
                for keys, pairs in joint._match_batches(db, ' FROM todo WHERE done=0 ', loader, pf):
                    self.assertEqual(keys,pairs)
                    db.executemany('update todo set done=1 where a=? and b=?',keys)
                    result.extend(int(x) for x,y in keys)
                    loader.backend.pair_batch = 1
            self.assertEqual(result, [i for i in range(331) if i%5])

    @staticmethod
    def cache():
        backend = SimpleNamespace(binding={'preprocess':{'resolution':3}},
            frame_shapes={i:(9,13) for i in range(8)}, frame_costs={i:1024 for i in range(8)},
            mask_planes={}, probe_features={}, cache_masks=True, timings=[])
        backend._nearest_indices = lambda *args: np.arange(9).reshape(3,3)
        backend._admit = lambda n: True
        backend._store_planes = lambda k,v,w: backend.mask_planes.update({k:(v,w)})
        frames = {i:[dict(mask_source=dict(path=i,sha256=str(i)))] for i in range(8)}
        return SimpleNamespace(backend=backend, byframe=frames, has_receipt=lambda a,b:b==1)

    def test_dedup_and_main_thread_ownership(self):
        cache = self.cache()
        parent = threading.get_ident()
        reads = []
        def load(path, shape, grid):
            self.assertNotEqual(threading.get_ident(), parent)
            reads.append(path)
            return np.ones(4,np.uint8), .1
        def store(k,v,w):
            self.assertEqual(threading.get_ident(), parent)
            cache.backend.mask_planes[k] = (v,w)
        cache.backend._store_planes = store
        page = [(0,i) for i in range(1,8)]
        with closing(joint._MaskPrefetch(cache)) as pf, patch.object(joint, '_read_mask_planes', load):
            pf._resize = Mock()
            pf.width = 3
            for i, key in enumerate(page):
                pf.prepare([key],page,i)
                self.assertLessEqual(len(pf.pending),3)
            self.assertEqual(sorted(reads),[0,2,3,4,5,6,7])
            self.assertEqual(pf.loaded,7)
        self.assertFalse(pf.pending)
        self.assertIsNone(pf.pool)

    def test_pressure_fallback_and_bad_data(self):
        for error in (MemoryError,ValueError):
            with closing(joint._MaskPrefetch(self.cache())) as pf, patch.object(
                    joint,'_read_mask_planes',side_effect=error):
                pf._resize = Mock()
                pf.width = 2
                if error is MemoryError:
                    pf.prepare([(0,2)],[(0,2)],0)
                    self.assertTrue(pf.disabled)
                    self.assertEqual(pf.fallbacks,1)
                    self.assertFalse(pf.pending)
                else:
                    with self.assertRaises(ValueError):
                        pf.prepare([(0,2)],[(0,2)],0)
