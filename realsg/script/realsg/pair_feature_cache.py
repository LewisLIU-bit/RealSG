"""Scene-wide, canonical pair-conditioned descriptors; identity-free cache boundary."""
from __future__ import annotations
import fcntl,json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from .frontend_contract import json_sha
from .stage_evidence import asset
from .mask_entities import mask_stream
from .gpt_vision import atomic_json
from .fine_mask_inventory import mask_key,write_npz

class PairFeatureCache:
    def __init__(self,root,inventory,backend):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.inventory=inventory;self.backend=backend;self.hits=0;self.computes=0
        self.byframe = {f: [] for f in inventory['frames']}
        for mask in inventory['masks']:
            self.byframe[mask['frame_id']].append(mask)
        for masks in self.byframe.values():
            masks.sort(key=mask_key)
        if getattr(backend, 'cache_masks', False) and not backend.frame_costs:
            # Reserve decoded mask bytes, even when the file stores packed bits.
            from zipfile import ZipFile
            paths = {m['mask_source']['path'] for m in inventory['masks']}
            costs = {}
            backend.frame_shapes = {m['mask_source']['path']: tuple(inventory['frames'][m['frame_id']]['rgb_shape'][:2])
                                    for m in inventory['masks'] if 'rgb_shape' in inventory['frames'][m['frame_id']]}
            for path in paths:
                with ZipFile(path) as archive, mask_stream(archive) as header:
                    _, (n, h, w), _, dtype, _ = header
                    costs[path] = n * h * w * dtype.itemsize
            backend.frame_costs = costs
            backend.mask_working_set = sum(costs.values())
        self.adapter = asset(__file__)
        self.prior = None

    def import_completed_pairs(self, previous):
        """Read only exact, receipted scalar results from an explicit match restart."""
        refs = {Path(r['path']).name:r for r in previous['inputs']['implementation']}
        old = dict(self.backend.binding, adapter=refs['segmast3r_adapter.py'])
        if 'pair_batch' not in previous['inputs']:
            old.pop('pair_batch', None)
            old.pop('reuse_tokens', None)
        self.prior = dict(adapter=refs['pair_feature_cache.py'], model=old)

    def _existing(self, binding):
        key = json_sha(binding)
        if self.prior and not (self.root/(key+'.json')).exists():
            prior = {**binding, **self.prior}
            old_key = json_sha(prior)
            if (self.root/(old_key+'.json')).exists():
                return old_key, prior
        return key, binding

    def _binding(self, a, b):
        ma, mb = self.byframe[a], self.byframe[b]
        return {'schema':'realsg_pair_features_v1','namespace':self.inventory['source']['sha256'],
                 'frames':[a,b],'rgb':[self.inventory['frames'][f]['rgb'] for f in (a,b)],
                 'model':self.backend.binding,'adapter':self.adapter,
                 'masks':[[{'key':mask_key(m),'contour':m['mask_source'],'index':m['amg_index']} for m in ms] for ms in (ma,mb)]}

    def has_receipt(self, a, b):
        key, _ = self._existing(self._binding(*sorted((str(a), str(b)))))
        return (self.root/(key+'.json')).is_file()

    def request(self, a, b):
        frames = self.inventory['frames']
        return frames[a], frames[b], self.byframe[a], self.byframe[b]

    def probes(self, tables, count):
        """Sample real canonical seed-target requests, not arbitrary RGB frames."""
        pairs = {}
        for pid in self.inventory['parent_ids']:
            table = tables[str(pid)]
            if len(table['entities']) < 2:
                continue
            frames = sorted({m['frame_id'] for m in self.inventory['masks'] if int(m['parent_id']) == int(pid)})
            for fid in frames:
                for seed in table['seed_frames']:
                    if fid != seed:
                        pairs[tuple(sorted((fid, seed)))] = None
                    if len(pairs) == count:
                        return [self.request(*pair) for pair in pairs]
        # Small scenes need not lose all tuning because the hardware ceiling grew.
        from .execution_tuning import power_floor
        width = power_floor(len(pairs)) if len(pairs) >= 4 else 0
        return [self.request(*pair) for pair in list(pairs)[:width]]

    def get_or_compute(self, frame_a, frame_b):
        return self.get_many([(frame_a, frame_b)])[0]

    def get_many(self, requests):
        ordered = [(str(a), str(b)) for a, b in requests]
        if any(a == b for a, b in ordered):
            raise ValueError('Seed-seed/self pair is unnecessary')
        pairs = dict.fromkeys(tuple(sorted(pair)) for pair in ordered)
        keys, bindings = {}, {}
        for pair in pairs:
            keys[pair], bindings[pair] = self._existing(self._binding(*pair))
        found, missing = {}, []
        with ExitStack() as locks:
            # All contenders take locks in the same order, including reversed requests.
            for key in sorted(keys.values()):
                lock = locks.enter_context((self.root/(key+'.lock')).open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX)
            for pair, key in keys.items():
                path, receipt = self.root/(key+'.npz'), self.root/(key+'.json')
                if not receipt.exists():
                    missing.append(pair)
                    continue
                saved = json.loads(receipt.read_text())
                if saved.get('binding') != bindings[pair] or saved.get('data') != asset(path):
                    raise ValueError('Pair cache integrity/binding mismatch')
                with np.load(path, allow_pickle=False) as z:
                    found[pair] = z['desc_a'], z['desc_b']
            probes = getattr(self.backend, 'probe_features', {})
            for pair in missing:
                if pair in probes:
                    found[pair] = probes.pop(pair)
            infer = [p for p in missing if p not in found]
            batch = getattr(self.backend, 'pair_batch', 1)
            for start in range(0, len(infer), batch):
                group = infer[start:start+batch]
                # Never run a partial batch at an uncalibrated intermediate size.
                if batch > 1 and len(group) == batch:
                    values = self.backend.run_pairs([self.request(*p) for p in group])
                else:
                    values = [self.backend.infer_mask_features(*self.request(*p)) for p in group]
                if len(values) != len(group):
                    raise ValueError('Incomplete pair batch')
                found.update(zip(group, values))
            for (a, b), (da, db) in found.items():
                self._validate(da, self.byframe[a])
                self._validate(db, self.byframe[b])
            for pair in missing:
                a, b = pair
                key = keys[pair]
                path = self.root/(key+'.npz')
                da, db = found[pair]
                write_npz(path, desc_a=da, desc_b=db)
                atomic_json(self.root/(key+'.json'), dict(binding=bindings[pair], data=asset(path),
                            keys_a=[mask_key(m) for m in self.byframe[a]],
                            keys_b=[mask_key(m) for m in self.byframe[b]]), compact=True)
                self.computes += 1
        self.hits += len(ordered) - len(missing)
        result = []
        for a, b in ordered:
            pair = tuple(sorted((a, b)))
            da, db = found[pair] if a < b else found[pair][::-1]
            result.append(dict(pair_key=keys[pair], frames=(a, b), masks_a=self.byframe[a],
                               masks_b=self.byframe[b], desc_a=da, desc_b=db))
        return result

    @staticmethod
    def _validate(desc,masks):
        if desc.shape!=(len(masks),24) or desc.dtype!=np.float32 or np.any(np.isinf(desc)):
            raise ValueError('Invalid pair descriptors')
        # Entire NaN row means a mask vanished in the frozen nearest resampling.
        # It must enter review, never become a fabricated zero feature.
        partial=np.any(np.isnan(desc),axis=1)&~np.all(np.isnan(desc),axis=1)
        if np.any(partial):raise ValueError('Partial invalid descriptor')

    @staticmethod
    def score_parent(pair,parent_id):
        # Slice BEFORE dot product, normalization, max or any competition.
        ia=[i for i,m in enumerate(pair['masks_a']) if int(m['parent_id'])==int(parent_id)]
        ib=[i for i,m in enumerate(pair['masks_b']) if int(m['parent_id'])==int(parent_id)]
        return ([pair['masks_a'][i] for i in ia],[pair['masks_b'][i] for i in ib],
                pair['desc_a'][ia]@pair['desc_b'][ib].T/np.sqrt(24.))
