"""Scene-wide surface planning, mandatory continuity and structural boundaries."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from realsg.coarse_completion import (plan_global_surfaces, surface_completion_edges,
    structural_bridge_tasks, SURFACE_POLICY)
from realsg.local_partition_review import parse_structural_partition, validate_group


def scene(patches, family='floor'):
    points = np.concatenate(patches)
    owner = np.repeat(np.arange(1, len(patches)+1), [len(p) for p in patches])
    components = {i:[i] for i in range(1, len(patches)+1)}
    semantics = {str(i):{'name':family} for i in components}
    support = {'review_counts':{f:{i:100 for i in components} for f in ['a','b']},
               'view_groups':{'frame_to_group':{'a':'left','b':'right'}}}
    edges = surface_completion_edges(points, owner, semantics)
    return edges, components, semantics, support


def sheet(x=0., z=0.):
    a,b = np.mgrid[:10,:10]/10
    return np.column_stack([a.ravel()+x,b.ravel(),np.full(a.size,z)])


def group(ids):
    return dict(members=ids, relation='continuous_floor', name='floor', description='wood',
                reason='surface continues around the corner', support_views=['a','b'], conflict_views=[])


class StructuralReviewTests(unittest.TestCase):
    def test_long_occlusion_not_distance_veto(self):
        args = scene([sheet(),sheet(6)])
        plan = plan_global_surfaces(*args)
        task, = plan['tasks']
        self.assertTrue(task['global_structure'] and task['full_frame_context'])
        self.assertEqual(task['check_pairs'], [[1,2]])
        self.assertEqual(set(task['chosen']), {'a','b'})
        self.assertGreater(task['edges'][0]['distance_m'], 2.)

    def test_step_and_corner_are_not_one_surface(self):
        for args in (scene([sheet(),sheet(1,.05)], 'ceiling'),
                     scene([sheet()[:,[2,1,0]],sheet()[:,[0,2,1]]], 'wall')):
            self.assertTrue(args[0][0]['surface_evidence']['keep_separate'])
            self.assertFalse(plan_global_surfaces(*args)['tasks'])

    def test_material_contract(self):
        task = {'check_pairs':[[1,2]]}
        def decide(status, merge):
            data = {'groups':[group([1,2])] if merge else [], 'unchanged':[] if merge else [1,2],
                    'unresolved':[], 'needs_evidence':[], 'surface_checks':[[2,1,status]]}
            return parse_structural_partition(json.dumps(data),task,[1,2],['a','b'])
        self.assertTrue(decide('same_connected',True)['groups'])
        with self.assertRaisesRegex(ValueError, 'must merge'):
            decide('same_connected',False)
        for merge in (True, False):
            self.assertEqual(bool(decide('different_material',merge)['groups']),merge)
        for status in ('separate','uncertain'):
            with self.assertRaisesRegex(ValueError, 'bridge'):
                decide(status,True)
        with self.assertRaisesRegex(ValueError, 'Missing structural pair'):
            parse_structural_partition(json.dumps(dict(groups=[], unchanged=[1,2], unresolved=[],
                needs_evidence=[],surface_checks=[])),task,[1,2],['a','b'])

    def test_no_indirect_step_or_local_bypass(self):
        _, components, semantics, support = scene([sheet(),sheet(1),sheet(2)])
        counts = {i:100 for i in components}
        task = dict(global_structure=True, surface_family='floor', members=[1,2,3],edges=[],
                    blocked_pairs=[dict(members=[1,3])])
        def validate(ids):
            return validate_group(group(ids),task,['a','b'],support,semantics,components,counts)
        self.assertEqual(validate([1,2])['members'],[1,2])
        with self.assertRaisesRegex(ValueError,'Cannot bridge'):
            validate([1,2,3])
        task['global_structure'] = False
        with self.assertRaisesRegex(ValueError,'global structure review'):
            validate([1,2])

    def test_bridge_uses_complete_components_and_respects_veto(self):
        args = scene([sheet(i) for i in range(4)])
        with patch.dict(SURFACE_POLICY,maximum_members=2):
            plan = plan_global_surfaces(*args)
        self.assertEqual(len(plan['tasks']),2)
        current={t['members'][0]:t['members'] for t in plan['tasks']}
        def bridges():
            return structural_bridge_tasks(plan,current,args[2],args[3],[],{})
        task, = bridges()
        self.assertEqual(set(task['members']),set(current))
        plan['deferred'][0]['defer_reason']='explicit_separate'
        self.assertFalse(bridges())
