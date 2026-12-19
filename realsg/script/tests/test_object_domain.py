"""Structural labels, not arbitrary substrings, define the fine parent domain."""
import json
import unittest

from realsg.coarse_names import parse
from realsg.object_domain import structure_parent


class ObjectDomainTests(unittest.TestCase):
    def test_structural_name_forms(self):
        for head in ('wall', 'floor', 'ceiling', 'beam'):
            for name in (head, head+' made of concrete'):
                with self.subTest(name=name):
                    self.assertTrue(structure_parent({'name': name}))
        self.assertTrue(structure_parent({'name': '  BEAM  Made Of  Wood '}))
        for name in ('beam lamp', 'light beam', 'wooden beam', 'beam and shelf', 'beam with', None):
            self.assertFalse(structure_parent({'name': name}))
        self.assertTrue(structure_parent({'name': 'beam with trim'}))
        self.assertFalse(structure_parent({'name': 'wall with trim'}))

    def test_beam_scope(self):
        answer, _ = parse(json.dumps({'1': 'beam', '2': 'beam light'}), {'labels': {'a': 1, 'b': 2}})
        self.assertEqual(answer['coarse']['a']['scope'], 'surface')
        self.assertEqual(answer['coarse']['b']['scope'], 'object')
