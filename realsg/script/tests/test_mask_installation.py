"""Offline installation and archive contracts. No model imports or scene data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import install
from realsg import mask_source
from realsg.frontends import amg_parts, mask_archive


class InstallationTests(unittest.TestCase):
    def test_one_mask_source_and_checkpoint(self):
        manifest = json.loads((install.CONFIG/'install_assets.json').read_text())
        self.assertIn('UnSAMv2', manifest['sources'])
        self.assertNotIn('realsg/script/thirdparty/sam2', manifest['submodules'])
        assets = [a['path'] for a in manifest['assets'] if a['path'].startswith(('sam2/', 'unsam/'))]
        self.assertEqual(assets, ['unsam/unsam_plus.pt'])

    def test_migrate_only_registration_owned_by_this_checkout(self):
        with TemporaryDirectory() as folder:
            installer = object.__new__(install.Installer)
            installer.python_check = Mock(return_value=folder)
            old = Path(folder)/'realsg_sam2.pth'
            old.write_text('/some/other/checkout\n')
            installer.remove_old_registration('python')
            self.assertTrue(old.exists())
            old.write_text(str(install.ROOT/'realsg/script/thirdparty/sam2')+'\n')
            with patch.object(install, 'event'):
                installer.remove_old_registration('python')
            self.assertFalse(old.exists())

    def test_upgrade_removes_only_obsolete_path(self):
        with TemporaryDirectory() as folder, patch.object(install, 'ROOT', Path(folder)), \
             patch.object(install, 'download'), patch.object(install, 'event'):
            root = Path(folder)
            config = root/'.realsg-local.json'
            config.write_text(json.dumps({'paths': {'sam2_checkpoint': 'old', 'other': 'keep'}}))
            installer = object.__new__(install.Installer)
            installer.records = installer.assets = root
            installer.manifest = json.loads((install.CONFIG/'install_assets.json').read_text())
            installer.args = Mock(main_python=install.sys.executable, asset_root=None)
            installer.main = Path(install.sys.executable)
            installer.upstream_sources = Mock()
            installer.check_unsam = Mock()
            installer.remove_old_registration = Mock()
            installer.upgrade_unsam()
            installer.check_unsam.assert_called_once()
            self.assertEqual(json.loads(config.read_text())['paths'],
                             {'other': 'keep', 'unsam_checkpoint': str(root/'unsam/unsam_plus.pt')})


class ArchiveTests(unittest.TestCase):
    def test_single_base_archive_and_geometry_only_publication(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            base = out/'base'
            base.mkdir()
            rgb = out/'test.rgb'
            rgb.write_bytes(b'synthetic')
            frame = dict(frame_id='test', rgb=str(rgb), rgb_shape=[20, 12, 3])
            child = np.indices((12, 20))[1] < 6
            parts, audit = amg_parts.decompose([dict(segmentation=m, predicted_iou=.8, stability_score=.9)
                                                for m in (np.ones_like(child), child)])
            row = mask_archive.save_base(frame, base, True, (12, 20, 3), parts, audit, {}, (10, 20))
            self.assertEqual(row, mask_archive.base_checkpoint(frame, base))
            self.assertEqual(list(base.glob('*.npz')), [base/'test.npz'])
            policy = dict(shared_parts=amg_parts.POLICY, observations='binding')
            mask_source.verify_manifest(mask_source.DEFAULT, dict(policy=dict(model=mask_source.MODEL)))
            with np.load(row['mask_path']) as z:
                masks = z['masks']
                np.testing.assert_array_equal(masks.sum(0), np.ones((20, 12)))
                np.testing.assert_array_equal(masks[1], np.rot90(child))
            streams = Mock()
            def write(rows, index, size, fn, *args):
                rows[index] = fn(*args)
            streams.submit.side_effect = write
            with patch('realsg.frontends.amg_surface.SurfaceViews') as views:
                views.return_value.correspondences.return_value = []
                views.return_value.guides.return_value = []
                views.return_value.sibling_votes.return_value = []
                views.return_value.grid.return_value = (20, 12)
                args = ({}, [frame], [row], out, policy, streams)
                published = mask_archive.publish_refined(*args)
                self.assertEqual(mask_archive.publish_refined(*args), published)
                streams.submit.assert_called_once()
                self.assertEqual(published[0]['surface_refinement']['lineage'], [0, 1])
