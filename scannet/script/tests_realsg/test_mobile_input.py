import unittest, tempfile, json, hashlib
from pathlib import Path
import cv2
import numpy as np
from prepare_arkitscenes import trajectory_matrix, rectification_maps
from pipeline_components.sam3_frontend import validate_recognition

class MobileInputChecks(unittest.TestCase):
    def test_official_world_to_camera_is_inverted(self):
        row = np.array([1., 0, 0, .2, .3, -.5, 1.2])
        pose = trajectory_matrix(row)
        p = np.array([.4, .1, 2.])
        camera = cv2.Rodrigues(row[1:4])[0]@p+row[4:]
        np.testing.assert_allclose(pose[:3,:3]@camera+pose[:3,3], p, atol=1e-12)

    def test_intrinsic_inverse_warp_preserves_camera_ray(self):
        source = np.array([[210., 0, 126.], [0, 209., 96.], [0,0,1.]])
        target = np.array([[214., 0, 128.], [0, 213., 94.], [0,0,1.]])
        mx,my = rectification_maps(source,target,(192,256))
        for u,v in [(0,0),(80,100),(255,191)]:
            a=np.linalg.inv(source)@np.array([mx[v,u],my[v,u],1.])
            b=np.linalg.inv(target)@np.array([u,v,1.])
            np.testing.assert_allclose(a,b,atol=1e-7)
        self.assertEqual(mx.dtype,np.float32)

    def test_local_tags_are_tied_to_real_rgb_and_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene=Path(tmp); (scene/'refined_instance').mkdir()
            rgb=scene/'rgb.png'; rgb.write_bytes(b'unique source')
            tags=scene/'refined_instance/0.json';tags.write_text('{"objects":[]}')
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            receipt={'provider':'local_ram_plus','complete':True,'native_vocabulary':True,
                'paid_api_calls':0,'ground_truth_used':False,
                'frames':{'0':{'rgb_sha256':digest(rgb),'tags_sha256':digest(tags)}}}
            jobs=[{'frame_id':'0','rgb':rgb}]
            validate_recognition(scene,jobs,receipt)
            tags.write_text('{"objects":[{"name":"fabricated"}]}')
            with self.assertRaisesRegex(ValueError,'Changed or unverified'):
                validate_recognition(scene,jobs,receipt)
            with self.assertRaises(ValueError): validate_recognition(scene,jobs,{'provider':'invented','complete':True})

if __name__=='__main__':unittest.main()
