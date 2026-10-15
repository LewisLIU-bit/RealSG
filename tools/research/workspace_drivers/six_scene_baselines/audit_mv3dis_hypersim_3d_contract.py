"""Record why the completed MV3DIS Hypersim frontend cannot yet be called 3D/AP."""
import datetime, hashlib, json
from pathlib import Path

ROOT=Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin')
WORK=ROOT/'v20_work'
SCENES=('ai_005_001','ai_008_005','ai_010_003')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    service=WORK/'six_scene_runtime/mv3dis_hypersim_frontend_v1'
    status=json.loads((service/'service_status.json').read_text())
    spec=json.loads((service/'frozen_spec.json').read_text())
    assert status['state']=='frontend_complete_3D_pending' and (service/'frontend.exit').read_text().strip()=='0'
    assert status['full_3D_AP_complete'] is False
    counts={}
    for scene in SCENES:
        with __import__('numpy').load(WORK/f'six_scene_runtime/esam/{scene}/observed_domain.npz') as z:
            counts[scene]=int(len(z['xyz']))
    scannet=[]
    for scene in ('scene0011_00','scene0015_00','scene0019_00'):
        p=Path('/home/lewisliu/datasets/scannet/scans')/scene/(scene+'_vh_clean_2.0.010000.segs.json')
        d=json.loads(p.read_text()); scannet.append(dict(scene=scene,vertices=len(d['segIndices']),superpoints=len(set(d['segIndices'])),sha256=sha(p)))
    source_files=spec['source_files']
    receipt=dict(schema='eviscene.MV3DIS_hypersim_3d_contract_audit.v1',complete=True,
        created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        frontend_service='v20_work/six_scene_runtime/mv3dis_hypersim_frontend_v1',
        frontend_exit=0,frontend_state=status['state'],frontend_source_files=source_files,
        official_frontend='GroundingDINO + SAM2.1-Hiera-L; fixed 34/67/67 RGBs; no API/training',
        three_d_ap_complete=False,ap_computed=False,GT_read=False,
        native_3d_contract=[
            'Official mv3dis_main.py reads points_path/scene_id/<scene>_vh_clean_2.ply and scans_dir/scans/scene_id/<scene>_vh_clean_2.0.010000.segs.json.',
            'The three new Hypersim workspaces contain only fixed RGB-D/pose input and GT-free observed point domains; no compatible mesh/segs source was downloaded or present.',
            'Observed domains contain 4,356,441 / 3,700,561 / 5,274,892 points, while the native ScanNet anchors use 136,769–237,360 mesh vertices and 871–1,611 official superpoints.',
            'A synthetic voxel graph or fabricated triangle mesh would be a new 3D input/segmentation variant, so it is not counted as an official native MV3DIS Hypersim result.'
        ], observed_domain_points=counts, scannet_native_reference=scannet,
        reason='Hypersim native 3D input contract unresolved after frontend completion; preserve pending boundary rather than fabricate AP.',
        official_source_unchanged=True, input_rgb_bytes_unchanged=True, API_calls=0, training=False)
    out=WORK/'six_scene_runtime/mv3dis_hypersim_frontend_v1/3d_contract_audit.json'
    out.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(complete=True,ap_computed=False,points=counts)))
if __name__=='__main__':main()
