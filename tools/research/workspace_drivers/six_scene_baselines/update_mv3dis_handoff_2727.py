"""Append the completed-MV3DIS-frontend / native-3D-blocker handoff."""
import hashlib,json
from pathlib import Path
ROOT=Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin')
WORK=ROOT/'v20_work'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def replace_once(text,old,new):
    assert text.count(old)==1,old[:100]
    return text.replace(old,new)
def main():
    audit=read(WORK/'six_scene_runtime/mv3dis_hypersim_frontend_v1/3d_contract_audit.json')
    cohort=read(WORK/'six_scene_status.json')
    actual=read(WORK/'six_scene_runtime/actual_baseline_measurements_v2.json')
    p=ROOT/'outputs/RESEARCH_REPORT.md'; t=p.read_text(encoding='utf-8')
    old='**持续研究最新进度：** MV3DIS已完成原生前端、三ScanNet构建及独立评价，三场等权AP40.47%，v19为36.70%；MaskClustering缓存适配六场构建和独立评价全部完成，服务退出0。 新三场Hypersim已通过输入校验并完成168帧CropFormer缓存。ESAM六场等权复合AP17.87%；v19新Hypersim因GPT中转连接失败仍无地图/AP，六场胜负与论文条件pending。详见27.26；正式v19、算法0/3及零新增训练保持。'
    new='**持续研究最新进度：** MV3DIS三ScanNet等权AP40.47%，v19为36.70%；其新Hypersim 168帧GroundingDINO+SAM2前端已exit 0，但官方3D需要ScanNet网格/超点，固定新场景无兼容几何输入，因此新域3D/AP仍缺失。MaskClustering缓存适配六场构建/独立评价全部完成；ESAM六场等权复合AP17.87%。v19新Hypersim仍无完整缓存、地图/AP，六场胜负与论文条件pending。详见27.27；正式v19、算法0/3及零新增训练保持。'
    if old in t:t=replace_once(t,old,new)
    body='''### 27.27 MV3DIS新Hypersim前端完成与原生3D输入边界（2026-10-16）

固定三个新Hypersim场景的官方GroundingDINO + SAM2.1-Hiera-L前端已真实处理全部168张预注册RGB并exit 0：ai_005_001 34帧、ai_008_005 67帧、ai_010_003 67帧。复用了前一阶段固定的原RGB，以文件字节和解码像素不变的符号链接满足原生`.jpg`扩展名；官方源文件、参数和权重未改，无API或训练。新预测缓存完整哈希见`mv3dis_hypersim_frontend_v1/service_status.json`与其frozen_spec。它只是2D前端完成，不包含Hypersim三维推理或AP。

随后对照官方原生3D输入链，核实`mv3dis_main.py`从`scans_dir/scans/<scene>/<scene>_vh_clean_2.ply`载入顶点，并要求同目录ScanNet格式`.segs.json`超点标签与同长度网格顶点数组。固定Hypersim工作空间只有RGB-D/位姿及此前独立构建的GT-free观测点域，没有兼容的官方网格/超点文件。三个观测域分别有4,356,441、3,700,561、5,274,892个1厘米观测点；原三ScanNet锚点则使用136,769–237,360个重建网格顶点及871–1,611个作者超点。两者几何表示与全局图规模明显不同。

本轮没有把采样点伪装成官方重建网格，也没有手造三角面或按体素合并来补`.segs.json`。那会创建一个新的3D表示/分割方法，不能作为原生MV3DIS论文方法的Hypersim实测。对应的GT-free原生契约审计保存在`v20_work/six_scene_runtime/mv3dis_hypersim_frontend_v1/3d_contract_audit.json`；确认没有足够输入之后停止此分支的3D/AP请求。此前官方3D原生实现和独立评价仅在三个ScanNet锚点完成，均值AP40.474244%，完整逐场值在27.26；不得把此均值扩写成六场MV3DIS成绩。

因此MV3DIS仍是六场比较中的部分基线：ScanNet三场有原生3D/AP，Hypersim三场只有前端缓存而无可比3D/AP，六场均值为null。Open3DIS、OpenYOLO3D等其他缺完整几何/权重/运行闭包的方法亦继续按缺失状态报告。用户六场v19 AP仍因GPT中转连接失败而pending；0050永久停止且没有重试。正式v19、论文门槛、0/3新增算法尝试和零训练保持不变。

'''
    marker='## 28. 保留数据、日志与直接可视化命令'
    if '### 27.27 ' in t:
        a=t.index('### 27.27 ');b=t.index(marker,a);t=t[:a]+body+t[b:]
    else:t=replace_once(t,marker,body+marker)
    p.write_text(t,encoding='utf-8')
    p=ROOT/'AGENTS.md';t=p.read_text(encoding='utf-8')
    t=t.replace('最后更新：2026-10-16。','最后更新：2026-10-16。',1)
    add=f'''### 15.35 2026-10-16 MV3DIS Hypersim前端终止边界

MV3DIS新Hypersim官方GroundingDINO+SAM2.1-Hiera-L前端已真实完成168帧并exit0；34/67/67，原RGB字节及解码像素不变，未调用API/训练。服务`v20_work/six_scene_runtime/mv3dis_hypersim_frontend_v1`状态`frontend_complete_3D_pending`。

之后的官方MV3DIS 3D主程序需要每场ScanNet路径格式的`*_vh_clean_2.ply`和`*.segs.json`超点，且标签长度与同一网格点序严格一致。固定新Hypersim工作空间无兼容网格/超点，只有RGB-D位姿及独立的GT-free观测域；原观察域4,356,441/3,700,561/5,274,892点，ScanNet原生锚点网格136,769–237,360点、作者超点871–1,611。拒绝伪造官方mesh/segs或将新手工体素图冒充原生3D AP，3场Hypersim MV3DIS AP保留为missing。审计`v20_work/six_scene_runtime/mv3dis_hypersim_frontend_v1/3d_contract_audit.json`；源码/输入/前端缓存哈希留存。此为输入表示闭包缺失，不是算法或成绩退步，不重复前端/不改冻结源。

更新状态账本时保持MV3DIS六场均值null，标注3个Hypersim前端已完成但无3D/AP；不能把ScanNet AP40.47%标为六场成绩。报告27.27，正式v19、ESAM/MV3DIS ScanNet既有AP及MaskClustering六场成绩不变；v19 GPT仍有原连接失败边界，0050永久停止、0063缺缓存不阻断离线工作，算法尝试0/3、训练0。
'''
    if '### 15.35 ' not in t:t=t.rstrip()+'\n\n'+add
    p.write_text(t,encoding='utf-8')
    p=ROOT/'outputs/README_PartAware-SG.md';t=p.read_text(encoding='utf-8')
    t=t.replace('Hypersim MV3DIS AP is pending; no complete six-scene ranking is claimed.',
        'The official GroundingDINO+SAM2 frontend is complete for all168 fixed new Hypersim RGBs. Native 3D/AP remains missing: the official MV3DIS 3D loader requires a ScanNet-style mesh and per-vertex .segs.json, while these fixed workspaces only contain RGB-D/pose and GT-free observed points. No synthetic mesh or voxel graph was substituted. MV3DIS therefore has only the three ScanNet AP results and no six-scene mean; no complete six-scene ranking is claimed.')
    t=t.replace('## Six-scene baseline measurements','''## Six-scene baseline measurements''')
    if 'MV3DIS Hypersim mesh/superpoint contract' not in t:
        t=t.replace('See `v20_work/six_scene_runtime/actual_baseline_measurements_v2.json` and report27.26.',
          'See `v20_work/six_scene_runtime/actual_baseline_measurements_v2.json`, the MV3DIS native 3D contract audit, and report27.27.')
    p.write_text(t,encoding='utf-8')
    print(json.dumps(dict(report_version='27.27',audit_sha256=sha(WORK/'six_scene_runtime/mv3dis_hypersim_frontend_v1/3d_contract_audit.json'),
        status_mv3dis=cohort['baselines'][[r['name'] for r in cohort['baselines']].index('MV3DIS')]['status'],
        frontend_state=actual['MV3DIS']['new_hypersim_frontend']['state']),ensure_ascii=False))
if __name__=='__main__':main()
