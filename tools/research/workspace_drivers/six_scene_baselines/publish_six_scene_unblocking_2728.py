"""Publish actual unblocking outcomes without promoting incomplete six-scene v19 statistics."""
import hashlib,json
from pathlib import Path
WORK=Path(__file__).resolve().parent;ROOT=WORK.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def triple(m):return '/'.join(f'{100*m[k]:.2f}' for k in ['AP25','AP50','AP'])+'%' if m else 'pending'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 progress=read(WORK/'six_scene_runtime/six_scene_unblocking_progress.json');actual=read(WORK/'six_scene_runtime/actual_baseline_measurements_v2.json');mv=actual['MV3DIS']
 counts={r['scene']:r['valid_raw_responses'] for r in progress['cache']}
 v19=actual['v19']['per_scene'];hyp=('ai_005_001','ai_008_005','ai_010_003')
 rows=[]
 for s in hyp:
  ours=triple(v19[s].get('metrics'))
  rows.append('| '+s+' | '+ours+' | '+triple(actual['ESAM']['per_scene'][s]['metrics'])+' | '+triple(mv['per_scene'][s]['metrics'])+' | '+triple(actual['MaskClustering']['per_scene'][s]['metrics'])+' |')
 text=f'''### 27.28 主动解除阻塞：冻结v19真实建图、MV3DIS六场适配与官方权重（2026-10-16）

用户要求解决pending后，继续处理具体根因，而不是把缺失标记当作终点。以下状态截至收据时间 `{progress['updated_at_utc']}`；真实进度汇总为 `v20_work/six_scene_runtime/six_scene_unblocking_progress.json`。正式默认仍v19，算法新增尝试0/3，训练0。

**原中转服务恢复与有限错误处理。** 同原账号/端点/模型/协议的无图像连通检查成功后，声明有界恢复，只请求缺失帧，原31个成功响应逐字节保留。ai_005_001的34/34共享GPT缓存已完整，冻结v19真实执行了本地SAM3、融合、图、几何发布及独立GT评价，全部exit0。该场302个可计GT，严格框AP25/AP50/平均AP为3.53/2.70/2.43%，预测26个；虽然高于该场ESAM与MV3DIS适配，绝对召回和AP仍低，不能宣布高识别率。

008新增请求遇到两种有实际原始收据的不同问题：先为`response.failed / upstream_http2_stream_error`（上游繁忙），只对这个明确错误有限退避，失败原字节归档；再为`response.incomplete / max_output_tokens`，4096输出token中3911为推理token。后者通过已有生产器的显式预算恢复接口，把失败/未请求帧的预算声明为16384；模型、账号、端点、协议、图像、提示词和所有成功响应不变，缓存保留实际请求指纹与预算变更来源。没有把这些运行错误变成算法尝试，也没有再次发送0050。

当前三个新Hypersim的有效原始响应分别为 {counts[hyp[0]]}/34、{counts[hyp[1]]}/67、{counts[hyp[2]]}/67；005地图/AP已完成，008/010由 `v19_verified_budget_recovery` 继续补缺，每场缓存完整即启动相同冻结v19子建图/独立评价。正在运行的监督器和源码不改、不重复启动。六场v19复合统计仍只在三场新域AP全部完成后计算，不用已经完成的四场重加权。

**MV3DIS缺网格已有实际解决方案。** 27.27记录的原生网格缺失确实存在，但把它当成永久停止条件过于保守。新适配从相同预注册RGB-D及位姿实际融合TSDF观测网格（4厘米体素、16厘米截断带），使用未改ScanNet官方几何分段器k=0.01/min20产生同顶点序超点，再运行未改MV3DIS核心。没有GT网格、GT实例或手造按对象归属的超点；输入是观测表面重建与插值，不是隐藏物体完整形状。原168帧GroundingDINO+SAM2前端直接复用，模型/API前端重跑0。

实现接口依据为[Open3D官方RGB-D融合文档](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html)与[ScanNet官方Segmentator](https://github.com/ScanNet/ScanNet/tree/master/Segmentator)。本轮只以已给定标定/位姿积分，没有用GT注册；文档中的示例参数或论文成绩没有填入本机AP。

真实准备过程先遇到Open3D输出float64 PLY与官方tinyply的float32目的类型不匹配；仅重新编码为与已冻结points.pts逐位相同的float32，三角索引不变，没有重建/前端重跑。随后005原始重建319万顶点、41,386超点在原生稠密图中估算需75.87GB，超过本机15.6GB WSL内存；资源守卫停止而不是OOM。对三场统一预声明50万三角面预算，以quadric简化观测网格，保留表面近似误差并重新运行作者几何分段，未改MV3DIS几何阈值。005最终307,172顶点/8,373超点，估算5.45GB；其顶点相对原观测网格的平均表面误差1.07毫米、95分位4.62毫米。三场同一策略，先冻结后推理，不按AP逐场挑预算。先前008/010全分辨率分支成绩仅是单列敏感性收据，不与统一分支混合。

三场统一适配实际构建和独立评价全部exit0。下表为各场严格框AP25/AP50/平均AP，>=阈值、.50–.95；MV3DIS/MaskClustering为预测掩码AABB，ESAM为作者学习框，来源差异继续披露。

| Hypersim场景 | 冻结v19 | ESAM | MV3DIS观测网格适配 | MaskClustering缓存适配 |
| --- | --- | --- | --- | --- |
{chr(10).join(rows)}
| Hypersim域均值 | {triple(actual['v19']['hypersim_mean'])} | {triple(actual['ESAM']['hypersim_mean'])} | {triple(mv['hypersim_mean'])} | {triple(actual['MaskClustering']['hypersim_mean'])} |
| 六场用户复合均值 | {triple(actual['v19']['six_scene_composite'])} | {triple(actual['ESAM']['six_scene_composite'])} | {triple(mv['six_scene_composite'])} | {triple(actual['MaskClustering']['six_scene_composite'])} |

MV3DIS六场复合平均AP21.320569%，由原三ScanNet均值40.474244%和本次Hypersim统一适配均值2.166895%等权组成；AP25/AP50复合为43.231795/31.364426%。这是明确披露跨域网格准备与资源适配的本机对照，不是完整官方论文协议复现。原ScanNet/AP记录不重跑，旧失败/历史结果保留。当前不能与缺两场新Hypersim AP的v19宣布六场胜负。

**OpenYOLO3D权重缺口也已解除。** 按作者脚本的公开发布完成1,850,040,608字节ZIP下载，SHA256 `8c129b4d94f36ef5a256594d0cf4135c263adec83f07db3b6fb3cc5c55c1036a`。只提取官方检查点：`scannet200_val.ckpt` SHA256 `5009ad1085f30a383ffbabb18370b6371ba87b97b83b33c4e3a00881a0de0404`，YOLO-World权重 SHA256 `14996a36e4e0c2ee6d1cf40bdff6081d1a7012d96d527e58d8f07bc46f5d1921`。下载不等于AP；在全新隔离环境实际构建稀疏CUDA/FPS依赖，未混装生产或ESAM环境。CUDA13已暴露Thrust废弃类型与NVTX冲突，兼容修复只针对类型声明、profiling命名和显式头文件，原始失败/源码前后哈希保留；构建/严格加载/前向未全部通过前不填OpenYOLO3D成绩。

下一步继续正在运行的008/010缓存—冻结建图—独立评价链，以及独立OpenYOLO3D运行闭包。无需再问已授权的本地执行和原中转恢复。对无新因果证据、预算用尽、拒绝/鉴权/账户额度故障仍停止对应请求；成功缓存不重复。只在完整六场比较后决定条件论文或最多三次实质改进，不提前写论文、不自动训练。

'''
 p=ROOT/'outputs/RESEARCH_REPORT.md';t=p.read_text(encoding='utf-8');a=t.index('**持续研究最新进度：**');b=t.index('\n\n',a)
 t=t[:a]+f'**持续研究最新进度：** 用户要求主动解决pending后，原中转实际请求已恢复，005共享缓存34/34、冻结v19实际云图及独立评价exit0，严格框平均AP2.43%。008/010缓存及建图链继续运行。MV3DIS通过同一RGB-D重建观测网格和官方超点适配，三场Hypersim真实3D/AP全部exit0，六场复合AP21.32%；OpenYOLO3D官方两份检查点已取得，隔离CUDA兼容构建继续。详见27.28；正式v19、算法0/3和零训练保持，v19六场均值待余下两场AP完成。'+t[b:]
 marker='## 28. 保留数据、日志与直接可视化命令'
 if '### 27.28 ' in t:
  a=t.index('### 27.28 ');b=t.index(marker,a);t=t[:a]+text+t[b:]
 else:t=t.replace(marker,text+marker,1)
 p.write_text(t,encoding='utf-8')
 p=ROOT/'AGENTS.md';t=p.read_text(encoding='utf-8')
 t=t.replace('当前三场没有完整共享GPT缓存/地图/AP。','005共享GPT缓存34/34及冻结v19地图/AP已真实完成；008/010正在补缺和排队构建。',1)
 add=f'''### 15.36 2026-10-16 直接执行解除pending

用户直接要求“pending你倒是解决啊”后，不再把27.27网格缺失当永久终点。运行/收据总入口`v20_work/six_scene_runtime/six_scene_unblocking_progress.json`，刷新入口`refresh_six_scene_active_progress.py`。正式v19和构建指纹不变，零训练、新算法0/3。

v19: 原端点无图像model-list及实际缺帧响应恢复，005已34/34并真实完成冻结SAM3→融合→云图→独立GT评价。原302GT严格框AP25/AP50/AP=3.53/2.70/2.43%，26预测，构建/评价exit0；路径`research_six_scene/v19/hypersim/ai_005_001`，收据`v19_upstream_transient_recovery/ai_005_001/construction_status.json`，原31成功字节不变。008先发生有明确response.failed错误码的upstream_http2_stream_error，有限退避后恢复；后在cam_00_0072发生4096输出token截断，其中3911推理token，原字节封存。使用原生产器显式budget recovery到16384，只重试已证实预算失败帧及未来缺帧，模型/端点/账号/协议/提示不变，缓存记实际/基准指纹，成功帧不重发。最新有效响应{counts[hyp[0]]}/34、{counts[hyp[1]]}/67、{counts[hyp[2]]}/67。唯一活跃主缓存/新建图监督器`v19_verified_budget_recovery`；008/010缓存齐即子建图，不重复005。相关`v19_transport_causal_recovery`、`v19_remaining_cache_recovery`是已停失败历史；`v19_upstream_transient_recovery`005worker完成，不盲重启。读实际PID/退出收据，别因旧failure重跑。

MV3DIS三场Hypersim统一观测网格适配已全部exit0：005 0.00946/0/0%，008 17.41108/13.83918/6.31017%，010 7.05128/1.11111/0.19052%，域均值8.157273/4.983429/2.166895%。复用原ScanNet后六场复合43.231795/31.364426/21.320569%。输入适配明确：固定RGB-D TSDF4cm/截断16cm，官方ScanNet segmentator.01/min20，统一50万三角面预算，未改原MV3DIS核心或其阈值；不称官方完整复现。真实源码`run_mv3dis_hypersim_measured_mesh.py`、`recover_mv3dis_mesh_scalar_contract.py`、`run_mv3dis_hypersim_mesh_budget.py`，终态`mv3dis_hypersim_uniform_mesh_budget`，已完成不得重跑。旧float64/float32 PLY失败与005原41,386超点/75.87GB资源守卫保留；只重编码/简化已成网格，不重跑前端/TSDF，三场同预算不逐场挑策略；先前原分辨率008/010单列敏感性，不能混入统一均值。GT不进建图，数据来自观测表面，不生成隐藏GT几何。

OpenYOLO3D官方发布ZIP已完成(1.85GB，SHA8c129b4d)，已提取原scannet200_val.ckpt和YOLO-World，SHA5009ad10/14996a36，完整收据`openyolo_checkpoint_extraction_recovery/receipt.json`；不再写缺权重。新隔离环境`/home/lewisliu/baselines/openyolo3d_runtime_v1/env`构建CUDA13稀疏依赖，当前源级兼容恢复`openyolo_thrust_policy_recovery`，先读真实status/log/exit，不重复。失败`openyolo_isolated_runtime_v1`和`openyolo_cuda13_header_recovery`均原字节保留；兼容只改Thrust traits/NVTX profiling/header，不改算子数学；严格加载/前向/AP还没通过，禁止凭下载宣称成绩，不动生产/原ESAM环境。

报告27.28。当前v19六场AP未齐，不用四场mean替代、不提前写条件论文；继续真实运行与剩余基线，不停在报告上。用户已明确授权本轮因果恢复；仅对明确暂态错误和预算不足有界处理，账户拒绝/额度、其他错误或预算耗尽则停止，不换账号/接口/模型。0050永久停止任何发送或重试，0063缺失不阻断。
'''
 if '### 15.36 ' in t:t=t[:t.index('### 15.36 ')].rstrip()+'\n\n'+add
 else:t=t.rstrip()+'\n\n'+add
 p.write_text(t,encoding='utf-8')
 p=ROOT/'outputs/README_PartAware-SG.md';t=p.read_text(encoding='utf-8')
 if '## Active resolution of six-scene blockers' in t:t=t[:t.index('## Active resolution of six-scene blockers')].rstrip()
 t+='''\n\n## Active resolution of six-scene blockers

The relay resumed real missing-frame responses after the user's explicit request
to resolve pending work. Frozen v19 finished the34-frame ai_005_001 map and
independent strict-box evaluation: AP25/AP50/AP3.53%/2.70%/2.43% (302eligibleGT).
The original31 successful responses remain unchanged. Remaining scene caches
use bounded, cause-specific recovery: explicit upstream-overload errors and
verified4096-token exhaustion; the existing producer records16384-token overrides.
Successful frames are never resent. Remaining maps/evaluations dispatch from
complete caches; the six-scene v19 composite is withheld until all scenes finish.

The missing MV3DIS geometry contract has been resolved by a disclosed input
adapter: measured RGB-D TSDF surfaces, official geometric ScanNet superpoints,
and one500k-triangle resource budget for all three Hypersim scenes. Unmodified
native core predictions and fixed independent evaluations all completed.
The Hypersim mean AP is2.166895%; combined with the original ScanNet results,
the user-defined six-scene mean AP is21.320569%. This is an adapted-domain
comparison with measured-mask boxes, not the official paper benchmark protocol.
The old full-resolution sensitivity scores are retained separately.

Both author-released OpenYOLO3D checkpoints are now acquired and hashed.
Sparse CUDA13 dependency compatibility is being built in an isolated environment;
checkpoint download is not recorded as inference or AP. No training was started.
Current progress/receipts are in v20_work/six_scene_runtime/six_scene_unblocking_progress.json
and report27.28. Formal v19 and the0/3 algorithm-attempt counter remain.
'''
 p.write_text(t,encoding='utf-8')
 print(json.dumps(dict(report='27.28',agents='15.36',source_sha256=sha(ROOT/'outputs/RESEARCH_REPORT.md'),counts=counts)))
if __name__=='__main__':main()
