"""Update current report from actual measurements, retaining historical sections."""
import hashlib
import json
from pathlib import Path

ROOT=Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin')
WORK=ROOT/'v20_work'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def triple(m): return '/'.join(f'{100*m[k]:.2f}' for k in ['AP25','AP50','AP'])+'%' if m else 'pending'
def native(m): return {n:m[k] for n,k in zip(['AP25','AP50','AP'],['all_ap_25%','all_ap_50%','all_ap'])}
def replace_once(text,old,new):
    assert text.count(old)==1,old[:100]
    return text.replace(old,new)
def main():
    actual=read(WORK/'six_scene_runtime/actual_baseline_measurements_v2.json')
    status=read(WORK/'six_scene_status.json')
    cdis=read(WORK/'six_scene_runtime/cdis_sparse_cropformer/service_status.json')
    v19={r['scene']:native(r['metrics']) for r in status['v19']['per_scene']}
    cd={r['scene']:native(r['metrics']) for r in cdis['scenes']}
    mc=actual['MaskClustering']; mv=actual['MV3DIS']; es=actual['ESAM']
    complete=mc['six_scene_composite'] is not None
    mc_summary=('六场构建和独立评价全部完成，服务退出0。' if complete else '四场已完成，两个失败场景正由有界恢复服务运行；六场均值仍为pending。')
    rows=[]
    for scene in actual['fixed_cohort'][:3]:
        rows.append('| '+scene+' | '+' | '.join([triple(v19[scene]),triple(es['per_scene'][scene]['metrics']),triple(mv['per_scene'][scene]['metrics']),triple(cd[scene]),triple(mc['per_scene'][scene].get('metrics'))])+' |')
    means='| 三场等权均值 | '+' | '.join([triple(native(status['v19']['three_scannet_arithmetic_mean'])),triple(es['scannet_mean']),triple(mv['scannet_mean']),triple({k:sum(m[k] for m in cd.values())/3 for k in ['AP25','AP50','AP']}),triple(mc['scannet_mean'])])+' |'
    hyper_rows=[]
    for scene in actual['fixed_cohort'][3:]:
        hyper_rows.append('| '+scene+' | pending | '+triple(es['per_scene'][scene]['metrics'])+' | '+triple(mc['per_scene'][scene].get('metrics'))+' |')
    hyper_rows.append('| 三场域内均值 | pending | '+triple(es['hypersim_mean'])+' | '+triple(mc['hypersim_mean'])+' |')
    composite='| 六场用户复合均值 | pending | '+triple(es['six_scene_composite'])+' | '+triple(mc['six_scene_composite'])+' |'
    body=f'''### 27.26 MV3DIS真实成绩、MaskClustering与六场证据账本（2026-10-16）

本节更新27.25的运行状态，以下均来自本机实际预测及独立评价。正式默认仍为v19，新增算法尝试仍为0/3，没有训练。新三场Hypersim输入34/67/67帧已实际通过统一数值校验，168帧CropFormer v2缓存已全部完成；旧399帧和原五场ESAM没有重跑。模型前端完成与完整建图/AP分开记录。

**ScanNet固定三锚点。** 下表是逐场AP25/AP50/平均AP，点掩码阈值.50–.90；均值为三场等权，不是原来的pooled AP。

| 场景 | 冻结v19 | 官方权重ESAM | MV3DIS原生推理 | CDIS稀疏适配 | MaskClustering缓存适配 |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}
{means}

MV3DIS在固定125帧上已完成官方GroundingDINO+SAM2.1-Hiera-L前端、原生3D构建及独立评价，三个场景构建/评价和总服务均exit0；输出实例65/81/34。原生导出使用常数1.0置信分数，评价保留全部原生RLE，不增加掩码筛选/NMS。其三场均值AP40.47%，高于冻结v19的36.70%，差3.77个百分点；0011低于v19，0015/0019高于v19，不能只保留有利场景。该结果尚无新Hypersim成绩，不能据此判定六场胜负。

MV3DIS固定源码commit `3f1b7023c45c6d08dedbf9db3201e2f0620378c0`及原processed.txt字节均未修改。两个历史失败分别是六位帧键与原生整数读取键不一致，以及CLI在成功前写入processed.txt导致旧失败标记抑制执行；旧收据保留。合法恢复只重键缓存并验证所有mask/conf/score值不变，以及每场用新的隔离cwd执行未改动CLI，未重跑125帧前端。键适配旧收据中“CropFormer”的来源文字不准确，实际前端为GroundingDINO+SAM2，已由新声明纠正，不改写历史失败文件。

继续推进MV3DIS新Hypersim原生前端：`mv3dis_hypersim_frontend_v1`为固定168张原RGB执行相同GroundingDINO+SAM2.1-L，无图像API、无训练，等待共享GPU锁后运行。原PNG只创建原生加载器所需后缀的符号链接，文件字节及解码像素完全一致，不重压缩或选图。该服务仅前端，不填3D/AP；Hypersim观测点域的原生无监督几何分段适配仍需完成，不能把前端完成说成六场基线完成。

**Hypersim严格框。** 三场沿用各自官方可观测GT及原协议：strict=False、>=阈值、平均.50–.95。旧厨房109/104数量不套用到新场景。MaskClustering使用预测实测掩码的轴对齐边界框；ESAM主列使用其原生学习框，两者来源不同须披露，类无关几何AP不证明名称或拒识。

| 场景 | 冻结v19 | 官方权重ESAM | MaskClustering缓存适配 |
| --- | --- | --- | --- |
{chr(10).join(hyper_rows)}
{composite}

六场复合是用户指定每场1/6的算术统计，ScanNet点掩码.50–.90与Hypersim严格框.50–.95不同，不称单一官方基准。ESAM从未舍入逐场收据重算的六场AP为17.867636%，先前17.8698%由四舍五入的ScanNet均值形成，本节以原值修正，不重新评价。

**MaskClustering范围及恢复。** {mc_summary} 实际执行的是未修改官方图构建/聚类/后处理，加已有签名fullshape-v2 CropFormer缓存；不是作者旧特定检查点的完整论文复现。保留作者score>=0.5、原像素面积>=400及几何阈值，当前预选稀疏帧统一step1。ScanNet几何是原无标签网格，Hypersim是RGB-D构成的1厘米观测点域，没有读取GT构建，也没有生成隐藏表面。

官方PyTorch3D BallQuery原CUDA源已实际编译，8组CPU/CUDA索引、次序、填充值完全一致，距离最大误差1.49e-8；没有声称反向或训练通过。首轮两个Hypersim失败为float深度反投影点数与作者depth<20有效像素数不一致。全293帧GT-free审计实际确认：005的34帧、010的57帧失配；三个ScanNet及008全部深度数组经统一门控逐位不变。恢复只在数据适配器将作者原有效域外像素置零后交给原反投影，20米阈值未调，原输入文件和官方源码未改；四场完成结果及哈希直接复用。原失败日志/退出码保留。

**决定与下一步。** v19的新Hypersim共享GPT缓存仍仅005约31/34，另两场首请求连接失败；成功字节保留，不重发、不切模型/端点/账号/缓存根，尚无完整新场景v19地图/AP。六场v19均值、强基线完整胜负和论文条件均pending。目前不能宣称v19具有明显优势，不能开始条件论文。其他已讨论基线仍按完整权重/输入/运行闭包推进；无闭包项目明确缺失，不用论文数字填本机列。ESAM++缺完整兼容在线权重，Stream3D公开源无Python推理，Open3DIS/OpenYOLO3D尚缺完整可运行权重闭包；MV3DIS新Hypersim需要原生几何分段输入适配。所有新训练仍未启动，算法三次限额未消耗。

真实逐场数值、缓存/输入/源码/权重/预测/分数证明位于 `v20_work/six_scene_runtime/actual_baseline_measurements_v2.json` 及其引用的原始收据。MV3DIS为 `mv3dis_native_cli_v3`，MaskClustering为 `maskclustering_native_graph_v1` 与 `maskclustering_depth_recovery_v2`；原生BallQuery构建为 `maskclustering_ballquery_ninja_recovery/build_receipt.json`。永久停止0050，0063缺失不阻断本地离线基线。未做开放命名、未见类拒识与关系语义同口径测试，不据未在Hypersim微调声称这些能力。

'''
    report=ROOT/'outputs/RESEARCH_REPORT.md'
    text=report.read_text(encoding='utf-8')
    text=text.replace('更新：2026-10-14。仅保留各版本最终结果。','更新：2026-10-16。仅保留各版本最终结果。',1)
    old='当前研究候选的保留规则是固定同口径场景均值中的AP25、AP50、平均AP三项均高于冻结v19，逐场结果和退步仍完整报告；此门槛只允许保留研究候选，不自动切换正式默认。'
    new='用户最新研究候选保留规则为固定三个ScanNet加三个新Hypersim共六场等权平均AP高于冻结v19；AP25/AP50逐场和分域报告但非必须上涨门槛。两域点掩码/框协议及阈值端点不同，六场为用户复合统计；缺场则pending，不能用pooled或可用子集代替，不自动切换正式默认。'
    if old in text: text=replace_once(text,old,new)
    begin=text.index('**持续研究最新进度：**'); end=text.index('\n\n',begin)
    text=text[:begin]+f'**持续研究最新进度：** MV3DIS已完成原生前端、三ScanNet构建及独立评价，三场等权AP40.47%，v19为36.70%；MaskClustering缓存适配{mc_summary} 新三场Hypersim已通过输入校验并完成168帧CropFormer缓存。ESAM六场等权复合AP17.87%；v19新Hypersim因GPT中转连接失败仍无地图/AP，六场胜负与论文条件pending。详见27.26；正式v19、算法0/3及零新增训练保持。'+text[end:]
    if '### 27.26 ' in text:
        a=text.index('### 27.26 '); b=text.index('## 28.',a)
        text=text[:a]+body+text[b:]
    else: text=replace_once(text,'## 28. 保留数据、日志与直接可视化命令',body+'## 28. 保留数据、日志与直接可视化命令')
    report.write_text(text,encoding='utf-8')
    agents=ROOT/'AGENTS.md'; text=agents.read_text(encoding='utf-8')
    text=text.replace('最后更新：2026-10-15。','最后更新：2026-10-16。',1)
    text=text.replace('三场新Hypersim已下载34/67/67固定帧；005旧旋转校验失败，验证专用恢复尚未在真实输入执行。','三场新Hypersim34/67/67固定帧已通过实际统一数值校验，原始输入字节不变。')
    agent_body=f'''### 15.34 2026-10-16 MV3DIS实测与MaskClustering六场适配

最新收据 `v20_work/six_scene_runtime/actual_baseline_measurements_v2.json`；报告27.26。MV3DIS官方GroundingDINO+SAM2.1-Hiera-L前端和原生3D三个锚点均完成exit0，AP25/AP50/AP：0011 79.52/59.38/34.46%，0015 80.77/62.01/44.00%，0019 74.63/51.85/42.97%，等权78.31/57.75/40.47%；v19等权72.78/56.29/36.70%，MV3DIS平均高3.77pp。全部原生RLE/常数1.0分数保留，无NMS新增。旧帧键和提前processed.txt失败已修复并保留字节；新v3隔离cwd，不再重跑旧失败，不再重跑125前端。键适配收据中CropFormer文字是旧来源笔误，实际GroundingDINO+SAM2，新声明纠正，不篡改旧收据。MV3DIS新Hypersim尚无3D/AP。

MaskClustering：{mc_summary} 三ScanNet等权{triple(mc['scannet_mean'])}；Hypersim域{triple(mc['hypersim_mean'])}；六场复合{triple(mc['six_scene_composite'])}。它是未改官方图/聚类/后处理+已有签名CropFormer v2缓存的适配，不是作者旧检查点完整复现；原score>=.5、面积>=400和几何阈值保持，预选帧step1。原生CUDA BallQuery已编译并8例参考验证，非近邻替代。首轮005/010两场depth像素/float反投影数不一致；全293帧审计证明原深度<20域不一致为根因。新统一门控恢复服务 `maskclustering_depth_recovery_v2`，三个ScanNet及008数组逐位不变，复用四场完整成绩，不重复。先读其真实PID/log/.exit/status，不改冻结运行源，不重启已完成。新代码 `audit_maskclustering_depth.py` 与 `recover_maskclustering_depth.py`，旧失败服务保留。

ESAM从未舍入原值重算六场复合50.979584/31.100585/17.867636%，历史四舍五入17.8698更正为原值统计，不重跑评价。WSL/GPU访问已恢复，旧权限阻塞是历史状态。新Hypersim168 CropFormer缓存、输入校验均已完成，不重跑；v19 GPT约31/34、0/67、0/67，connection failure仍阻塞，未重发或换路，未形成三场完整地图/AP。六场v19及论文pending、正式v19、0/3新算法尝试、16方法族、零训练保持。其余基线缺完整运行闭包如实列，不用下载/随机前向/论文数冒称完成。0050永久停，0063缺失不阻断；不push、不触碰OP3DSG/GSA/frontend README脏项。

MV3DIS新Hypersim本地原生前端服务 `mv3dis_hypersim_frontend_v1`已声明并启动，固定168RGB/官方权重/原ScanNet200文本，等共享GPU锁，不重复。只代表前端运行，不代表3D/AP；下一步需GT-free原生几何分段输入适配，不能以前端冒称六场完成。原125ScanNet前端不会重跑。
'''
    if '### 15.34 ' in text: text=text[:text.index('### 15.34 ')].rstrip()+'\n\n'+agent_body
    else: text=text.rstrip()+'\n\n'+agent_body
    agents.write_text(text,encoding='utf-8')
    readme=ROOT/'outputs/README_PartAware-SG.md'; text=readme.read_text(encoding='utf-8')
    starts=['The new Hypersim inputs are downloaded with 34/67/67 frozen frames.','The 34/67/67 fixed new Hypersim inputs passed the actual uniform numerical']
    a=next(text.index(s) for s in starts if s in text); b=text.index('\n\nAll discussed strong baselines',a)
    text=text[:a]+'''The 34/67/67 fixed new Hypersim inputs passed the actual uniform numerical
validation with all original bytes preserved. The 168 fullshape-v2 CropFormer
cache frames completed. Frozen v19 GPT provenance/maps/AP remain incomplete
after a relay SQL timeout and subsequent connection failures; 31 successful
responses are retained without resending. New Hypersim v19 AP remains missing.
Old kitchen109/104 GT counts do not apply to the new scenes.'''+text[b:]
    starts=['The existing hourly eviscene automation has been updated.','The existing eviscene heartbeat continues local baselines.']
    a=next(text.index(s) for s in starts if s in text); b=text.index('\n\n## Autonomous research cycle',a)
    text=text[:a]+'''The existing eviscene heartbeat continues local baselines. WSL and GPU access
are restored; old access failures remain historical receipts. See the actual
measurements below and report27.26. No training or new algorithm attempts
have started; the three-attempt counter remains0/3.'''+text[b:]
    a=text.index('## Six-scene baseline measurements')
    text=text[:a]+f'''## Six-scene baseline measurements

MV3DIS completed its official GroundingDINO+SAM2.1-Hiera-L frontend and native
3D pipeline on the fixed125 ScanNet frames, then independent evaluation.
Per-scene AP:34.46%,44.00%,42.97%; equal-scene mean40.47% versus frozen v19
36.70%. Source and native markers remain unchanged. Signed key-only adaptation
and fresh CLI cwd resolved the two preserved earlier bookkeeping failures.
Hypersim MV3DIS AP is pending; no complete six-scene ranking is claimed.
The local official frontend service for the168 fixed new Hypersim RGBs is
declared and waits for the shared GPU lock; this is only frontend work, with
native geometry-segmentation input adaptation and3D/AP still pending.

MaskClustering executes the unmodified official graph/postprocessing and native
CUDA BallQuery with existing signed fullshape-v2 CropFormer caches; this is an
explicit frontend/sparse-input adaptation, not full official paper reproduction.
ScanNet mean AP25/AP50/AP is{triple(mc['scannet_mean'])}; Hypersim mean is
{triple(mc['hypersim_mean'])}; six-scene composite is{triple(mc['six_scene_composite'])}.
State:{mc['state']}. Two Hypersim float-depth projection failures have a
GT-free diagnosed uniform native20m-domain repair; four identical completed
scenes are reused, original failed receipts retained.

Official frozen ESAM completed all six scenes: ScanNet mean AP35.2163%,
new Hypersim strict-box mean0.5190%, six-scene user composite17.8676%.
CDIS native default gave zero detections on the sparse anchors; its registered
sparse-input/CropFormer sensitivity gave ScanNet mean AP28.65%.
Domain protocols remain distinct, and these adaptations and failure boundaries
are reported. Frozen v19 still lacks new Hypersim maps/AP because its GPT relay
failed; six-scene v19 advantage and paper condition remain pending.
See `v20_work/six_scene_runtime/actual_baseline_measurements_v2.json` and report27.26.
'''
    readme.write_text(text,encoding='utf-8')
    print(json.dumps(dict(report='27.26',agents='15.34',MaskClustering_complete=complete,source_sha256=sha(report)),ensure_ascii=False))

if __name__=='__main__': main()
