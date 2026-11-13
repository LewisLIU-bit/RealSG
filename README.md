# RealSG

把带标定和位姿的RGB-D扫描构建为实测对象点云与ScanNet-SG原生成品。当前主链为SAM2 AMG无类别掩码、MV3DIS分割、DINOv3可见owner掩码池化、GPT逐对象命名/描述、名称归约与ScanNet-SG导出。首轮GPT场景识图和GroundingDINO具名mask融合已移出主流程。位姿修复、物理层级和跨扫描身份仍是后续研究。

## 一条建图命令

在Ubuntu-D运行，输入原始扫描目录，输出必须是新目录：

```bash
/home/lewisliu/RealSG/run_realsg.sh --input /absolute/path/to/scan --output /absolute/path/to/new_product
```

默认每3帧取1帧，留出12帧不参与生成，source体素1cm。可用`--stride`、`--holdout-count`调整采帧。支持的目录和标定见[使用与环境](docs/REALSG_SETUP.md)。无需手写manifest、policy或额外Python。

逐对象GPT区域识别、名称校准、DINOv3视觉向量和文本向量导出均在主流程里。配置使用项目已有`.gpt-vision.local.json`；新扫描会产生GPT调用费用。模型成功弃权与请求失败分别记录，失败不能被包装成成功成品。

## 单扫描建图与跨扫描匹配

两条流程分开维护。单扫描入口只构建一个扫描的点云和 `topology_map.json`，不会运行或导入匹配算法。跨扫描代码集中在 `scannet/script/matching/`，读取已完成的单扫描成品和共享 `ScanBundle` 契约，独立输出匹配证据或候选；它不回写单扫描点云或拓扑图。当前匹配脚本属于研究/诊断工具，候选不代表已确认身份。

- `scannet/script/matching/tools/run_static_alignment.py`：静态扫描对的几何/特征基线。
- `scannet/script/matching/tools/run_multiscan_evidence.py`：多扫描视角证据调度。
- `scannet/script/matching/tools/associate_scan_objects.py`、`associate_multiscan_objects.py`：根据已冻结证据生成关联候选。
- `scannet/script/matching/tools/patch_evidence.py`：提取/核验局部视觉证据并计算扫描对证据。
- `matching/` 下的其余模块：特征适配、视图预算、部分指派和候选聚合。
- 共享接口留在 `realsg/graph_contract.py` 与 `realsg/scan_bundle.py`；单扫导出负责提供可读的图和扫描包，匹配侧只消费它们。

## 成品与查看

`OUTPUT/`顶层只包含自然色`source_rgb.ply`、当前粒度实例ID色`instance_cloud.ply`、对应`topology_map.json`、`visualization_config.json`、`VISUALIZE.md`、`product.json`及一个`construction/`。RGB点云在建图中自动生成。`construction/`只收本场景实际消费的build帧、source、GPT缓存与回答、掩码、分割归属/trace、目标请求图与回答、语义/特征及必要参数。执行代码仅记录路径和哈希，不打包代码、运行环境、模型权重或密钥。`run_scene.py`是现有算法模块的统一调度入口；用户只运行上面一条命令，不需要额外写或下载代码。

```bash
RESULT=/absolute/path/to/product
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true /home/lewisliu/miniconda3/envs/scannet-sg/bin/python /home/lewisliu/RealSG/script/visualize_map.py --map_ply_path "$RESULT/instance_cloud.ply" --topology_map_path "$RESULT/topology_map.json" --show_bboxes --show_rgb
```

`--show_rgb`增加左RGB联动栏；只有显式加`--enable_picking`才走picking路线。

## 当前结果与代码

A3新环境扫描0988ea78工程完成：131构建帧、784211点、48区域、47预测名、26内部严格支持名；用户认为本场景质量不足、墙面过多，不作为质量通过证据。精简成品位于`/home/lewisliu/datasets/realsg-products/3rscan_0988ea78/0988ea78-eb32-2e61-80ee-e4a44170bce9/`。当前只有一个几何粒度，predicted/reliable不是两种粒度；墙面包含策略与未来对象/部件层级分别设计。多扫将按environment/scan相同目录组织，真实匹配完成才增加场景根匹配文件。本轮整理既有成品，不换数据或重跑模型。

- `scannet/script/run_scene.py`：唯一建图CLI；内部阶段`realsg/stages/`，配置`realsg/config/`。
- `script/visualize_map.py`：原生可视化。
- `codex/data/`：数据集专用工具；`tools/`：封存、数学检查与通用展示。
- [主建议报告](SCENE_GRAPH_IMPROVEMENT_PROPOSAL.html)：目标、数学、接口、实验顺序与论文来源；[结论索引](docs/RESEARCH_CLAIM_INDEX.md)定位有效结果。

旧版本脚本与零散报告已从工作目录移至`/home/lewisliu/datasets/research_records/repository_cleanup_20261108/retired`。原始数据和冻结成品不改写。
