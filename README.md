# RealSG

面向普通设备与有限标注预算，研究**新的低质量RGB-D采集修复算法**，并建立可特化的静态多粒度Scene Graph数据资源。修复方法是核心方法贡献；自动构图和数据资源是连接目标。直接运行COLMAP不是新算法，分割AP不是当前主线。

开发基础是核验过的PartAware-v19（`dd8c09fae97539ea9f19efe4e522b8baaaa907d2`）。活动路径 `/home/lewisliu/RealSG`；原PartAware-SG路径为同一工程的软链接。没有把旧RealSG-v1分割训练/基线算法合并回来。

[正式研究报告](RESEARCH_LOG.html)先给有效数学原理，再定义目标、误差分离修复算法、构图主干和数据生产验收。**新修复算法目前是数学设计，尚未实现或验证真实采集收益。** 当前能运行的是继承的构图流程，已有三场真实3RScan图/点云与原版可视化，未运行新的训练、付费API或全量生产。

## 当前入口

```bash
cd /home/lewisliu/RealSG
export PYTHONPATH=/home/lewisliu/RealSG/scannet/script
./run_realsg.sh --help
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python scannet/script/run_pipeline.py --help
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python scannet/script/run_realsg_parts.py --help
```

默认注册表直接使用有效v19阶段，不需要旧 `PARTAWARE_COMPARISON_PROFILE`。`realsg`是自有包名；历史输出目录与原生 `partaware_*` JSON来源字段保留兼容。环境及模型说明见 [docs/REALSG_SETUP.md](docs/REALSG_SETUP.md)。未经授权不调用付费API；现有识图缓存复用不代表首次运行免费。

## 可检查的现有结果

3RScan：20c993bb-698f-29c5-8569-0db38352364f（25对象/299边）、751a5598-fe61-2c3b-8cf2-1c23632af9b4（57/346）、634d11cd-6833-255d-8c5c-2b0cf661494a（74/1207）。输出在 `/home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/<UUID>`，截图在 `docs/figures/3rscan_v19`。它们是不同reference，不是重扫。图格式通过不等于语义/几何完全正确；局部物体、粒度混淆和过密关系见报告。

```bash
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET \
XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true \
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python \
/home/lewisliu/RealSG/script/visualize_map.py \
--map_ply_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/20c993bb-698f-29c5-8569-0db38352364f/instance_cloud_cleaned.ply \
--topology_map_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/20c993bb-698f-29c5-8569-0db38352364f/topology_map.json \
--show_bboxes --show_edges --node_radius 0.02
```

该原版viewer入口此前实际运行成功；本次迁移再次通过原生Python读取与点/框/关系核查，三份图SHA不变。C++读取器本次未重测。现有三场不足以证明完整多粒度数据集或新采集修复能力。

## 原始手机RGB-D新增小样本

ARKitScenes RAW `47333462`（visit `467138`，Training）已用24帧真实消费级RGB-D完成整个流程，生成47对象/27确认部件/467空间边。原生Python/C++读取及原版viewer截图通过，数据在 `/home/lewisliu/datasets/scannet-sg-processed/realsg_mobile/arkitscenes/47333462`。

首次识图使用已有本地RAM++并保留来源哈希，不调用付费API，不冒充GPT分类；部件SAM-H因8GB显存不足转CPU，模型和权重不变。结果仍有海报误类、blue/room非实体节点、潜在重复和过密next-to边，**仅工程可行性通过，语义质量未验收；新修复算法未运行，严重位姿漂移未证实**。数据接入、可复制命令及图像见[正式报告](RESEARCH_LOG.html)。

## 只读核查

```bash
cd /home/lewisliu/RealSG
export PYTHONPATH=/home/lewisliu/RealSG/scannet/script
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python -m unittest discover -s scannet/script/tests_realsg -v
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python tools/check_repair_math.py
```

178项组件与手机输入检查通过；数学脚本仅检查合成可手算问题，不构成真实算法或性能成果。图检查用 `scannet/script/validate_pipeline.py --processed-scene <绝对路径> --output <独立核查JSON>`；只读已有图，不启动模型或对照构图。

先小批量核验修复和构图，再冻结流程、自动批量、独立人工抽样。动态与室外暂缓；3%/5%只是预算，需要预先定义容差与统计区间。上游ScanNet-SG、VLPart、OP3DSG及基础模型署名和许可保留。
