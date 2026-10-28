# PartAware-v19

面向设备与标注资源有限实验室，研究无需目标数据集参数训练的静态多粒度Scene Graph自动构建与数据发布。主贡献为新增可用数据资源及构建流程；位姿修复按需辅助。人工主要用于开发核验及冻结后的独立抽样，不默认逐场手工构图。v19是唯一开发起点，暂停RealSG分割基线和训练路线。

正式研究报告：[RESEARCH_LOG.html](RESEARCH_LOG.html)。数学、真实三场截图、逐对象问题、完整命令均在同一报告。源码依据`dd8c09fae97539ea9f19efe4e522b8baaaa907d2`；生产模块未换模型。原始ScanNet-SG及模型来源声明保留。

## 真实完成的3RScan结果

20c993bb-698f-29c5-8569-0db38352364f（25节点/299边）、751a5598-fe61-2c3b-8cf2-1c23632af9b4（57/346）、634d11cd-6833-255d-8c5c-2b0cf661494a（74/1207），均已实际从原始RGB-D和签名识图/SAM3缓存运行v19。没有导入RealSG预测，没有新增付费API。

结果在`/home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/<UUID>`，截图在`docs/figures/3rscan_v19`。它们是不同reference，不是同场景重扫。原生Python读取和点/向量/边一致性检查通过；本轮未重测C++读取器。语义与关系仍有报告中明确记录的问题。

```bash
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET \
XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true \
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python \
/home/lewisliu/PartAware-SG/script/visualize_map.py \
--map_ply_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/20c993bb-698f-29c5-8569-0db38352364f/instance_cloud_cleaned.ply \
--topology_map_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/20c993bb-698f-29c5-8569-0db38352364f/topology_map.json \
--show_bboxes --show_edges --node_radius 0.02
```

重建需要`PARTAWARE_COMPARISON_PROFILE=v19`与本地缓存；`tools/restore_v19_three_scans.py`有完成守卫，避免重复覆盖。导出原生截图运行`tools/visualize_restored_three_scans.py`。这些只是调用现有流程，不是新分割主干。

## 当前定位与边界

先整理现有成果及小批量问题，再冻结流程、批量自动构建并独立抽样。当前仅完成成果整理，尚未通过放大准入；动态、户外与跨扫描变化模块暂缓。不训练、不换模型、不自动启动批量生成或付费API。

三场共156个对象节点、1,852条空间边；直接读取部件字段得到13个候选和3条part_of，不能当作已核验层级数据集。历史固定18对象检查不是随机盲标，不能估计总体误差。“zero-shot”暂限定为不进行目标数据参数训练，不声称基础模型未见公开数据。详细抽样条件及数学在正式报告第12节。

用户已有20个ZED场景、每场3–4次扫描并尝试COLMAP；本次未核验位置/修复产物，不计入已完成统计。原始数据、现有v19结果和依赖保留。旧清理来源见同一报告及docs/restoration收据。
