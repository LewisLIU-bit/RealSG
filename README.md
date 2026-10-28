# PartAware-v19

从RGB-D、真实视觉语义观测构建ScanNet-SG兼容场景图。当前恢复v19作为唯一开发起点；不继续RealSG分割基线或训练路线。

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

## 后续边界

先研究扫描内部位姿误差，再研究同场景对象对应和变化。当前未实现纠错或自动匹配，不自动启动下一项。原始数据、现有v19结果与必需环境保留。旧目录的清理依据及实际结果见同一报告和`docs/restoration`收据。
