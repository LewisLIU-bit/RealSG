# RealSG 项目约定

更新：2026-10-29。用户最新要求优先。

- 唯一开发根 `/home/lewisliu/RealSG`；原PartAware-SG为兼容软链接，v19来源为 `dd8c09fae97539ea9f19efe4e522b8baaaa907d2`。不强制回退、不新建分支/worktree。
- 核心研究为 **创造新的低质量RGB-D采集修复算法，并用其建立静态多粒度Scene Graph数据资源**。调用COLMAP不等于新算法；算法创新性与真实修复收益均需独立检验，不得写成已完成。
- 算法区分扫描内部轨迹、深度偏差、标定/同步与扫描间整体对齐。原始测量不覆盖；可辨识性不足时冻结/拒绝。模型生成形状不作为传感器修复真值。
- 保留PartAware-v19构图基础，不恢复旧RealSG-v1分割/AP/训练队列，不自动并入ESAM/MV3DIS。不开展动态、室外或全量生产。
- 当前任务已授权联网阅读、下载少量消费级RGB-D并运行真实构图。仅小样本可行性；不训练、不新增付费API、不批量生成。新采集修复原型仍未实施。
- 主入口 `scannet/script/run_pipeline.py`，包 `scannet/script/realsg`，部件入口 `run_realsg_parts.py`。默认注册表为有效v19配置，无旧comparison profile。原生JSON兼容字段不盲改。
- 唯一报告根 `RESEARCH_LOG.html`，维护源 `docs/RESEARCH_REPORT.md`，同源TEX。不恢复D盘平行报告。不制造抽象实验编号或新矩阵。
- 数据根 `/home/lewisliu/datasets`。原始3rscan、scannet与scannet-sg-input保留；当前v19产物位于 `scannet-sg-processed/partaware_v19`，签名语义缓存 `gpt_vision_cache` 保留。
- 固定3RScan为20c993bb-698f-29c5-8569-0db38352364f、751a5598-fe61-2c3b-8cf2-1c23632af9b4、634d11cd-6833-255d-8c5c-2b0cf661494a，是不同test reference，不是同场景重扫。用户ZED20场景尚未核验，不能虚报成果。
- 官方GT、对应与reference alignment仅离线核查，不注入生成。zero-shot仅指无目标数据参数训练，不保证未见预训练场景/类别。
- 现有DINO256、SBERT384、部件RN50 1024不能混为同一空间；无特征显式未知，不填随机/零向量。
- 复用原 `script/visualize_map.py` 与真实TopologyMap/geometry_provenance点云，`--show_bboxes --show_edges --node_radius 0.02`，默认无picking。不新造替代renderer。
- 清理按用途、版本和依赖，先记录路径/SHA/原因；不跟随软链接目标，不删原始数据或v19必要依赖。现有第三方脏项不随手覆盖或提交；不读写输出密钥。
- 3%/5%是抽样预算，先定容差、分母与统计区间；固定18对象是诊断，不是总体质量估计。规模按独立环境/扫描/图/对象/部件分别计数。

- ARKitScenes RAW 47333462（visit 467138，Training）本地首次构图使用RAM++真实标签，不冒充v19的GPT分类；语义正确性未通过数据生产验收。逐帧内参显式统一化并保存像素映射，原始ARKit轨迹未优化，不能称为严重漂移已证样本。新输出根 `scannet-sg-processed/realsg_mobile/arkitscenes`。
