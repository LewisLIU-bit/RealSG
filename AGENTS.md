# PartAware-v19 项目约定

更新：2026-10-28。以用户最新指令为准，旧RealSG/AP持续研究队列已取消。

- 唯一开发根：`/home/lewisliu/PartAware-SG`；v19依据提交`dd8c09fae97539ea9f19efe4e522b8baaaa907d2`，不强制回退未提交修改。
- 目标：面向资源有限实验室的静态多粒度Scene Graph自动构建流程与数据资源；人工主要用于开发核验和冻结后独立抽样，位姿修复是辅助环节。对象语义、几何、归属和关系检查是发布验收，不新增可信度学习/打榜模块。分割只修复明确妨碍这些目标的问题。
- 顺序：现有成果整理 → 小批量开发核验 → 冻结流程与验收规范 → 批量自动构建 → 独立人工抽样；本次仅整理，动态、户外和跨扫描变化暂缓。当前不训练、不新增基线、不运行AP批量评价、不替换主干、不合并RealSG算法、不自动启动批量生成或付费API。
- 唯一报告：根`RESEARCH_LOG.html`，源`docs/RESEARCH_REPORT.md`；同源生成`RESEARCH_LOG.tex`。数学留正文，历史失败和收据不伪造。没有平行Windows正式报告。
- 本轮固定3RScan：20c993bb-698f-29c5-8569-0db38352364f、751a5598-fe61-2c3b-8cf2-1c23632af9b4、634d11cd-6833-255d-8c5c-2b0cf661494a。均为不同test reference；rescan未下载，不能称同场景三扫描。
- 原始数据在`/home/lewisliu/datasets/3rscan`；manifest在`datasets/scannet-sg-input/3rscan`；v19产物在`datasets/scannet-sg-processed/partaware_v19/3rscan`。
- 使用`PARTAWARE_COMPARISON_PROFILE=v19`，主环境`/home/lewisliu/miniconda3/envs/scannet-sg/bin/python`；SAM3为独立`sg-sam3`环境。复用签名识图缓存，未经授权不新增付费API。
- 复用`script/visualize_map.py`，真实TopologyMap+geometry_provenance所指PLY，`--show_bboxes --show_edges --node_radius 0.02`，默认不picking。不得另造通用renderer替代原图。
- 固定抽样按数值ID等距6对象、最早观测，原RGB取序列四分位，检查语义、重复/漏检/误合并、坐标尺度、关系矛盾。近中心同名不等于已证实重复。
- 生产中的离散关联/候选/过滤不可写为可微。DINO256、SBERT384、部件RN50独立，不冒充CLIP。
- 原始GT、对应、官方alignment仅离线核查，不能注入生成或匹配。全局两图对齐不等于扫描内部位姿纠错。
- 清理必须基于用途/版本/依赖、先记录路径SHA来源，不跟随软链接目标；保留原始数据、v19结果、公共依赖。未确定归属就保留并说明。
- 不新建分支/worktree；不读写或输出密钥。原有第三方脏项不随手提交。

- zero-shot仅拟指不进行目标数据集参数训练；不保证预训练未见公开数据/类别。历史规则开发与最终抽样隔离；3%/5%不是充分验收条件，需物理场景分层抽样、误差容差及区间；固定18对象是诊断而非总体统计。
- 用户口述20个ZED场景×3–4次扫描并跑过COLMAP，尚未核验路径或收益，不冒充已检查数据。
