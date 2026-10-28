# PartAware-v19 项目约定

更新：2026-10-28。以用户最新指令为准，旧RealSG/AP持续研究队列已取消。

- 唯一开发根：`/home/lewisliu/PartAware-SG`；v19依据提交`dd8c09fae97539ea9f19efe4e522b8baaaa907d2`，不强制回退未提交修改。
- 目标：RGB-D自动生成可信对象语义、合理坐标/形态与可解释关系的原生ScanNet-SG图。分割只修复明确妨碍该目标的问题。
- 顺序：扫描内部位姿纠错 → 同场景跨扫描对象对应/变化 → 户外；当前不训练、不新增基线、不运行AP批量评价、不替换主干、不合并RealSG算法。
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
