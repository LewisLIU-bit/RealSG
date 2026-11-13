# RealSG工作约定

- 唯一开发根`/home/lewisliu/RealSG`，数据根`/home/lewisliu/datasets`，均在Ubuntu-D。Windows outputs仅历史阅读镜像。
- 目标为规整、可读、尽量完整的实测对象点云和ScanNet-SG成品，再处理多扫匹配、差异和物理层级。AP仅辅助；未验证能力不称完成。
- 唯一公开建图入口`run_realsg.sh`→`scannet/script/run_scene.py`。新场景只需input/output，不手写Python/manifest/policy。内部阶段`realsg/stages`，配置`realsg/config`。禁止新增日期/版本/场景专用主流程。
- 当前主链：1cm source/raw来源→SAM2 AMG无类别候选→MV3DIS→冻结owner→可见owner投影→DINOv3视觉向量+逐对象GPT命名/描述→文本向量与名称归约/joint→ScanNet-SG native。首轮GPT识图与GroundingDINO具名mask不再参与主流程。实质算法改动先写数学/接口/原论文来源/验收。
- 原GPT付费接口已获用户授权；不能静默替本地Qwen。成功弃权和请求失败区分。提示词、缓存、模型/输入SHA留记录。缺特征显式missing，不造零/随机向量，不混query/ROI/CLIP空间。
- 默认1cm实测source，几何分组与最终细点分开。source/owner守恒，争议留residual；residual不是噪声。降噪当前暂停，不自动删点/补面/修位姿。
- source阶段自动生成自然RGB；native exporter自动写RGB、scene graph与可视化配置/命令，不靠仓库外脚本补。
- 成品顶层仅自然RGB、当前各真实粒度的PLY/topology配对、配置/索引/查看说明和construction。实际A→程序→B中的A/B均保留在construction，包括参与帧、mask、原回答、owner与中间产物；父run复用链接须实体化。新建图主入口自动整理，不能要求用户另写文件。共享模型引用SHA不每扫复制；密钥不入包。当前predicted/reliable不是不同几何粒度。多扫将来按environment/scan相同结构组织，真实匹配完成才增matches；墙面包含与对象粒度为不同选择轴，当前不删墙。
- 复用`script/visualize_map.py`。无`--enable_picking`走基础路线，加了才picking；`--show_rgb`仅增加左RGB联动栏。X11命令包含原环境前缀。
- GT/reference alignment/holdout不参与生成，预测冻结后独立评价。A3新环境0988ea78共5扫，本轮仅1扫描：429→143候选→131build/12holdout，工程完成但用户认为质量不足、墙面过多。当前整理交付；下次优先换环境继续A3，不将本次写成质量通过。不在本轮下载其他扫描或新实验。
- 主维护源`docs/SCENE_GRAPH_IMPROVEMENT_PROPOSAL.md`及根同名HTML；docs仅现行通用文档和结论索引。一次性数据/实验工具放codex；废弃路线从仓库移出，不新增零散md。
- 保留原始数据、冻结run和必要证据。清理先记路径/SHA/用途/迁移处，不跟随symlink删目标，不改第三方脏项，不触碰.git/用户IDE配置/密钥。旧材料归`datasets/research_records/repository_cleanup_20261108/retired`。
- 采用路线/有效实验/必要对照/论文图表须可追溯；失败/放弃无需专门整理。新实验先固定数学/输入/预算/验收，运行前后记源码/模型/配置SHA、argv/cwd、环境、日志、退出码和结果SHA。旧run只读，事后快照不补造执行时序。
- A3成品`datasets/scannet-sg-processed/a3_20261107/0988ea78-eb32-2e61-80ee-e4a44170bce9/run_v7/v8/predicted/native`：784211点/48区/47预测名/26内部严格支持名/24visual256，覆盖不是准确率。旧v19/cf成品保留对照，不作默认入口。
