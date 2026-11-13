# RealSG 跨扫描、跨粒度多模态场景图：改进建议与实施依据

更新：2026-11-13。当前单帧主流程为无类别SAM2 AMG掩码池→MV3DIS→逐物体GPT局部命名→DINOv3可见掩码池化→名称归约与ScanNet-SG导出；首轮GPT场景识图与GroundingDINO/SAM2具名掩码融合已从主调度移除。统一入口为 run_realsg.sh→scannet/script/run_scene.py。634d11cd AMG-only完整建图与数据打包已完成，质量尚待目视验收。当前单帧建图不包含室内周界估计或窗外点过滤；该方向暂缓，待确认符合开放词汇/零样本要求且适用于posed RGB-D室内数据的方法后再独立评估。唯一维护源为本文，阅读稿为仓库根同名HTML；代码 /home/lewisliu/RealSG、数据 /home/lewisliu/datasets 均在Ubuntu-D。

## 1. 最终目标、当前阶段与决定

最终要交付的是**规整、可读、尽量完整的实测对象点云，以及带名称和真实特征的 ScanNet-SG 成品**；随后把同一环境多次扫描组织为可比较的对象身份、状态和物理层级。AP 用于诊断，不是研究目标；区域减少、点数增加和名称增多均不能单独证明质量提高。

cf的v7/v8曾作为旧开发基线；本轮634d11cd AMG-only结果已完整打包，但还未目视验收，因此不能据此宣布替换基线。旧v19与旧具名mask路线只作历史对照，当前主流程已不调用它们。

| 阶段 | 当前状态 | 下一步 |
|---|---|---|
| A1：输入、可替换前端和原生输出契约 | 完整RGB-D已贯通；少输入MapAnything端口完成§6.1设计，未实现验证 | 保持v1兼容，按M0–M3开发并验收 |
| A2：分割和命名开发 | AMG-only→MV3DIS→DINOv3/GPT→ScanNet-SG工程链已在634d11cd完成并打包；质量待用户目视检查 | 用户查看成品后判断粗层是否接受 |
| **A2 补充：局部几何修整** | **audit-only已首跑；ROI双边滤波代码已实现/合成通过，真实准入不通过，未产生位移** | 按用户要求暂停，不作为A3前置；尚无降噪收益，不扩全场 |
| **A2 后置：室内周界与室外点过滤** | 暂缓；当前单帧流程不含周界估计或点过滤 | 先筛选确有开放词汇/零样本依据、且适用于posed RGB-D室内数据的方法；确认前不接入主流程、不删除点 |
| A3：独立环境完整构建 | 0988ea78旧路线完成但质量未通过目视验收：131帧、784211点、48区；墙面过多。634d11cd AMG-only已完成，质量待看 | 先检查新成品，不以工程闭环代替质量验收 |
| B1：已有静态五扫的漏配归因 | 首轮匹配已有结果，归因未完成 | 可独立盘点，不代替 A3 |
| B2–B4：匹配改进、单扫接入、静态与变化重扫验证 | 未完成 | 先静态，再 3RScan 变化重扫 |
| B5：多扫身份、状态与差异显示 | 未完成 | 身份可靠后再整合 |
| A4：对象内部物理层级 | 后置 | 不用现在的名称合票合并区域 |

### AMG-only 单帧主流程验证（634d11cd，2026-11-11）

| 项目 | 结果与边界 |
|---|---|
| 输入/采样 | 3RScan `634d11cd-6833-255d-8c5c-2b0cf661494a`；每3帧取一帧，69个候选中12个holdout、57个build；holdout未参与生成 |
| 主链 | `source → normals → superpoints → AMG → MV3DIS → owner投影计划 → DINOv3 → GPT逐区域 → attributes → consensus → joint → ScanNet-SG export`；首轮全景GPT及GroundingDINO/SAM2具名mask未调用 |
| 几何 | source 728,617点；214个MV3DIS owner；native几何不变性检查通过。AMG空候选帧保持空观测；Fortran存储掩码规范化为C顺序，内容逐元素不变 |
| 语义/特征 | 558/558区域视角请求完成；214/214对象均有DINOv3视觉384维和文本384维。209个预测profile名称、39个reliable profile名称；这些是覆盖数，不是准确率 |
| 成品 | 数据包 `datasets/scannet-sg-processed/3rscan_634d11cd_amg_only/634d11cd-6833-255d-8c5c-2b0cf661494a/`；产品索引 `product.json` 状态 `packaged`，scene-file closure完整 |
| 评价 | GT与holdout未参与生成；`quality_independently_accepted=false`。需要查看彩色点云与节点对应后再判断是否采用为质量基线 |

同一区域跨视角名称冲突应作为区域纯度/投影质量警报，而不是正常的命名投票。回查两次634d11cd运行的局部GPT响应，以“同一region至少出现两个不同的非空类别名”统计：旧具名mask路线为58/93（62.4%），当前AMG-only为127/214（59.3%）。因此旧版并没有更少冲突；两者比例相近。两次使用不同mask候选和不同owner切分，不是控制变量实验，不能据此比较算法优劣。旧版consensus账本已有36/93个`conflicting_top_clusters`，但最终节点文件仍只发布一个预测/可靠名称，冲突只留在旁路证据中，用户看最终可视化时不容易直接察觉。旧版还先用逐帧GPT类别与GroundingDINO/SAM2具名mask参与候选生成，并在部分区域请求中提供候选词；这改变/约束了owner与局部命名证据，可能让结果看起来更连贯，却不证明区域更纯。当前AMG-only把无类别候选直接交给MV3DIS，名称完全来自冻结owner的局部观察，因此同类冲突仍会出现，并被完整consensus账本显示。文本向量complete-link只归并同一owner内的名称别名，不能判断owner是否只含一个物体，也不能修复分割。下一步应看逐视角2D mask投影回source的交并、有效支持点、遮挡/边界冲突；若owner混合则做独立分割实验，保留冲突候选/unknown，不让winner掩盖纯度问题。

### 新场景成品（A3）

环境共有5次扫描，本轮仅下载/构建reference **`0988ea78-eb32-2e61-80ee-e4a44170bce9`** 一次扫描。北京时间2026-11-07 23:33完成，运行收据与5项关键文件SHA已核验。用户认为对象观感不足、墙面过多；此次归档不改变几何、分割或名称质量结论。

| 项目 | 实际结果 |
|---|---|
| 采帧 | 429源帧→143候选→131build/12holdout |
| 几何 | 1cm实测source 784211点、48区域；导出几何不变检查通过 |
| GPT识图 | 131个build帧均有完整响应；本次后续run复用同扫描已核验缓存，不冒称131次新调用 |
| 区域/联合识别 | 135/135区域请求、24/24联合请求完成；无请求失败 |
| 名称 | 47/48预测名、26/48内部严格支持名，1unknown；不是准确率 |
| 特征 | 47text384、24visual256、23两者齐全；视觉覆盖仍不足 |
| RGB与配置 | 自动生成source_rgb.ply、实例PLY、topology_map及可视化配置/命令 |
| 评价边界 | GT/12holdout未参与生成；未降噪；几何/语义质量待独立验收 |

历史A3为3RScan扫描`0988ea78-eb32-2e61-80ee-e4a44170bce9`，原始完整运行位于`datasets/scannet-sg-processed/a3_20261107/0988ea78-eb32-2e61-80ee-e4a44170bce9/run_v7/`。早前曾将交付候选另存为带`_data_only_candidate`后缀的目录，路径和命名都不符合用户要求；本报告不再把该候选称为正式成品。正式约定是把可交付扫描直接放在`datasets/scannet-sg-processed/<environment_id>/<scan_id>/`，扫描目录原名不加候选或版本后缀，点云和对应`topology_map.json`在扫描目录内可直接看到。最新复跑及目录替换状态以本节后续更新为准；旧run只作为历史证据，不覆盖。

### cf开发基线与历史对照

扫描是 **`634d11cf-6833-255d-8fbc-ed09c93a8d35`（cf）**，不是历史 v19 对照用的 cd。当前 60 个构建帧、1cm source、651,278 个实测点、116 个区域。v8 没有改变 v7 的 XYZ、RGB、owner、区域 ID 或 OBB。

| 当前结果 | 实际数值及含义 |
|---|---|
| 可读名称 | 92/116 个预测名，24 个 unknown；这是输出覆盖，不是准确率 |
| 严格支持 profile | 15 个名字通过内部多视角一致性门；不是 15 个已由 GT 认证的正确名 |
| 名称归约 | 词面规范＋cosine 得到 48 个预测／18 个严格候选；cosine 相比词面基线只增加 1 区 |
| 单视角补证 | 28×60=1,680 对重投影，0 个新增合格视角，0 次新视角 GPT 请求 |
| 联合解释 | 105 区完成、103 区模型给名，108 次请求 attempt；全部使用原有视角，不增加独立组 |
| 开发目视审核 | 撤回 22 个目标依据不足或错误预测；未人工补猜名称 |
| 真实特征 | 预测 profile：92 个 text384、24 个 visual256、20 个两者齐全 |
| 工程核查 | Python/C++ reader、scan bundle 与几何不变检查通过 |

cf开发基线的逐区结果与可视化保存在冻结研究记录`datasets/scannet-sg-processed/frontend_adapter_pilot/a2_naming_v8_20261106/run_v1/`。预测profile有92/116个预测名、24个unknown；严格支持profile有48个候选、18个通过内部一致性门。v8保持XYZ、RGB、owner、区域ID与OBB不变。原生PLY/topology读回和不变性收据均在该冻结run内；中继响应标识主要为`gpt-6.1-sol`，实际后端权重未独立核实。这里的名称覆盖不是名称准确率。

当前主要限制是：一些固定区域包含不同面板、局部表面或很暗的支持，名称可能指向旁边物体；另有 92/116 个区域缺少当前 query256 视觉向量。后者会直接影响匹配，不能以名称更多掩盖。

## 2. 当前唯一建图主流程：AMG-only MV3DIS、逐物体命名和多模态输出

```text
受支持RGB-D序列 + 标定 + 位姿
  → 1cm source / normal orientation / superpoints
  → SAM2 AMG 无类别候选掩码池
  → MV3DIS三维引导区域生长、跨视图掩码一致性与精化
  → 冻结每个source点的唯一owner
  → 将owner按RGB-D可见性投影为逐物体2D支持区域
  → DINOv3按同一可见掩码池化真实视觉向量
  → GPT逐物体局部识别与描述（无需首轮场景GPT候选）
  → 名称/描述文本向量、同区域名称归约与必要joint解释
  → ScanNet-SG instance PLY + topology_map + 自然RGB + 可视化配置
```

首轮GPT逐帧场景识图、cache/tag绑定、GroundingDINO检测框和具名SAM2掩码均不再属于这条主链，也不作为AMG候选的补充。AMG空帧保留为空观测，不跳过帧或伪造mask；掩码NPZ的C/F存储序由适配器规范化，像素和mask行顺序保持一致。

命名与分割的责任边界是明确的：MV3DIS仅使用类别无关AMG候选，产生冻结owner；GPT只接收具体owner在选定原始RGB视角中的局部裁剪、可见支持mask和显示标记，给该owner命名或描述，不得把场景中其他物体类别直接赋给它。可识别类别以类别名编码文本向量；类别未知时以GPT对可见外观的描述编码文本向量。DINOv3不负责命名、不改变owner；它按相同对象的真实可见像素支持，从逐帧patch token池化视觉向量。两种向量分属不同空间，未经校准不能直接跨模态求余弦。

当前工程实现链路为 `source → normals → superpoints → amg → segmentation → plan → dino_visual → targets → attributes → consensus → joint_prepare → joint → export`。AP和向量“存在”都不等于分割、名称或匹配质量达标；这次634d11cd新run需完整结束并检查结果后，才能作质量判断。分层Search3D细分、粗细包含关系和MapAnything少输入端口仍是后续工作，不属于本次粗层级验收。

## 3. 保留的数学原理与适用边界

### 3.1 实测几何、守恒与坐标

令 source 为 $P=\{(X_k,c_k)\}_{k=1}^{N}$，owner 为 $o_k\in\{0,1,\ldots,n\}$；0 是 residual。每行只能属于一个最终区域或 residual：

$$
\{1,\ldots,N\}=R_0\mathbin{\dot\cup}R_1\mathbin{\dot\cup}\cdots\mathbin{\dot\cup}R_n.
$$

分组可使用粗采样，最终接回的是有来源的细实测行。加密不生成新物体；归属冲突或归属证据不足的行留在residual。疑似飞点只写quality sidecar，不自动改变owner；residual不是噪声标签，不用删除难点提高纯度。几何分辨率与物理粒度分开；一个更小体素不等于一个更细部件。

深度为米制光轴 Z，$T_{wd}$ 表示 depth-camera→world；有 RGB/depth 外参时显式使用 $T_{cd}$：

$$
X=T_{wd}\begin{bmatrix}D_t(u)K_d^{-1}\tilde u\\1\end{bmatrix},\qquad
x_d=T_{wd}^{-1}X,\qquad u_c=\pi(K_cT_{cd}x_d).
$$

齐次乘法后取三维坐标。K、畸变、resize/crop 映射、外参、深度单位、位姿方向均由 manifest 声明；不能仅凭尺寸相同假定已注册。raw→source 映射需要记录原像素和所有来源行，不能从体素质心唯一逆推原测量。

可见性要求正深度、图内、有效深度、首表面与深度一致。MV3DIS 原方法使用相对深度门及连续深度权重；项目 v8 补证使用不同的已冻结工程容差：

$$
\delta(z)=\sqrt3\times0.01+0.01+0.005z\quad\text{米}.
$$

它是体素／测量误差预算初值，不是已校准传感器置信区间。v8 同时要求 owner 最近距离领先竞争者至少 5mm、至少 32 个不同深度像素、RGB 框短边至少 8px，竞争包括 residual 和全场前表面。在现 60 帧下没有新合格视角；不能通过重问同帧假造独立支持。

### 3.2 具名 mask 与最终区域的关联

在帧 t 的历史有效深度采样域 $V_t$ 上，$R_{it}$ 为区域 i 的无冲突 RGB 像素支持，$M_e$ 为原 RGB 坐标中的 mask：

$$
I_{ie}=|R_{it}\cap M_e|,\quad A_{it}=|R_{it}|,\quad B_e=|V_t\cap M_e|,\qquad
 a_{ie}=I_{ie}/A_{it},\quad b_{ie}=I_{ie}/B_e.
$$

分母为 0 时状态是 unavailable；有分母而交集为 0 才是 unmatched。a 表示区域采样支持被 mask 解释的比例，b 表示 mask 内测量支持属于该区域的比例，**均不等于完整物体覆盖率或语义正确率**。residual／竞争与冲突留在对应分母，不能过滤后再计算高纯度。

已实现关联初值为 $I\ge32$、$a\ge0.60$、$b\ge0.80$，冲突比例不超过 0.10、竞争比例不超过 0.15，并先排查跨多区域支持。必要计数条件为 $A,B\ge32$ 及 $0.60A\le B\le1.25A$；它仅是必要条件，不能代替实际交集和竞争判断。局部清楚支持保存 local 状态，不把一个 mask 的名字复制给多个区域，也不自动合并 region。

### 3.3 同区域名称归约、弃权与发布

首先作正字别名规范，如 bandsaw/band saw；其后只在**同一 region**内计算实际 MiniLM384 的 L2 余弦：

$$
s(a,b)=\frac{e(a)^\top e(b)}{\|e(a)\|_2\|e(b)\|_2}.
$$

采用 complete-link：簇间全部跨词对都通过阈值及父子类／不兼容词限制才合并，避免 A≈B、B≈C 却 A≉C 的链式合并。胜出簇采用最早 source-frame 的代表名；同名不合并几何。v8 冻结阈值为 0.8498148918，由 24 正／24 难负词对校准，小样本并非通用阈值。原正例通过 12/24、负例 0/24；事后两个过宽正例剔除后为 12/22，阈值和结果未改。实际 cosine 只救回一个 region，不能包装为主要质量来源。

同帧多次调用先均分一帧预算，同组多帧再均分一组预算；设 $n_f$ 为帧 f 的有效回答数，$F_g$ 为组 g 的非空有效帧集，$G$ 只含至少有一有效回答的组；支持组定义为该组份额 $p_g(c)>1/2$：

$$
p_g(c)=\frac1{|F_g|}\sum_{f\in F_g}\frac1{n_f}\sum_{q\in f}\mathbf1[y_q\in c],\qquad
S(c)=\frac1{|G|}\sum_{g\in G}p_g(c).
$$

合法弃权也是一个票类，保留其质量；协议失败单独计账，不偷偷删除弃权来抬高支持。无有效组时结果为 missing。当前分组只是控制机械重复，不能证明视角统计独立。

类别与支持状态分列：`predicted_name` 可读但未认证，`reliable_name` 是内部严格门，另存 scope/extent 和 unresolved 原因。v8 严格门要求至少 2 个支持组、胜出份额≥2/3、领先次簇和弃权各≥1/3、精确 source 行并集覆盖≥0.1，且不采用 tentative 跨词关系。多视角可以一致答错，因此该门不是正确概率。

v8 联合 GPT 输入为同区域已有的 1–3 组自然 RGB crop＋同 crop 的青色目标测量支持；返回 `name/category_state/target_alignment/scope/reason/description`。mixed/unclear 不能发布名字，范围未定可以保留可辨类别。联合解释只提供可读预测，不增加票组；开发目视撤回单独记录。

### 3.4 文本、视觉向量与缺失

名称改变后，用确切发布名称重新编码原生 text384；用于 cosine 的 L2 归一副本与原生文本向量分别声明。GroundingDINO decoder query256、projected-backbone ROI256、DINOv3 dense384、CLIP RN50 1024 均为不同空间，不能因维度相同直接互比。

同一空间 s 内才能作带缺失遮罩的加权聚合：

$$
f_i^{(s)}=\frac{\sum_{e\in E_i^{(s)}}w_e f_e^{(s)}}{\sum_{e\in E_i^{(s)}}w_e},\qquad\sum_e w_e>0.
$$

权重要求非负；是否 L2 归一按空间契约固定，无有效项则 absent/valid=false。禁止零向量、随机向量、截维或以文本冒充视觉。当前只有 24 个真实 query256 区域；匹配前需单独设计所有合格对象的统一视觉后端，不能假设其余 92 区已具有视觉描述。

### 3.5 A2 第一项：孤立噪声的测量证据诊断（基础诊断已实现）

**目的和位置。** 保留 v19 早期命名＋MV3DIS 分割大基线，在最终 source/owner 之后独立分析点质量。首版只输出 `audit_only` 侧表，不删点、不平滑、不补面、不重分割、不改名称。`owner=0` 是归属 residual，不是噪声标签；质量轴与 owner 正交。本项先找稀疏孤立候选，不处理稠密悬空小岛、双层重影、混物体和碎裂；后三者不能靠增加 min200 或删除小区域解决。

实际 source builder 是 `scannet/script/realsg/frontends/mv3dis_prepare_source.py`：有效深度反投影后做体素质心融合，当前没有下述点级诊断。MV3DIS 的 min200 仅把小区域归 residual，当前 `thres_merge=0`，不是已做点级去噪。cf 651,278 行中 632,828 assigned、18,450 residual，viewer 显示全部行。

#### 3.5.1 提名与来源，不以稀疏认证噪声

令 raw 实测点为 $x_r$，其精确映射为 $m(r)$。对 source 行 k：

$$
A_k=\{r:m(r)=k\},\qquad
\rho_k=\max_{r\in A_k}\|x_r-X_k\|_2,\qquad
G_k^{\rm src}=\{g(t_r):r\in A_k\}.
$$

$\rho_k$ 覆盖质心到原测量的散布，不是传感器或位姿误差估计。`voxel_count` 是 raw 样本数，不是帧数或独立视角数。用 CSR 保存 raw 成员、贡献帧和组；**`raw.frame_index` 是 source.frames 的数组索引，先解析 frame_id 再映射组，不能拿 `frame.source_index` 当同一索引。** 所有来源组整组排除在外部验证之外；$|G_k^{\rm src}|\ge2$ 仅作为首版持久性保护，不称独立认证。

以完整 source、跨 owner 计算局部邻居，排除自身：

$$
n_r(k)=\#\{j
e k:\|X_j-X_k\|_2\le r\},\qquad
L_k=\mathbf1[n_{0.03}(k)<3\ \land\ n_{0.06}(k)<8].
$$

3/6cm 与 3/8 个邻居只是 **1cm source 的初始开发提名政策**，不是论文给定阈值或噪声概率；体素变动需新政策。薄线、远处稀疏面也会触发，必须接受后续保护否决。只保留最大 DBSCAN 簇、全场固定 SOR、直接删除小 region 均不采用。已阅读 LOF 的局部密度比定义来核对“局部孤立”的含义，但首版不用 LOF 算子，这个邻居计数不能叫 LOF。

#### 3.5.2 有方向的 native-depth 证据与误差包络

在 **原生深度相机** 的 K 和坐标下投影。cf depth 为 172×224、光轴 Z、比例1000、c2w，RGB/depth 单位外参已显式核验；不把 RGB 注册深度上的遮挡关系冒充 depth-camera 首表面。首版只支持已声明的无畸变针孔输入，其他标定须独立适配。

不能拿体素质心的单个投影像素作删点证据。设当前帧中心为 $C_t$，平移／转角误差预算为 $b_{T,t},b_{R,t}$；后者单位为弧度且在 $[0,\pi]$。一个保守空间半径为：

$$
b_{tk}=\rho_k+b_{X,k}+b_{T,t}
       +2\|X_k-C_t\|_2\sin(b_{R,t}/2)+b_{{\rm cal},t}.
$$

$b_{X,k}$ 是来源测量和来源位姿的空间误差预算，不能由 $\rho_k$ 代替；$b_{{\rm cal},t}$ 只含尚未计入的米制标定误差，K/畸变的不确定性另进入像素包络。每项记录适用范围、来源和 `bound/empirical/unknown`；来源误差未知也不能填0。协方差或若干倍标准差不是确定上界。公式只在声明预算覆盖实际误差时给出条件包络，**现有 cf 没有完整已校准预算，不宣称这些条件已经满足**。

把半径 $b_{tk}$ 的球变到 depth-camera，取其轴对齐包围盒八角投影，得到向外取整的像素矩形 $Q_{tk}$；再加入像素量化、传感器足迹及 K 误差的已声明裕量。记录 $z^-_{tk}=z_{tk}-b_{tk}$、$z^+_{tk}=z_{tk}+b_{tk}$。包围盒跨相机平面、无法形成有界 Q 时直接 unknown，不投影部分角点继续比较。只有整个盒正深度、整个 Q 在图内、所需像素全部有效且无深度跳变，才可产生负证；不能用 $fb/z$ 的单一近似代替保守投影。

对 Q 中像素 u，设深度误差预算为 $e_t(u)$，区间为 $[D_t(u)-e_t(u),D_t(u)+e_t(u)]$：

| 条件 | 帧证据 | 判别含义 |
|---|---|---|
| $z^+_{tk}<\min_{u\in Q_{tk}}(D_t(u)-e_t(u))$，且所有可信／检测门通过 | `free_space_contradiction` | 候选完全位于该帧测得表面之前，构成条件性测量矛盾 |
| $z^-_{tk}>\max_{u\in Q_{tk}}(D_t(u)+e_t(u))$ | `occluded` | 候选在观测表面后，保持中性 |
| 任一有效像素的深度区间与 $[z^-_{tk},z^+_{tk}]$ 相交 | `possible_surface_overlap` | 可能有表面支持，保守保护；不称独立确认 |
| 缺预算、图外、无效深度、断边、正负条件均不满足 | `unknown/invalid/boundary` | 无负票；记录具体原因 |

帧证据采用保护优先：先检查可用像素的可能表面重合，再检查完整负证门。即使 Q 部分缺测而不能投负票，可见的重合仍可保护。更严格的 `consistent` 若以后实现，还需真实测量对应与距离验证，首版不靠它认证正确性。比较区间无交集但横跨不同表面时保留 unknown，不能强行归为自由空间或遮挡。

MV3DIS §3.3 的 $|z_c-d|<\alpha d$ 和连续权重解决 **mask 对应可靠性**，不是点删除规则；其 $\alpha=0.05$ 与项目 v8 容差均不能直接当传感器置信界。这里不修改 MV3DIS 核心深度权重。

#### 3.5.3 保护、帧可信和组归约

**细线反例必须保留。** 一根真实电线可能只有一帧返回深度，其余帧返回背景，仍可满足“孤立＋多帧前方矛盾”。因此负证还依赖该处本应可被设备检测的假设。Keller 等 §4.3 脚注也明确保护薄／高曲率结构和邻像素可一致点，避免断边误删。

拟采用可核查的检测性代理：在原贡献 depth 像素附近建固定窗口，按冻结深度差门连通，记录有效连通面积、二维坐标协方差的较小特征值、到 invalid／depth-jump 的像素距离；只有足够面状支持、足够边缘裕量才可标 `detectable_proxy=pass`。窗口、面积／宽度、跳变、边缘裕量和足迹政策必须在开发图卡上核定并版本化；尚未核定填 unknown，禁止产生 suspect。线／点状、反光／透明无法判定、邻近深度边界均 protected 或 unverified。这是可实现的代理，不能证明真实检测概率。

若一帧对非候选、非来源的面状稳定测量也出现成片矛盾，应记录可比较率、残差中位数和尾部，标 `frame_untrusted` 并停用该帧负证；稳定采样和门限须预先冻结。未知健康状态也不投负票。该检查不证明位姿正确、不优化位姿；不能通过逐点清掉重影层掩盖整帧轨迹问题。

固定相机组可复用现有 anchor 0.1m／10° 政策，但仅控制相近视角重复，**不证明统计独立**。对非来源组 g，定义 $p_{gk}$ 为组内任一 `possible_surface_overlap`，$c_{gk}$ 为组内任一通过全部门的矛盾：

$$
P_k=\sum_{g\notin G_k^{\rm src}}\mathbf1[p_{gk}],\qquad
F_k=\sum_{g\notin G_k^{\rm src}}\mathbf1[c_{gk}\land
\neg p_{gk}].
$$

一组最多一负票；组内任一可能支持否决该组负票，纯遮挡／缺测组为0。所有帧明细仍保留，不能以多帧多数表决压掉少数支持。若有外部支持，整个点优先保护。暂时运动的真实物体也可能出现矛盾，因此静态假设不成立时记 `motion_or_inconsistent`，不称传感器噪声。

#### 3.5.4 决策与首版能保证什么

只有下式全部通过才标 `suspect`：

$$
L_k=1,\quad |G_k^{\rm src}|\le1,\quad F_k\ge2,\quad P_k=0,
\quad H_k=\mathrm{pass}.
$$

$H_k$ 汇总预算有效、负证帧可信、静态／可检测性代理及非边界／细结构门；缺失不得默认为通过。保护条件优先于 suspect；存在支持却也有矛盾时记录冲突并保护。

| 状态码 | 含义 | audit_only 动作 |
|---|---|---|
| 0 `retained` | 未触发局部提名；未做完整跨帧评价，不代表已证实干净 | 保留 |
| 1 `unverified` | 已提名，但预算／合格外部组／检测性证据不足 | 保留 |
| 2 `protected` | 已提名且有多来源／可能表面支持／边界细结构或健康冲突保护 | 保留 |
| 3 `suspect` | 已提名且满足上述所有条件，仍只是隔离候选 | 保留，单列证据 |

首版可靠性承诺是**原测量不变、每个结论有原因、可疑点可逐帧回查**，不是已证明噪声检测准确率。未知预算下仍可完成来源、局部提名和阻塞原因诊断，但不能宣称已识别出可安全删除点。后续若要实际隔离，须先完成第6节开发核查，再另立显式 profile；不能把 audit-only 结果静默用于 viewer 或清洗成品。

#### 3.5.5 论文方法怎样落到本项目

降噪不能只靠邻域稀疏。对点 $X_k$ 的邻域计数 $L_k$ 是**召回优先的提名器**；它不估计“点是噪声的概率”。真正可解释的证据来自另外视角的测量：若含误差的候选空间包络在整块有效深度像素之前，而这些像素的测量表面在其后，才构成有方向的 free-space contradiction；候选位于测量表面之后属于遮挡；测量范围与包络重叠则是支持或保护。相机组用于限制相近视角重复计票，但组数本身不证明独立。

深度预算须来自对应设备和采集域。对校准样本，可分别拟合轴向深度误差分布、像平面横向／边界误差随距离和入射角的变化，并在独立验证样本上检查覆盖率。只有经验证可作为**硬上界**的量才可进入3.5.2的区间否决；若得到的是标准差、分位数或覆盖率模型，应作为统计证据单独记录，不能伪装成确定上界。当前 3RScan 的具体传感器模式、深度误差、位姿误差和标定误差尚未形成经验证预算，所以现在的真实结果只到 `unverified`，不具备真实清理条件。

表面位移滤波作为独立派生几何的候选及数学式见§3.5.6，不属于测量矛盾判定，也不覆盖RealSG权威source。

论文给本项目的支撑是“方向性可见性证据”“局部密度只作相对异常线索”“传感器误差依设备与观测条件变化”“滤波需要保边且会改变几何”这几类方法原则；3/6cm 邻域阈值、来源组排除、两组矛盾门、当前包络、保护状态和任何清理收益均为项目设计或待检验假设，不是论文保证。

#### 3.5.6 表面位移修整：点云双边滤波

离群测量判定与表面几何修整是两种操作：前者产生保留／待验证／保护／候选状态；后者在固定点行上产生坐标位移。两者用不同policy和sidecar，不允许把局部稀疏、审计suspect或跨帧矛盾直接转成位移或删除。当前source仍是权威几何；滤波实验只能产生新派生几何。

Digne & de Franchis的点云双边滤波从mesh法线位移公式出发，把mesh 1-ring邻域扩展到点集半径邻域；点集版需先估计局部法线。下式采用Gaussian权重，是依据原文下降权函数写成的可开发版本：

$$
\begin{aligned}
\mathcal N_k&=\{j
e k:\|X_j-X_k\|\le r_k,\ C_{kj}=1\},\\
w_{kj}&=\exp\!\left(-\frac{\|X_j-X_k\|^2}{2\sigma_{d,k}^2}\right)
\exp\!\left(-\frac{(n_k^\top(X_j-X_k))^2}{2\sigma_{n,k}^2}\right),\\
\Delta_k&=\frac{\sum_{j\in\mathcal N_k}w_{kj}\,n_k^\top(X_j-X_k)}{\sum_{j\in\mathcal N_k}w_{kj}},\\
X'_k&=X_k+\eta_k\Delta_k n_k,\quad 0\le\eta_k\le1.
\end{aligned}
$$

其中 $C_{kj}$ 是下述对称raw-depth/owner相容门。第一项限制远距离邻居影响，第二项降低切平面距离大的邻点（如锐边另一侧）的影响；位移只沿 $n_k$，不把点拉向3D邻域质心。法线正负翻转不改变结果，因为法向残差平方，法线和位移符号同步翻转。

IPOL原式对mesh假设法线已知并用拓扑1-ring；其点集扩展先由空间半径邻域估计unoriented PCA法线。迁移到RealSG的1cm voxel source后，半径邻域/PCA法线与沿法线位移沿用论文点集方法；Gaussian核是其下降权函数的一种选择，owner/raw-depth兼容门与步长保护是项目适配，不能说成论文已验证的RealSG算法。邻域跨两个物面会令法线不可靠；薄线、锐边、开口边界、稀疏区域尤其易被圆化或错误投影。

**首试范围与能力边界。** 先做3块预先选定、同owner、可由原RGB-D核查为单一平面的内部ROI；另冻结边缘、细腿/线和深度断层保护ROI。未写出实际ROI/mask UID、冻结world参考平面选择/聚合方法、质量门与fit/validation组清单之前，状态为“规格可开发、输入未冻结”，不是可立即全场执行。该算子只尝试减小可靠面内的小幅抖动；不负责移除孤立飞点、修复位姿重影、补全缺测、拆分混物体或合并碎片。它与离群测量审计独立。所有N行仍输出；ROI外、residual和任一门未知的行位移0。

**固定几何与法线门。** source体素步长 $h=0.01$m；工程初值为 $r=3h$、$\sigma_d=h$。先生成最大半径 $2r$ 的局部候选，再按相同相容门分别筛出 $r,2r$ 邻域，排除自身，每尺度至少12个邻点。协方差特征值按 $\lambda_1\ge\lambda_2\ge\lambda_3\ge0$ 保存；$\lambda_3=0$可能是理想平面，不能据此判无效。首轮门为 $\lambda_2/\lambda_1\ge0.1$、$(\lambda_2-\lambda_3)/\lambda_2\ge0.7$，零分母无效；两尺度无向法线夹角不超过15°。这些是固定工程门，无通用正确率保证。首试只允许已审单平面ROI；未预审区域不能由“法线存在”自动通过，也不假装已有通用双层面检测器。

**raw边界和mask输入必须分域。** 原depth为172×224、RGB为540×960。`BoundaryEvidence`绑定每个ROI/owner选定的原mask UID、原尺寸/哈希和lineage；只能用与目标有证据对应的mask，不能把任意嵌套/重叠AMG proposal边缘当物体边界。5×5窗口、图外/invalid/断层距离和2px裕量均在原depth域计算；mask距离在原RGB域计算，首轮要求原RGB中的距离大于2px。两种2px不是相同物理裕量，不认证传感器足迹。depth像素按声明K/外参投RGB并沿既有floor/resize映射取mask；raw已有的depth_uv/rgb_uv只可直接用于其原贡献像素，其他patch像素仍需显式投影。多像素竞争、图外、配准未知或mask绑定缺失为unknown。任一贡献有明确边界冲突，或找不到可验证来源patch，则该source行保持原位。

**非循环的相容邻域。** 先在原始每帧depth的5×5 patch上拟合局部平面，至少9有效像素并检查上述特征值比例；此bootstrap只用raw几何，不依赖最终source法线或待滤结果。相机坐标点 $q$ 的入射角取 $\theta=\arccos(|n^\top q|/\|q\|)$；平面法线朝相机定向，以使有符号残差的中心可比较。然后查询已验证经验profile，构建四邻边：两像素均有效、满足各自边界门，且双向点到对方局部平面残差均不超过各自层的 $3s_b$ 才连通。单纯原始depth差不能作为斜面断层门。

$C_{kj}=1$还需同一有效owner、至少一个共同贡献帧、同一冻结平面ROI内的四邻连通证据；检查全部共同贡献帧，明确断层则否决，无合格共现则不纳入。连通路径只能在对应ROI的原depth多边形内，不能绕到其他表面后重新连通；首试使用按帧/ROI预计算组件标签，不逐pair做包围框BFS。此规则对 $k,j$ 对称，保存共同frame/raw索引、组件/否决原因和版本。表面连续不认证物体身份，owner本身的误并仍是独立问题。

**经验核尺度，只作启发式初始化。** 校准用预先固定的稳定平面depth ROI，按设备/模式、距离 `z` 和入射角 `\theta` 分层；60 build帧内另划互斥fit/validation帧组，不读取12 holdout或GT。每帧ROI用空间交错一半像素拟合平面 `(\hat n_f,\hat c_f)`，另一半计算残差；拟合平面统一朝相机：

$$
e_{fp}=\hat n_f^\top\!\left(D_f(p)K_f^{-1}\tilde p-\hat c_f\right),\qquad
s_b=1.4826\operatorname{median}_{(f,p)\in b}\left|e_{fp}-\operatorname{median}_{b}e\right|.
$$

$s_b$是米制单点到平面的经验MAD，既不是轴向depth误差、位姿漂移，也不是核中“点对法向差”的已校准标准差；只有独立同方差等条件下才有相应平方和/根号2关系，当前融合和邻点相关，不能照搬。单帧内刚体变换不改变该残差。多层重影、系统偏差和真实曲率另审，不由MAD证明可滤。

首轮距离层[0.5,1)、[1,2)、[2,3)、[3,5]m，角度层[0,30)、[30,60]°。每层至少3个fit组/2个validation组、每组100个有效残差；域外或不足则unknown。只由fit组得到层中心和 `s_b`；在各validation组检查 `|e-\operatorname{median}_{fit}e|\le3s_b` 的覆盖不低于90%、中心漂移不超过 `s_b`，否则该层不启用。帧组相关性和同设备/同次扫描限制必须声明，这不是独立场景认证。

每source逐raw贡献查层，任一不能适配则identity；同一frame内多个raw先取层尺度中位数，再跨不同贡献帧取中位数 `\tilde s_k`，工程初值 `\sigma_{n,k}=\max(\tilde s_k,0.1h)`。0.1h是工程下限，不是误差界；中位数也不保证更安全或最优。旧提案取最小MAD不保证位移更小，因此不再称为“更保守”。核过窄可能只剩极少数有效权重点，必须另查：

$$
N_{\mathrm{eff},k}=\frac{(\sum_{j\in\mathcal N_k}w_{kj})^2}
                         {\sum_{j\in\mathcal N_k}w_{kj}^2}.
$$

若权重和小于 1e-12、有效邻居数小于 6 或输出非有限，则采用 identity。步长 eta 同步比较 0、0.25、1 三种值，不边更新边重估邻点。位移绝对值超过 h 与 3 sigma_n 中较小者时，该行回退并记录原因，不静默截断。三步长与上述阈值都是工程消融，尚未经当前数据校准。

**计算预算。** 只对ROI目标行建KD-tree半径候选、按source_frame CSR交集查共同帧；按帧缓存raw平面、边门和ROI连通组件，避免N×全帧和逐pair BFS。KD-tree包含目标行及其2r支撑halo；target ROI与support polygon分别冻结，support覆盖halo，连通查询仅在对应support内，位移只写target。首次最多20,000个目标行（另有只用于法线的2r支撑halo）、2,000,000个无向几何候选对、10,000,000次pair×共同帧查询，chunk为4096行；先统计再计算，超预算停止并报告，不静默跳帧/丢邻点/降密。每个尺度CSR覆盖全部N行，ROI外为空；halo不移动，统计中与目标分开。扩全场须先证明ROI实验有有效覆盖、质量和可接受成本。

**其他论文方向及边界。** Fleishman等Robust MLS用forward-search在局部多表面间分类并拟合piecewise-smooth表面，可保锐特征，但它会重建/投影点，不等于传感器离群判定。Reisner-Kollmann等avdLOP保留organized depth grids，按view-dependent误差和多帧可见性沿视线投影并带repulsion；与RGB-D输入更相近，但当前1cm voxel source缺失完整深度网格，须回到冻结raw depth/pose单独实验。PointCleanNet先学outlier分类再预测位移，依赖训练分布和checkpoint，本轮不作可解释主线。Wolff等MVS去噪用可见性、signed-depth、光度不一致作为像素剔除证据，可借鉴多视证据结构，不能迁移MVS阈值或将RGB相似当作几何真值。这些分支本轮均未实现。

#### 3.5.7 配对验证顺序与可行性门

1. 冻结3块平面内部ROI和保护ROI的source行/原depth多边形、target owner/mask UID、两像素域与映射、fit/validation组、经验profile和资源预算。ROI不能看滤后结果再改；通用门保留；本次具体清单已在第6节冻结并完成准入诊断，不能回改该run。
2. 先只算准入覆盖：逐门通过/失败数、两个尺度邻居数、$N_{\rm eff}$与权重分布。每个平面ROI至少100个且不少于20%目标行有效、至少3块ROI可评价，才进入位移比较；这些是开发试验信息量门，不是物理正确性。未达到则判“该规格在此输入不可评价”，不把identity输出算成功，也不因想去噪而临时放宽门。
3. 使用同一父source、目标行、邻域与法线，另写identity/0.25/1三组侧表，保留全部N行。统计数值位移与非零比例；保存的float32结果没有可辨位移或有效覆盖不足时只报告无效果/不足，不报质量改善。
4. 平面评估参照只从fit帧冻结并转到world的同一平面，不用每个滤后结果重新拟合自己来“证明更平”。分别报告到固定平面的中心偏差、MAD、绝对残差p95、有效行/全部ROI行与未评估行分母；原depth的validation组和RGB用于额外一致性检查。参考平面也含估计/位姿误差，只能作开发配对指标，不是真值。若fit帧world平面不一致或ROI疑有多层，标不可评价。
5. 同相机、点尺寸、RGB/实例颜色、source行和裁剪下配对看完整度、边界、细结构及跨面收缩。保护行必须逐值不动；N行不变不等于形状/可见完整度不变。实际ROI冻结时同时填入允许中心漂移、p95退化及期望MAD变化的数值门，未填不能宣布采用；本轮不从未知数据编造质量阈值。先满足无误伤门，再讨论面内残差改善，不能只报好看ROI或相对稀疏。
6. 仅ROI有覆盖且质量/成本通过后，才设计全场sidecar或新native；MLS/avdLOP仍为后续备选。离群删除另用测量矛盾profile，混物体/碎裂另立数学和验收，不能指望本滤波一起解决。

## 4. 代码接口与原生成品

人工仅调用 `run_realsg.sh --input SCAN --output NEW_DIR`，其实现入口 `scannet/script/run_scene.py`。输入适配为`realsg/scan_input.py`，调度为`realsg/stages/pipeline.py`；内部worker是实现模块，不需要用户逐个运行。GPT接口为`realsg/gpt_vision.py`，提示词与名称政策在`realsg/config/`，名称阈值沿用冻结校准。代码目录不再保留多个版本的人工建图流程。

下表是职责契约；名称为逻辑对象，不表示每一行已经有同名 Python 类。具体字段以现有 schema、policy 和代码为准。

| 边界 | 必要字段／不变量 | 当前实现 |
|---|---|---|
| SourceBundle | scan/frame ID、XYZ/RGB、source 行、raw 像素来源、K/pose/单位、资产 SHA；不含语义 GT | `scan_input.py`、`frontends/mv3dis_prepare_source.py`、`frontend_contract.py` |
| EntityEvidencePool | mask_uid、frame/RGB SHA、原 mask、provider、具名候选、query 来源、请求 SHA、valid | `mask_entities.py`、`early_entity_provider.py` |
| MVGeometryInput / trace | 同一 mask 池的几何视图；完整 UID 与粗／精 label 映射；语义不作无关几何否决 | `frontends/mv3dis_run.py`、`mv3dis_lineage.py`、`mv3dis_trace.py` |
| RegionEntityIncidence | source/owner/mask/policy SHA，交集/分母/竞争，region_view_aligned/local/ambiguous/unavailable 等状态 | `entity_incidence.py` |
| TargetObservation | region_uid、frame/group/target UID、精确支持行、RGB/标记图 SHA、原回答、协议和缺失状态 | `stage_evidence.py`、`stages/target_recognition.py` |
| RegionNameResult | 预测／严格名、代表来源、scope/extent、组预算、弃权、冲突与审核理由 | `name_consensus.py`、`stages/joint_recognition.py` |
| NativeBundle | 原生图/PLY、natural RGB、ID 映射、特征及来源 sidecar；读回和几何守恒 | `frontend_export.py`、`stages/native_export.py` |
| ScanBundle → MatchProposal | scan-local ID、几何、同空间特征/valid、估计变换、proposal/ambiguous/unmatched | 共享契约：`realsg/graph_contract.py`、`realsg/scan_bundle.py`；独立匹配包：`matching/static_alignment.py`、`matching/identity_solver.py` |

### 单扫描与匹配的代码边界

单扫描建图与跨扫描匹配是两套独立流程。单扫描唯一入口为 `run_realsg.sh → scannet/script/run_scene.py → realsg/stages/pipeline.py`；构建管线不导入或调用匹配算法，最终仍生成单扫描点云、`topology_map.json`、RGB参照和构建证据。匹配实现集中在 `scannet/script/matching/`，按需读取已完成扫描的 `ScanBundle`／图成果，输出独立的特征缓存、扫描对证据或身份候选，不修改原始建图成果。

`realsg/graph_contract.py` 和 `realsg/scan_bundle.py` 是两条流程共用的数据契约及只读成品适配层，所以留在公共包；`matching/` 只依赖这层接口，不反向成为单扫依赖。匹配 CLI 单独位于 `scannet/script/matching/tools/`：`import_scan_bundle.py`、`patch_evidence.py`、`run_static_alignment.py`、`run_multiscan_evidence.py`、`associate_scan_objects.py`、`associate_multiscan_objects.py`。该分包只是职责整理，不代表候选已得到验证或完成生产级跨扫匹配。

`region_uid` 绑定 source SHA 和成员行；native ID 与 region ID 通过 `id_map.json` 对应，不能当作相等。跨扫描身份不能由相同数字 ID 推出。导出保留所有 source 行及 residual，分割类别/置信度不改写原 XYZ/RGB。

| 文件 | 内容 |
|---|---|
| `instance_cloud.ply` | ScanNet-SG 实例 ID 编码，`id=r+255g+255²b`；这些字节不是自然 RGB |
| `topology_map.json` | 原生对象、名称、位置/OBB、有效嵌入与图字段 |
| `source_rgb.ply` / `source_geometry.npz` | 同源实测自然颜色与行表 |
| `ownership.npz` / `id_map.json` | 归属、source 行与 proposal/region/native ID 关系 |
| semantic/feature/observation sidecars | 逐属性模型空间、valid、mask/frame/run 和资产 SHA |
| completion / evaluation receipt | 工程读回、输入输出摘要、评价分母及局限 |

输出一律新目录；旧 JSON、缓存与预测不覆盖。缺少 mask、向量或语义证据时保留几何和明确原因。主数据扩展在 sidecar 中，不能假设旧 C++ reader 理解未实现的全部扩展字段。

### 4.0 成品目录、构建链保留与多扫描组织（现行交付约定）

**用户需求。** 成品应直接看到少量必要文件；将来同一扫描可交付多个物理粒度的点云及相应topology_map，同一环境多次扫描各自使用相同的单扫描结构。同时，实际构建的 `A → 程序 → B` 中，A与B都保留；A在后续不再使用也不能删除。“只留成品”包含这条完整构建链，不能只留最终PLY，也不能以目录简洁为由丢掉原mask、模型回答、owner或原始测量。

```text
datasets/scannet-sg-processed/<environment_id>/
  <scan_id>/
    source_rgb.ply                 # 一份自然RGB参照
    instance_cloud.ply             # 当前已实现粒度，ScanNet-SG实例ID色
    topology_map.json              # 与上述点云严格配对
    visualization_config.json
    VISUALIZE.md
    product.json                   # 目录索引、SHA、层级/来源及构建链入口
    construction/                  # 实际参与构建的输入、中间产物和必要记录
  <other_scan_id>/                 # 将来有第二次扫描时同一结构
  matches.json                     # 仅匹配实际完成后生成，当前不造空结果
```

将来有经验证的多粒度时，按同一层级名配对增加 `instance_cloud_<level>.ply` 与 `topology_map_<level>.json`，在product索引声明父子/source行映射。**当前只有一个几何粒度**；predicted/reliable是相同几何的不同命名门限，min50/min200是算法候选阈值，均不能冒充已验证的物理粒度。

**墙面是结构包含策略。** 将来可提供full（包含建筑结构）和objects（隐藏/排除有足够支持的建筑结构）两个选择；墙面选择与对象/部件粒度是不同轴。当前只整理full成果，不按名称自动删墙。低置信wall候选保留为待定，不能把柜板/门板误删；自然RGB和完整source保留作为对照，选择视图不改实测点与原始owner。若导出对象子集，必须记录选中source行、排除原因和原native-ID映射，topology_map仅保留可见对象及端点齐全的边。空间比例大或墙面多不能单独推出整个3RScan数据集质量都差。

对固定粒度的区域分区，令结构状态 $s_j\in\{\mathrm{structure},\mathrm{object},\mathrm{undetermined}\}$；它需要另行验证的多视角语义/几何依据，当前不设未经校准的自动阈值。full行集为 $I=\{1,\ldots,N\}$，objects选择为 $I_{\rm obj}=I\setminus\bigcup_{s_j=\mathrm{structure}}R_j$，待定区域与residual不因名称猜测被删除。保存 $a\mapsto k_a\in I$ 的子集行映射，坐标取 $X_{k_a}$、owner取 $o_{k_a}$，图节点仅取实际保留区域，边取这些节点上的诱导子图。它是可撤回的选择导出，既不产生部件层级，也不证明被排除的墙面本身分割正确；下一次实验仍需单独检查对象完整度与命名质量。

**构建链最小闭包。** 把实际执行的成功阶段表示为有向图：文件为节点、阶段为有输入/输出集合的边。成品只保留实际被下游消费、或支撑其输入来源/结果解释所必需的数据工件；不能因某文件由流程生成就全部打包。具体范围、排除项及现有缺口见下文“成果解释”。引用跨父run的成功预处理应实体收纳，不能只留指向旧run的符号链接。以相对路径、原始路径、SHA和阶段输入/输出索引关联；冻结JSON原字节保留，历史绝对路径通过索引映射解析，不能篡改旧收据冒称当时使用新路径。

建图程序和运行环境属于项目开发资产，不属于扫描成品；成品不携带或复制`.py/.cpp/.sh`等可执行代码、第三方代码、模型权重或虚拟环境。保留运行时实际消费的提示词、名称校准参数、逐场景政策及公开的模型请求设置（不含密钥）；阶段回执记录worker路径/源码SHA与实际输入输出SHA，源码留在RealSG仓库。用户只执行唯一CLI命令即可；入口脚本只做参数解析、准备本次capture/policy并调度现有算法模块，不要求用户编写或下载额外代码。GT与留出图像未参加生成，不混入构建证据。

**实现接口与完成门。** 用户仅调用`run_realsg.sh --input ... --output ...`。`run_scene.py`从项目扫描目录和固定公共配置自动准备本次输入/采帧/policy，再调用现有RealSG算法模块；不要求用户写或下载额外Python、wrapper、manifest/policy文件。整理接口`build_product_bundle(build_root,native_dir,capture_manifest,output_dir,extra_inputs)`不硬编码场景ID。成品顶层仅展示文件、索引和一个construction；construction只留实际消费的数据A/B：build原帧、source、GPT缓存/回答、mask、MV3DIS owner/trace、region请求图/回答、特征、导出输入及必要参数。程序路径和源码SHA仅作元数据，不复制任何执行代码/权重/环境。父阶段真实数据输入物化进当前包，旧run本身不改写。日志/HTML gallery/未消费备选排除。新run从一开始就在`construction/build`生成阶段数据。代码开发只在RealSG项目本身进行，不要求把场景数据交付包当源码目录使用。


### 成果解释

本节说明交付包中每类内容是什么、为什么保留，以及以后增加粒度、结构选择或跨扫描结果时怎样维护。每次新增结果类型，都要同步更新本节和`product.json`，避免成品目录逐渐堆满无法辨认的文件。

**当前单扫描成品顶层。**

| 内容 | 作用 | 交付原则 |
|---|---|---|
| `source_rgb.ply` | 自然RGB的实测点云参照；不含实例伪彩 | 共用一份，用于核对几何与颜色 |
| `instance_cloud.ply` | 当前实例分区的ID伪彩点云；颜色编码表示区域ID，不是物体自然颜色 | 与本粒度的`topology_map.json`严格配对 |
| `topology_map.json` | 同一实例点云对应的区域名称、几何属性及图关系 | 与点云一起校验SHA、点/ID映射和节点数；按ScanNet-SG可读JSON缩进（当前通用导出器为4空格）写出，不压成单行 |
| `visualization_config.json`、`VISUALIZE.md` | 查看器如何读取当前点云、图文件及默认显示选项 | 由构建自动生成，不要求用户补写 |
| `product.json` | 场景/扫描身份、文件清单与SHA、粒度/结构配置、质量验收状态、构建链索引 | 新增可交付内容时同步更新；“构建完成”不能写成“质量已通过” |
| `construction/` | 本场景实际消费的输入/中间数据和必要来源信息 | 只留数据工件与小型追溯索引；不放程序或验收快照 |

**TopologyMap的JSON排版。** ScanNet-SG的`TopologyMap.write_to_json()`以`json.dumps(..., indent=4)`输出多行可读JSON。RealSG当前通用`frontend_export.py`同样以4空格缩进写出用户交付的`topology_map.json`；摘要、缓存、哈希清单等机器侧JSON可以使用紧凑编码，但不可把这种内部编码误用到最终拓扑图。历史A3的`run_v7/v8/predicted/native/topology_map.json`与先前候选包均是535,042字节单行紧凑JSON，这是已查明的旧构建格式缺陷；不代表ScanNet-SG格式本来就是单行。下一次重新导出应通过通用pretty writer生成，运行ScanNet-SG原生reader读回，并校验节点、实例ID、点数和PLY配对SHA；不能只把旧文件手工换行后宣称格式修复，因为那会破坏原阶段冻结SHA和证据绑定。

**construction中的数据按用途理解。** 当前A3示例`construction/build/`有2,381个文件、约0.855 GB，来自多个自动阶段，并不代表用户需要手工执行2,381步。

| 数据组 | 代表内容 | 在建图中的作用 |
|---|---|---|
| `input/`及场景输入索引 | 标定、capture/sampling描述和build帧清单 | 说明哪些相机帧进入建图，以及坐标/深度约定 |
| `raw/`、`adopted_inputs/`、`referenced_inputs/` | 实际参与建图的原始build帧、被消费的父阶段数据及映射 | 让输入A和复用数据实体可追溯；不得带入无关/留出帧或失效链接 |
| `build/source/`、`source_oriented/`、`superpoints` | 融合实测source、颜色/几何行表、法线方向证据及点级分组 | 后续mask投影与MV3DIS依赖的几何基底 |
| `build/amg/`、`build/segmentation/` | 每帧无类别SAM2 AMG候选、MV3DIS owner及其mask lineage | 当前owner只由AMG候选与MV3DIS产生；旧`gpt_cache/cache_tags/named_masks`不属于当前run |
| `build/segmentation/` | MV3DIS几何输入、proposal、最终owner/instance labels及必要trace | 说明source点怎样归到实例；只留下游消费或解释owner所需的数据 |
| `build/prepared/`、`targets/` | mask与区域支持/可见性、query plan、目标请求图及模型回答 | 解释区域的命名依据；区分模型弃权与请求失败 |
| `build/finished/`、`v8/` | 归约后的属性/名称、文本与视觉特征、联合解释及native导出输入 | 连接几何区域与最终ScanNet-SG节点/特征 |
| `build/execution/`与产品索引 | 每阶段少量参数、worker标识、输入/输出SHA及包内位置 | 追溯计算关系；不保存冗长测试输出、源码副本或完整诊断快照 |

同一数据被多个阶段消费时，在成品中只保存一份并从索引引用。不同语义的native中间结果可以保留；若只是相同文件的重复副本且没有独立消费关系，应合并为一个实体并记录多条引用。

**当前成品及清理状态。** 本轮仅清理指定产品中的`construction/build/`：删除16个验收/诊断快照（原件与同SHA校验记录仍在冻结run_v7），其余build数据保留；该目录现在有2,365个文件、约0.852 GB，检查类快照为0。`construction/`中的其他目录和其他build目录未改动。产品仍未达到data-only约定：`construction/code/`有40个源码副本，`construction/adopted_inputs/`另有39个源码副本，共79个；这些不属于扫描数据成果，后续须按获准范围单独清理。当前产品索引已删除16条对应文件项，并把这些检查材料记录为“保留在冻结运行档案、从产品包排除”。

**以后增加对象丰富度时的维护方式。** 粒度是几何/实体层级，不等于命名阈值、点数阈值或墙面显示选项。每个真正验证的粒度都作为成对结果登记：

```text
levels/<level_id>/
  instance_cloud.ply
  topology_map.json
  level.json                 # 粒度定义、生成策略、父子映射、输入与SHA、验收状态
```

`product.json`维护`levels[]`：记录每个level的含义、算法/参数、source行或父子对象映射、点数/对象数、配对文件SHA和质量验收状态。自然RGB source、原始帧、共享GPT缓存和通用mask只保留一份；只为粒度特有且实际消费的owner、部件/区域关系、映射与导出结果增加数据。新增部件粒度时，必须说明父对象如何拆分、子对象如何覆盖/保留residual、拓扑关系如何继承或重算；不能只多生成一个PLY而不更新对应图和映射。

墙体包含策略（如`full`与证据支持的`objects`视图）与对象/部件粒度正交，必须独立记录，不能伪装成另一种粒度。扩展至同环境多次扫描时，每次扫描复用同一单扫描成品结构，环境根索引再记录扫描间匹配；仅在匹配实际完成后交付匹配文件。

**每次打包的检查规则。** 候选文件分类为：最终可视化结果、实际消费的输入/中间数据、小型追溯记录、验收/诊断材料、程序/权重/环境、未消费或重复数据。只允许前三类进入场景包；每项中间数据必须能指向成功构建链中的A→B关系，或说明它支撑哪个最终字段。扩展名白名单只能拦截源码，不能替代数据用途审查。

**一次性检查代码的生命周期。** 只为某次验收/排查编写的脚本应放在D盘Codex工作区等仓库外的临时位置，并在文件头显式标记“检验专用，禁止进入建图成品”；检查结果记录完就删除脚本和纯诊断输出，不能长期留在主仓库或成品中。对建图时始终必须执行的输入完整性校验、schema校验、哈希绑定、输出配对检查和失败阻断，不属于一次性检验脚本：它们是通用构建契约，应作为最小必要逻辑留在主流程，保证每次用户单命令运行都有相同安全门。失败/临时尝试的脚本与数据不得混同于用户成品。

### 4.1 点质量侧表接口（audit-only基础实现已首跑）

已新增 `scannet/script/realsg/noise_evidence.py` 与 `scannet/script/realsg/tools/run_source_quality.py`，另有必要合成反例检查。以下是当前职责接口；检测性／frame健康代理尚未自动计算，仅接受显式政策门，unknown阻止负证。

```python
inspect_quality_inputs(source_manifest, owner_path, groups_path, policy) -> InputContract  # runner
build_lineage(raw, source_points, frames, groups) -> Lineage
score_local_geometry(points, policy, chunk_size) -> LocalScores
collect_depth_evidence(candidate_rows, contract, lineage, local_scores, policy) -> Evidence
# Evidence保存显式policy gate状态、帧明细和group归约；代理本身尚未计算
# policy 控制全部判据，owner 不进入判噪公式
decide_quality(lineage, local_scores, evidence, policy) -> PointQuality
write_quality_sidecar(result, contract, fresh_output_dir) -> Summary  # runner；main另写receipt

python -m realsg.tools.run_source_quality --source-manifest PATH --owner PATH \
  --groups PATH --policy PATH --mode audit_only --output NEW_DIR
```

**当前已实现和后续接口的边界。** 上述 `inspect_quality_inputs`、`build_lineage`、`score_local_geometry`、`collect_depth_evidence`、`decide_quality` 与 `write_quality_sidecar` 已存在并用于 cf audit-only 首跑。误差预算、可检测性、frame health 和静态门目前由 policy 显式提供；尚未校准、自动估计或通过真实数据认证。下一阶段拟先补独立可测试的前置接口，不能以默认 `pass` 绕过：

```python
fit_sensor_error_profile(calibration_manifest, fit_policy) -> ErrorProfile
validate_sensor_error_profile(profile, heldout_manifest, coverage_policy) -> ErrorProfileReceipt
evaluate_frame_health(source_bundle, stable_reference_rows, profile, policy) -> FrameHealth
evaluate_detectability(source_bundle, raw_lineage, candidate_rows, policy) -> Detectability
run_quality_audit(source_bundle, ownership, view_groups, error_profile,
                  frame_health, detectability, policy) -> PointQualitySidecar

# 只有审计政策与独立验证门通过后，另行建立可逆派生物；当前未实现。
build_quality_variant(source_bundle, ownership, point_quality,
                      accepted_statuses, policy) -> DerivedNativeBundle

# 可选几何修整接口的唯一约定见§4.2；当前未实现。
```

`ErrorProfile` 必须声明设备/模式、距离与角度适用域、拟合/验证样本来源、误差定义、置信／覆盖语义和 SHA；越出适用域一律 `unknown`。统计分位数不能填入要求硬上界的字段。`FrameHealth` 只使用预先冻结的稳定参考测量估算逐帧覆盖率与残差分布；不允许用被检候选点自证该帧健康。`Detectability` 返回 `pass/fail/unknown` 及像素足迹、连通面积、横向宽度、边界距离等证据；细线、遮挡边界、反光／透明不确定区域不能仅因邻域稀疏判成可检测。两者未通过时禁止产生有效负票。

`build_quality_variant` 若将来实施，只在**新的输出目录**生成带显式 `quarantined_source_rows` 的派生物；质量状态与owner归属分开，不能把转为residual当作去噪。原source/owner保持完整；正式导出若选择子集，另存行/ID映射并重算受影响几何。测量隔离与§4.2表面滤波是独立实验，后者不以先完成自由空间硬界或隔离为前提；两者都不能回写原bundle。

**输入。** 从 `realsg_shared_geometry_v1` source manifest 解析 source/raw、K、depth scale/type、pose convention、frame 表及 depth/pose 资产；owner 只用于按对象／residual 分层统计；首版限定 native `ownership.npz`，policy 显式绑定 `owner_expected_sha256/source_geometry_sha256/id_namespace`，并核对原生 provenance/receipt，不仅凭N行推断同源。groups 显式传入，绑定相同 source/frame-table SHA，覆盖每个 build frame 一次，禁止动态改变分组。官方实例／对应等标注 GT、额外未声明帧、holdout 和 GPT 不进入该诊断；声明内原始 RGB-D/pose 是必要测量输入；12 holdout 继续封闭，后续独立评价另冻结政策。

**检查。** 校验声明 SHA、米制／光轴 Z／c2w、K/尺寸、rigid pose、raw frame/uv/map 范围、source 有限且 raw→source 全覆盖、每个 source 至少一成员、owner N 行映射唯一覆盖同一 source。核验质心与 raw 成员均值在声明浮点容差内；不匹配则停止而非自动重排。raw 与 source 的未知值不硬填；不支持标定或资产错配为输入错误，误差预算缺失是可记录的 unverified，不静默拒掉整场数据。

cf 首个设计输入来自`datasets/scannet-sg-processed/frontend_adapter_pilot/a2_density_20261104/frames60_voxel010_oriented/source_manifest.json`、`datasets/scannet-sg-processed/frontend_adapter_pilot/a2_naming_v8_20261106/run_v1/predicted/native/ownership.npz`及`datasets/scannet-sg-processed/frontend_adapter_pilot/a2_full_scene_v7_20261106/run_v1/prepared/view_groups.json`：source有651,278行，raw有1,586,660行；这些路径只描述当时的研究样本，通用runner不得硬编码。

| policy 字段组 | 首版约定 | 缺失时 |
|---|---|---|
| schema/mode | `realsg_point_quality_v1` / `audit_only`；其他 mode 拒绝 | 输入错误 |
| local | 1cm source；半径0.03/0.06m、邻居小于3/8，排自身；仅开发提名 | 显式政策必填，不由文件名猜 |
| groups/budget | 固定组表；来源整组排除；2外部矛盾组、0外部可能支持；来源≥2保护 | 组缺失／重复／错帧为输入错误 |
| uncertainty | source空间、当前pose／米制标定、K像素足迹、depth误差函数及来源/适用域 | `unknown`；无有效负证，不能产生 suspect |
| boundary/detectability | 明确窗口、连通/深度跳变、面状支持面积与宽度、边缘裕量、传感器足迹；当前参数待开发核定 | `unknown`；阻止 suspect |
| frame_health/static | 固定非候选诊断样本、可比较率/残差门、帧可信与运动不确定状态 | 未知帧不供负证 |
| execution | KD-tree计数、candidate chunk、depth逐帧读取；先建CSR，不建N×帧常驻矩阵 | 资源不足报错，不悄悄降密或跳帧 |

输出写新目录；收据前后核对原输入摘要：

```text
quality_manifest.json           # 输入/代码/policy/groups SHA、字段单位、状态码及限制
lineage.npz                    # CSR: source_indptr, raw_row_ids；来源frame/group索引
point_quality.npz              # N行，行序与source一致
  source_row_id[N]              # int64 = arange(N)
  status[N], reason_bits[N]     # uint8 / uint32；枚举字典写manifest
  valid_bits[N]                # uint32；逐证据有效位与定义写manifest
  local_n03[N], local_n06[N], raw_max_radius_m[N]
  source_group_count[N], evaluated[N]
  external_overlap_groups[N], external_free_space_groups[N]
  external_occluded_groups[N], external_invalid_groups[N]
active_source_rows.npy          # audit_only恒为全部N行
candidate_source_rows.npy       # 恰为where(status == suspect)，不是applied rows
local_nomination_rows.npy       # L=1；包括protected/unverified，避免只展示疑似成功者
evidence_shards/                # 候选×帧，chunk流式；完整group归约与阻塞原因
completion_receipt.json         # 完整覆盖/分区、统计、输入不变、退出状态
```

邻域与组计数固定 int32，`evaluated` 为 bool，radius 为 float64。未评估 evidence count 用 -1，radius 等未计算量用 NaN＋valid/evaluated；0 只表示确实评估后为0。`evaluated` 表示已尝试跨帧证据，不保证预算已知；各证据 valid 由 `valid_bits` 单列（local/lineage/overlap/free_space/occlusion等）；无有效负证时不把unknown的0票解读为已完成反证。reason bits 至少覆盖 local、multi_source、overlap、free_space、occluded、boundary/thin、budget_unknown、frame_untrusted、motion_or_inconsistent 和 insufficient_groups。组可能含多种帧状态，各组计数不要求相加等于外部组总数；负票按§3.5.3互斥归约。

每条候选明细含 source row、raw贡献索引、frame/group、来源排除标志、Q/z区间、深度上下界、预算 provenance、gate/证据状态及 reason。无需把全部约3900万点帧组合建成 Python 字典；只有局部候选做重投影，未提名行明确 retained/unevaluated。

**兼容边界。** 完整 native 仍权威。当前 `frontend_export.export_native_frontend` 会重新分配 native ID，并保存全 source、`export_to_source_row=arange(N)`；不能把过滤子集直接喂进去而声称旧 ID/UID 不变。首版不调用它、不改 topology/OBB/名称/视觉特征、不自动接 viewer。未来真正 clean-native 必须新建 bundle、显式 source 行映射与旧新ID映射，重算 point_count/OBB 和受影响的属性证据；原 bundle 保留。

**复用边界。** source资产与坐标约定由 `scan_input.py`、`frontends/mv3dis_prepare_source.py` 和 `frontend_contract.py` 维护，跨帧固定分组复用 `entity_incidence.build_view_groups`。命名补证中的投影支持、固定容差和 owner竞争条件并非测量噪声模型，不能直接充当判噪器；判噪必须另按§3.5的测量矛盾和不确定性条件判断，不得通过更改命名或分割函数影响已冻结结果。

### 4.2 几何修整与离群审计接口（ROI核心与runner已实现，导出／删除后置）

本节是职责接口契约；公式和方法取舍见§3.5.6，执行顺序见§3.5.7。ROI表面滤波核心、raw evidence与runner已实现；真实run仅走到准入诊断，三步长均identity。逻辑接口未必为同名Python函数；实现见本项冻结源码。

以下为逻辑职责接口；`surface_filter.py`/`surface_evidence.py`已实现对应纯函数，runner串起输入/ROI/sidecar。`materialize_clean_geometry`及measurement removal仍未实现，清洗成品和质量改善均未验证。所有输入按 source 行顺序绑定并校验 SHA；所有产物写入新目录。

```python
audit_point_evidence(
    source_manifest, owner_path, groups_path, audit_policy
) -> EvidenceSidecar

validate_surface_pilot_inputs(source_bundle, ownership, pilot_manifest, mask_manifest, mask_lineage, policy) -> PilotContract
fit_plane_noise_profile(depth_frames, plane_roi_manifest, calibration_policy) -> EmpiricalNoiseProfile  # no GT
validate_plane_noise_profile(profile, validation_build_groups, coverage_policy) -> ValidatedProfile  # 含ProfileReceipt与通过层
build_boundary_evidence(source_bundle, ownership, mask_manifest, mask_lineage, pilot_contract, validated_profile, policy) -> BoundaryEvidence
build_surface_neighborhoods(source_bundle, ownership, boundary_evidence, validated_profile, pilot_contract, policy) -> CompatibleNeighbors
estimate_normals(points, compatible_neighbors, policy) -> NormalField
summarize_surface_coverage(points, pilot_contract, compatible_neighbors, normals, validated_profile, policy) -> CoverageReceipt
propose_surface_filter(points, normals, compatible_neighbors, validated_profile, pilot_contract, coverage_receipt, policy) -> FilterProposal
evaluate_surface_proposal(proposal, frozen_reference_planes, protection_rois, evaluation_policy) -> PairedEvaluation
write_filter_sidecar(source_manifest, owner, proposal, fresh_output_dir) -> Receipt
materialize_clean_geometry(native_bundle, filter_sidecar, output_dir) -> CleanBundle

propose_measurement_removal(
    evidence_sidecar, removal_policy
) -> RemovalProposal
```

- `audit_point_evidence` 沿用 §4.1 的只读测量证据；输出逐点／逐帧的 overlap、free-space、occlusion、boundary、budget 和 health 状态。不写 XYZ、不写 owner，也不把 `suspect` 解释成已确证噪声。
- `fit_plane_noise_profile`／`validate_plane_noise_profile`用预先标注的稳定depth平面ROI按frame/session留出，输出MAD经验尺度、残差分布和coverage；它只初始化 bilateral kernel，不能作为hard-bound输入。无独立分组或域外profile为unknown。
- `PilotContract`必须含actual target行/support halo与对应raw-depth多边形、native ID↔region/mask lineage显式映射、fit/validation组、mask UID/资产与全部坐标映射SHA、单位及资源预算；缺字段停止，不能用cf硬编码或空清单冒充冻结。`ValidatedProfile`绑定fit/validation manifest SHA、ProfileReceipt及通过层，下游不得接收裸未验证profile。`BoundaryEvidence`显式区分depth与RGB域、原mask/lineage/owner对应、局部raw平面、距离/角度层、逐source核尺度及valid/reason；`CompatibleNeighbors`保存最大2r的CSR及米制距离，从中筛两个尺度。
- 已实现的核心 `estimate_normals`／`propose_surface_filter` 按§3.5.6–§3.5.7产生ROI限定的Digne-inspired sidecar；`CoverageReceipt`先核两尺度和有效核支持。边界未知/支持退化/低有效覆盖不强行位移；质量评价须消费冻结参考，不重拟滤后点自证。owner=0不等于噪声。
- `materialize_clean_geometry`仅为后续新bundle接口，首个ROI实验不调用。派生XYZ通常不再等于raw成员均值，故必须新schema `realsg_derived_geometry_v1`，绑定parent manifest/source/owner SHA、filter SHA、derived geometry SHA、parent_source_row_id、parent UID及新run/geometry/region UID；raw只作原测量witness，不改称滤后坐标的精确生成观测。不能复制`realsg_shared_geometry_v1`改一个SHA，现有audit runner的raw质心硬检查也不能为它绕过；父source继续作审计输入，派生物用独立validator。
- 新bundle重算位置/OBB、坐标依赖的空间关系与显示法线；原source中的normals不能静默复制成新估计法线，无可靠新法线须显式invalid并声明显示策略。owner/名称/embedding仅沿用、语义不重认证；observations的旧投影也只能指向parent。native ID若重排必须给完整parent→derived映射，不能假定现exporter保留ID。行仍全N，原输入只读。
- `propose_measurement_removal` 与表面滤波完全独立。仅当误差包络、帧健康、静态和可检测性门均有适用域内的验证证据时才可产生 removal proposal；现有 cf unknown 预算不满足该条件，故只能返回空 proposal 和阻塞原因。任何后续应用必须由单独批准的 profile 写新 bundle，并同时保存 `old_to_new_source_row`、`old_to_new_native_id` 和未删明细；不能复用 bilateral 的位移场伪装删除判据。

`FilterProposal` 的最小字段：

```text
filter_manifest.json
  schema / method / policy_sha256 / source_geometry_sha256 / owner_sha256
  observation_manifest_sha256 / row_order / units / software_revision
  neighborhood_policy_sha256 / pilot_manifest_sha256 / empirical_profile_sha256
  mask_manifest_sha256 / mask_lineage_sha256 / boundary_evidence_sha256
  fit_groups_sha256 / validation_groups_sha256 / quality_thresholds_status
  reason_bit_definitions / status_definitions / parameter_values
surface_filter.npz
  source_row_id[N] int64
  xyz_input[N,3] float32
  xyz_filtered[N,3] float32
  displacement[N,3] float32
  normal[N,3] float32
  normal_valid[N] bool
  eigenvalues[N,2,3] float64  # radius r/2r，降序
  normal_scale_angle_rad[N] float32
  neighbor_count[N,2] int32  # r与2r
  target_mask[N] bool / halo_mask[N] bool
  weight_sum[N] float64 / weight_square_sum[N] float64 / effective_neighbor_count[N] float32
  status[N] uint8       # unchanged_invalid_support | unchanged_zero_step | filtered
  valid_bits[N] uint32   # normal, neighborhood, boundary, finite_output
  reason_bits[N] uint32  # ROI外、halo、退化、边界、profile未知、超位移、非有限等
neighborhood.npz
  indptr[N+1] int64 / neighbor_source_row_ids[M] int64 / distance_m[M] float32
  # 最大2r相容邻域；r由distance筛选，manifest记录阈值和共同frame证据
coverage_receipt.json / paired_evaluation.json
  per_gate_counts / roi_denominators / effective_support / frozen_reference_sha256
completion_receipt.json
  full_row_coverage / finite_output / displacement_summary / input_hashes_unchanged
```

`xyz_filtered` 是实验提案，不是新的权威 source。必须覆盖全部N行且 `source_row_id=arange(N)`；无效/unknown行位移严格为0、输出逐值等于输入，全部XYZ输出有限。displacement定义为保存精度下的 `xyz_filtered-xyz_input`，0步组必须与原source逐值一致；诊断未定义量用valid位+NaN表达，不把NaN传入XYZ。输出必须对齐原始 source 行；native PLY、topology、owner、名称和特征不因写出 sidecar 而改变。若后续选择生成新的正式 bundle，必须重算依赖坐标的派生量并明确沿用属性的来源和限制。测量删除另用 sparse keep mask 及显式行映射，不复用 `FilterProposal` schema。

## 5. 静态匹配依据与后续跨扫描模型

### 已有五扫：能匹配，但覆盖低

老师提供的 ScanNet-SG 两场景五扫包含预制图和实例云，不含完整 RGB-D/逐帧 pose，已做四对条件静态基线。同环境来自交付scan ID及用户陈述；物体不变是算法假设，尚未用原RGB独立核实。teacher visual256仅共享交付空间声明，具体层来源与权重SHA未核实，不能当作已认证的同模型特征。几何路线为 FPFH→RANSAC→鲁棒 ICP 估计整体变换，再按双向实例覆盖、中心/范围及有效语义生成候选。给定估计 T：

$$
a_{ij}=|P_i|^{-1}\sum_{p\in P_i}\mathbf1[d(Tp,Q_j)\le\epsilon],\quad
b_{ij}=|Q_j|^{-1}\sum_{q\in Q_j}\mathbf1[d(q,TP_i)\le\epsilon],\quad
C_{ij}=\frac{2a_{ij}b_{ij}}{a_{ij}+b_{ij}}.
$$

分母全零时 C=0。双向覆盖减少小片段被大对象单向包含，但不是正确身份保证。现有分数对可用项归一加权，覆盖/中心/范围/语义权重为 0.60/0.20/0.10/0.10；missing 项不填零。冻结候选硬门为点距离0.08m、a和b分别≥0.20、中心≤0.50m、范围比≥0.30、score≥0.55；不是调和覆盖C≥0.20。变换与margin阈值亦是工程策略，完整值以冻结plan为准。

分配使用带显式 unmatched 的部分一对一优化：

$$
\max_{X,U,V}\sum_{(i,j)\in E}S_{ij}X_{ij}+\lambda_s\sum_iU_i+\lambda_t\sum_jV_j,
\qquad\sum_jX_{ij}+U_i=1,\quad\sum_iX_{ij}+V_j=1,
\quad X,U,V\in\{0,1\}.
$$

逐边禁用后的最优差表示当前有限候选下的歧义，不是身份概率。对象欠分割与 set-valued GT 另列，不强迫所有对象硬配齐。

四对几何提案共23个：21个已标注对应正确，2个因GT未知保持未知；现有GT表中有62个正对应，几何提案覆盖21/62（33.9%）。特征MNN命中6/62（9.7%）。21/21只描述已标注候选，不能称总体100%准确；62是相关扫描对中的对应数，不是独立实物样本数。该pilot涉及两个环境、五次扫描；输入来自教师交付的ScanNet-SG扫描对。预测先冻结，再读取GT评价，未调阈值、未重算预测；可用GT端点覆盖约0.71–1.00，因此召回分母不完整。这些场景已用于诊断，不能再称独立留出。预测算法是项目内几何基线和特征MNN，不是官方OpenSGA模型复现。

### OpenSGA 与 OASIS 的采用边界

OpenSGA 的早期实例属性、图内距离编码和带未匹配对应有参考价值；本地 `matching/opensga_adapter.py` 有论文衍生组件及描述符基线，未取得核实兼容的完整已训练 checkpoint，**不称官方模型复现**。query256 与旧 ROI256 分布不同，768D 源文本也不截成384D；需要用真实模型旁路重编码并保留来源。

OASIS-Map 后续借鉴原图 patch 对应与 mask 支持。其双向最近邻采用**前向／后向并集**，不是 mutual 交集。若以 $\mathcal C_{\to},\mathcal C_{\leftarrow}$ 表示两向链接：

$$
\mathcal C=\mathcal C_{\to}\cup\mathcal C_{\leftarrow},\qquad
L_{ij}=|\mathcal C\cap(M_i\times M_j)|.
$$

$L_{ij}$ 是链接条数，不是唯一 patch 覆盖或概率；后续 policy 还需分别记录端点覆盖、余弦、相机预算和竞争。当前不把未实施后端写成已运行。OASIS 预设外部公共米制位姿；本项目必须声明公共对齐来源，官方对齐若用于条件评价须单列，不能冒称自主估计。

变化重扫中，背景整体配准与对象运动分开：移动物体不因偏离背景位置就被否定身份；相同椅子等存在置换对称时保留 ambiguous。跨扫只先发布 proposal，不立即融合点云或永久合并。

### 多次扫描怎样整合（计划）

采用 `environment → entity → state → observation`：entity 是有证据的持久身份，state 是某次状态，observation 保留 scan-local 几何、名称和原始观测。当前未实现完整历史主图。

先提供公共视角的并排／叠加视图，再显示 matched、uncertain、only-observed-in-A/B 和有证据的 moved；未见不能直接标 removed。保留原 scan 颜色、对象 ID 和证据跳转。只有身份、对齐和局部误差均允许时才讨论融合几何；多扫对比无需先把所有点云硬拼成一张。

## 6. 下一步顺序与构建检验计划

### 当前顺序

1. **先完成窗户局部数据核验，再目视验收634d11cd AMG-only成品。** 把窗区异常source点映回原始帧/像素；查看RGB/instance颜色/topology对应、窗前保护物、区域混合与碎裂。
2. **MapAnything少输入端口：** §6.1接口设计仍待M0/M1工程实现与验收；不与当前已完成的RGB-D AMG-only成品混为一个实验。
3. **更换环境继续A3质量检验。** 下次先选对象较丰富、覆盖可核查且至少3次扫描的环境，只构建一次扫描。ScanNet/ScanNet-SG等可作为候选，先核本地可用数据和真实多扫关系，再确定数据集，不从当前场景推断整个3RScan都不适用。对照完整RGB，检查完整度、混区、碎裂和误名；通过后再进入单扫与匹配接入。
4. **核实匹配输入与B1漏配归因，再固定少量改进。** 优先补统一视觉特征的设计及证据覆盖，不把缺向量区域用名字硬匹配；先静态重扫、再变化重扫。暂不下载当前环境其余4扫；多扫身份稳定后才做差异整合与A4物理层级。
5. **降噪保持暂停。** 只保留§3.5/§4.1–4.2的通用数学和接口；当前没有降噪收益，不是A3前置。
6. **窗户方向离群点专项核查：** 先将异常source点沿raw lineage映回帧/像素，分清玻璃候选、窗框与窗前保护区；再核验pane几何及其是否为本扫描范围边界。冻结ROI后对照raw、confidence-only与三态范围判定；验收通过前不改全流程、不启动付费全场重建。VGGT-SLAM只作位姿对照。

### 已有必要对照与诊断结论

| 项目 | 能保留的事实 | 证据与限制 |
|---|---|---|
| cf点质量audit | 651,278行全部保留；1,475个局部提名，其中1,474未验证、1个受多来源保护、0个被判为suspect或隔离；未改scene graph | 证据保存在`datasets/research_records/source_quality_pilot_20261107/run_v1/audit/summary.json`。误差预算、检测性与帧健康未知，不能称去噪 |
| cf ROI滤波pilot | 真实准入未过；identity、0.25与1.0三种强度均实际位移0、删点0，不应用到scene graph | 完整记录在`datasets/research_records/surface_filter_pilot_20261107/run_v2/pilot/completion_receipt.json`。没有质量提升证据，后续应先归因而不是放宽门限 |
| ScanNet-SG原链路 | 同60构建帧；官方raw为14对象/19,473点，官方post-filter为14对象/17,775点；本项目为116区/632,828 assigned点 | 配对对照完整资产位于`datasets/research_records/scannetsg_original_cf_20261107/comparison_v2/`。相机、点尺寸和裁剪条件有固定收据；官方2/5cm过滤与本项目1cm不同，点数不能证明谁更正确 |

单次诊断的逐门数值、尝试历史、冻结policy与原稿在外部有效运行记录里；本报告保留方法、接口、采用结果和下一步，不再逐次扩充小实验段落。

### A3完整构建协议与结果（已完成）

**0988ea78旧路线记录。** 该独立扫描有429组原始帧，当时每3帧取一帧并留出12帧，131帧build；source约784,211点、48个owner。旧run_v7使用逐帧GPT/cache_tags和GroundingDINO/SAM2具名mask补入AMG后再进MV3DIS，后接owner区域GPT、consensus、joint与原生导出。旧run预测名47/48、严格支持名26/48、视觉256覆盖24/48；这些是该旧owner切分上的输出覆盖，不是准确率，也不能与本轮634d11cd的384维新特征作直接指标对照。用户目视指出墙面过多、对象呈现不足，故旧成品不是质量通过样例。holdout与GT均未参与该次生成。

**当前入口。** 新的完整RGB-D单扫执行AMG-only流程，固定采样策略、提示词/校准配置和每阶段worker哈希。当前634d11cd产物及实跑收据已列在本节开头；本轮的下一步是用户查看成品并对冲突region作纯度归因。MapAnything端口仍是设计/接口计划，尚未实现。

### 第三步：B1/B2 静态漏配归因与最小改进

用已冻结五扫四对结果，为每个可评价漏配记录：无共同可见几何、配准不准、分割/范围不一致、候选门限、特征缺失/空间不兼容、分配竞争或 GT 本身不确定；2 个未知候选保持未知。该归因可独立于单扫做，但后续调参用这两环境时不再称盲测。

依据主要漏配原因，只改必要环节，先在报告冻结数学、特征空间和接口，再写代码。若主要缺原图 patch 支持，先盘点输入；五扫预制包不能凭空运行完整 OASIS 原图后端。统一视觉特征另建 sidecar，禁止把 query/ROI/dense 混成一个空间。

### 第四步：B3/B4 接入合格单扫，先静态，再变化重扫

在新的静态重复扫描对检验配准、候选覆盖、错配和 ambiguous/unmatched，必要时进行独立人工对应核查。静态可用后再迁移 3RScan 移动物体；名称只提供软支持，不能以同名自动共享永久身份，也不能把位置改变直接当新物体。

### 第五步：B5 多扫比较；A4 粒度随后

先做统一视角的点云＋匹配线及差异显示，保留每扫原几何和局部 ID。身份可靠后实现 entity/state/observation 的多扫结构；物理部件与粒度合并另做计划。用户已明确“先把名字搞出来，粒度后续”，本轮不跨入该范围。

### 后置方向及必要数学约束

- **物理层级：** part_of 与空间邻近分开；候选父需二维定位/多视角几何证据，允许 unknown、并列和单扫范围变化。每扫父边应无环，粒度 cut 对实测支持保持互斥守恒，不把几何 patch 自动叫部件。
- **状态复用：** 身份相同不等于状态不变。变换后差异加误差上界在容差内才可称等效；整组最大差异受控，避免相邻复用产生链式漂移。状态复用与几何融合用不同误差预算。
- **空间关系：** 仅方位和接触，不开展功能因果。接触依赖有限观测和局部误差，没看到相接面不能确认不存在接触。历史总图不能伪造不同扫描对象的同时共现关系。
- **少输入几何端口：** 用户已确定优先设计MapAnything补齐缺失深度／位姿／内参，再进入现有RealSG主流程，开发规范见§6.1。当前完整RGB-D路线继续使用给定几何；MapAnything端口尚未实施。扫描内轨迹与跨扫描刚体对齐分开；VGGT-SLAM的长序列子图优化后置，不据弱视差或少帧预测承诺几何正确。

### 6.1 MapAnything 少输入几何端口：数学与代码开发参照（设计完成，待实现验证）

**用户目标与当前状态。** 同一公开入口接受RGB、RGB＋已知内参、RGB＋深度但缺位姿、RGB＋位姿但缺深度，以及通过校验的部分几何输入；端口输出完整相机数据，再走当前AMG-only、MV3DIS、owner语义/视觉及ScanNet-SG导出。它是输入几何适配器，不另建分割／命名分支。入口默认`geometry_backend=auto`：可信完整RGB-D直通，缺失几何自动调用MapAnything；`provided`和`mapanything`保留为可选强制策略。该自动路由是2026-11-11用户补充要求，取代早前“必须显式选择MapAnything”的设计。开发前设计核对不能保证所有场景的重建质量，也不能保证当前8GB显存可一次处理69帧；用后述验收门决定是否可发布。本文所有函数和新CLI均为**拟实现接口**，不是当前可运行命令。

```text
原始RGB序列＋可选内参／注册深度／相机位姿
  → 发现和冻结帧ID、采样、build/holdout、可用模态、原始文件SHA
  → geometry_backend=auto：逐帧检查可用模态，选择完整几何直通或MapAnything补齐
    （可选provided／mapanything强制策略）
  → 一致的RGB／轴向深度／逐帧K／OpenCV cam2world／有效性与来源
  → validate_capture：工程契约通过，几何筛查可用
  → 现有RealSG主流程（1cm source → AMG → MV3DIS → owner语义/视觉 → native）
  → RGB参照、实例点云、topology_map、可视化配置及实际构建数据
```

#### 6.1.1 原论文和官方API：本次实际核对依据

核对MapAnything论文arXiv **2509.13414v3（2026-01-23）**的§3、§5与Table S.1，以及官方仓库提交 **`3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9`** 的下列文件（2026-11-11读取；开发需固定同一提交与模型revision，不追随浮动main）：

| 原始来源 | 本设计依赖的事实或约束 |
|---|---|
| [MapAnything 原论文](https://arxiv.org/html/2509.13414v3) | 多视图及可选几何输入、分解预测射线／深度／位姿／度量尺度；位姿相对于首视图；几何输入的噪声／不确定性没有被显式充分建模，更多输入不构成必然更准确的保证 |
| [官方 README（固定提交）](https://github.com/facebookresearch/map-anything/blob/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9/README.md) | `MapAnything.from_pretrained`、`preprocess_inputs`、`model.infer`；OpenCV右／下／前的cam2world；输出`depth_z`与`depth_along_ray`不同；深度输入要求标定，任意帧输入pose时首视图也必须有pose |
| [官方 image.py](https://github.com/facebookresearch/map-anything/blob/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9/mapanything/utils/image.py) | 统一resize/crop、同步处理RGB／depth／K；`preprocess_inputs`会加入batch维，不能按原始尺寸直接解释预测图 |
| [官方 inference.py](https://github.com/facebookresearch/map-anything/blob/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9/mapanything/utils/inference.py) | `validate_input_views_for_inference`、`preprocess_input_views_for_inference`和`postprocess_model_outputs_for_inference`；`depth_z=pts3d_cam[...,2]`、从预测射线恢复pinhole K、从姿态分量生成4×4矩阵；输入先验不等于输出被硬约束为原值 |
| [官方 model.py](https://github.com/facebookresearch/map-anything/blob/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9/mapanything/models/mapanything/model.py) | `infer`的混合精度、dense-head内存选项和mask开关；`forward`依然联合处理视图，`minibatch_size=1`不等于把每帧独立推理后可直接拼合 |

上述四个源码／说明文件的SHA256，按表中README、image.py、inference.py、model.py的顺序为：

```text
2532f640e6cbf3f62391202da2f4a97e56db47f4702eb8010b1982ae305cce6a
594f60e7fb868b85736a3c71b16e2b2cdc0503285ccd109a35ab5ac4ad898724
1b3539992a4c4bf83eae5514a4aba26da7cf0e8ae2804428a165715f0edcb7f7
cf6b496f973b9605a78c22165ed3a7620814eebf3ff84c3b0144fdc19b90620f
```

采用预训练通用模型做推理，不开展本项目训练／场景微调；这与“不需要重新训练、希望泛化”的目标一致，但不能说完全不使用预训练权重。模型ID、模型revision与权重SHA在正式运行前确定；本轮没有下载权重或安装新环境。

#### 6.1.2 统一几何量、深度与坐标的数学契约

用$i$表示帧，$u=(u_x,u_y)$为预测画布像素，$\tilde u=(u_x,u_y,1)^T$。API输出预测轴向深度$\hat z_i$、单位射线$\hat r_i$、相机到预测世界的$\hat T_i=(\hat R_i,\hat t_i)$。输出已经应用`metric_scaling_factor`，**不再乘一次**。若只有沿射线深度$d_i$，则先转为光轴深度：

$$
\hat z_i(u)=d_i(u)\hat r_{i,z}(u),\qquad
X_i^{\rm ray}(u)=d_i(u)\hat r_i(u),\qquad
X_i^{K}(u)=\hat z_i(u)\hat K_i^{-1}\tilde u.
$$

RealSG下游只接收轴向深度和pinhole K。官方从预测射线拟合K，并不自动保证逐像素射线恰好等于该K反投影；必须记录有效像素上的$\|X_i^{\rm ray}-X_i^K\|$和投影像素误差的分位数。超出冻结兼容预算时停止发布，不能同时用预测pointmap做source、用另一个K/depth做mask投影。正式source统一由**交付的K、编码深度与pose**重新反投影；官方pointmap仅供一致性核对，不是第二套权威几何。

若有已知世界位姿，先选一个本来就有可信pose的build帧$r$为模型首视图，并输入相对位姿；保存模型顺序与原帧ID的双射，输出再恢复原顺序：

$$
T_i^{r}=(T_r^{W})^{-1}T_i^{W},\qquad
G=(\hat T_r)^{-1},\qquad
\hat T_i^{r}=G\hat T_i,\qquad
T_{i,\rm pred}^{W}=T_r^{W}\hat T_i^{r}.
$$

没有已知世界pose时，使用$\hat T_i^{r}$定义本扫描新世界坐标，并保存独立`coordinate_frame_id`；不能当作另一次扫描的公共坐标，也不猜测世界Z-up。这里$G$去除预测首相机的残余规范自由度，不依赖首输出恰好为单位阵。输入pose必须为OpenCV相机右、下、前的`T_world_from_camera`；w2c先求逆，其他坐标约定先做明确基变换；不凭观看画面自动翻轴。

已知与预测混用的发布规则为：已知K保持其正确缩放／裁剪后的值；已知有效depth保留；已知pose保留。缺失项才使用同一联合预测。**模型先验是软条件，因此本地适配器必须额外检查混用结果是否一致**，不能宣称模型天然原样保留给定输入。有度量深度和／或有非零基线的度量位姿时，预测与锚定量应符合冻结误差预算；不一致时停止并报告，不通过逐帧缩放或私自换pose修饰结果。深度有效孔洞补全在首版默认关闭；整帧缺深度可预测，但不静默把所有传感器零值补成几何。

RGB-only的输出长度单位可按模型约定存meter，同时必须标`scale_status=model_estimated_unverified`。度量先验存在时标`metric_prior_conditioned`，不能因此标已独立校准。无度量先验的单目投影存在尺度自由度：

$$
\pi\!\left(KR^T(X-t)\right)
=\pi\!\left(KR^T(sX-st)\right),\quad s>0.
$$

模型使用学习先验估计尺度，不是从任意RGB唯一解出真实米制尺度；跨扫匹配前仍需尺度验证。相对尺度输入首版明确拒绝，避免把未知单位的translation混入当前1cm及固定米制阈值。

#### 6.1.3 图像画布、逐帧内参与可保留的原图证据

**设计选择：扩展统一capture/source接口支持逐帧内参，不把不同K硬平均成一个K。** 当前`geometry.load_capture`返回全场`kd/kc`，`mv3dis_prepare_source`写全场K，`mv3dis_run`又将同一K复制到每一帧；`early_entity_semantics`及`frontend_grid_recovery`同样读全场K。只改入口会造成“有文件但反投影错误”，这是本次代码审查确认的必改边界。

首版MapAnything端口使用官方处理后的共同尺寸RGB画布执行后续**全部**GPT／DINO／SAM／MV3DIS。保存原始RGB文件与`raw_rgb`引用及像素变换，但不把预测低分辨率depth放大后叫高分辨率几何。不重用原画布mask缓存：缓存键必须包括实际RGB字节SHA、画布变换和模型／提示词。自然RGB点云颜色来自该RGB画布，几何来自预测或保留深度，成品注明此区别。

缺深度的RGB序列可直接进入模型。若文件夹有depth但缺少可信K／射线、单位或RGB注册证据，auto模式将该depth列为`present_but_unusable`，保留原文件但不将其送入模型、不混入最终几何；以RGB及其余合法先验预测完整K／depth／pose，并明确输出depth为predicted。强制要求保留／使用此depth时才报`DEPTH_REQUIRES_CALIBRATION`。不以“文件存在”推断可用，更不能先猜K后称原depth已经正确标定。已知位姿锚点须共用同一世界和单位；没有可解释约定的pose文件同样不能作为合法先验。

若原像素到模型像素为$\tilde u'=A_i\tilde u$，则已知内参满足：

$$
K'_i=A_iK_i,\qquad
A_i=\begin{bmatrix}s_x&0&b_x\\0&s_y&b_y\\0&0&1\end{bmatrix}.
$$

$A_i$必须来自实际resize/crop的尺寸、偏移和像素中心约定；不能只用宽高比例忽略crop或half-pixel偏移。官方helper的依赖变换也需固定版本并核实现；若其不返回变换，adapter以同一像素操作获取并做坐标往返核对，禁止臆测$A_i$。RGB按官方处理；输入depth按同一标定变换，以有效性一致的最近邻映射，禁止跨无效值／物体边界双线性平均。非注册RGB-D必须先有可追溯标定和注册实现；首版不接收未知非单位外参或畸变模型，不假装已经注册。

每帧可以有不同$K'_i$，但RGB／depth要有一致的$(H,W)$，同相机注册意味着$K_{d,i}=K_{c,i}=K'_i$，相机外参为单位阵。已知K路径优先以同一真实K将depth_z反投影，并检查与模型射线／pointmap的差异；预测K路径采用逐帧输出K并作同样检查。

为了继续兼容现有OpenCV uint16深度读取，首版固定$S=1000$（每米编码数），只对可编码有效深度执行：

$$
D_i(u)=\operatorname{round}(S z_i(u)),\quad
1\le D_i(u)\le65535,\qquad
\left|D_i(u)/S-z_i(u)\right|\le(2S)^{-1}.
$$

计算前先判finite、正值及编码范围，不发生uint16溢出，不把无穷／NaN直接cast。无效／模型明确屏蔽像素编码0，并保存valid mask；超量程／舍入到0的正深度数目单列，首版视为不可编码并阻止正式交付，不截断到65535。原float32预测及原传感器深度保留在construction。量化误差只是编码误差，不代表模型精度0.5mm。给定原深度若编码尺度不是1000，转换前后数值误差须记录，原文件不覆盖。

#### 6.1.4 模型输入输出与统一数据接口（拟实现）

| MapAnything API | 适配规则 | 下游capture/source字段 |
|---|---|---|
| `img`、`data_norm_type` | `preprocess_inputs`构造`(1,3,H,W)`和模型要求的归一化；外部输入RGB uint8 HWC，禁止把uint8误当0–1再乘255 | 实际处理后`rgb`、`raw_rgb`、`pixel_transform` |
| 可选`intrinsics`／`ray_directions` | 二选一；首版只提供可信pinhole K，未知则省略；不传零矩阵 | 每帧`intrinsics_rgb/depth`，K来源 |
| 可选`depth_z` | 与RGB注册、单位米、实际helper处理为`(1,H,W)`；当前infer预处理实现再转沿射线深度。文档形状有歧义，适配器按固定源码并以实调确认 | `depth`路径、`depth_scale=1000`、`depth_type=optical_axis_z` |
| 可选`camera_poses` | 4×4 cam2world、单位米；若有pose先把可信reference移到输入首帧；不用易混淆的quaternion接口 | `pose`路径、`pose_convention`、`coordinate_frame_id` |
| `is_metric_scale` | 只为真实有度量几何先验的帧设置；RGB-only无先验不伪造度量锚；显式记录，不依赖API默认True | `scale_status`、先验来源 |
| 输出`depth_z`、`intrinsics`、`camera_poses` | 去除B=1维并核shape、finite、SO(3)、正焦距；与原值选择和参考系变换后编码 | 每个build帧完整RGB-D-K-pose记录 |
| 输出`conf`、`non_ambiguous_mask`、`pts3d_cam`、`pts3d` | 保留原float32与诊断所需量；conf不是校准概率；不无条件丢掉最低10% | `prediction`引用、`valid_mask`、`geometry_provenance` |

拟新增通用内部模块`realsg/geometry_input.py`负责策略、数据契约与验证，`realsg/frontends/mapanything_geometry.py`负责独立环境中的模型worker。下列类型／函数归同一模块接口说明，不另建场景／日期／版本命名的入口：

```python
@dataclass(frozen=True)
class GeometryFrameInput:
    frame_id: str
    rgb: Path
    intrinsics: NDArray | None   # 3x3; RGB pixel grid
    depth: Path | None          # axial z, registered; scale specified separately
    depth_scale: float | None
    pose: NDArray | None        # 4x4 OpenCV cam2world, metric
    origin: dict                # observed/estimated metadata, original SHA

@dataclass(frozen=True)
class GeometryInputPlan:
    frames: tuple[GeometryFrameInput, ...]  # build only, frozen order
    reference_frame_id: str
    geometry_backend: str       # resolved: provided | mapanything; auto handled by planning
    policy: dict                # preprocessing, masks, numerical/quality gates
    checkpoint: dict | None     # id/revision/SHA; mandatory for MapAnything

@dataclass(frozen=True)
class CaptureResult:
    manifest: Path
    geometry_provenance: Path
    contract_status: str        # passed only after all mandatory checks
    quality_status: str         # screened_unvalidated | independently_validated

def plan_geometry_input(input_dir, *, frame_stride, holdout_count,
                        backend, metadata=None) -> GeometryInputPlan: ...
def complete_geometry(plan, output_dir, *, runtime) -> CaptureResult: ...
def validate_capture(manifest, *, policy) -> dict: ...
def frame_calibration(capture, frame) -> tuple[NDArray, NDArray, float]: ...
```

`geometry_backend=auto`在plan中记录请求策略及最终选定后端，完整输入分支必须保持原有RGB-D算法和像素不变。`geometry_backend=provided`必须兼容原manifest。MapAnything路径写`format=scannet_sg_input,schema_version=2`并保留v1必需字段；逐帧K为以下JSON数组，不写成字符串。v2读取规则：`frame_calibration`优先使用帧内完整K对，否则仅在显式`calibration_mode=shared`时回退已有相机文件；v1仍按原_shared_处理。逐帧模式不在`camera_info`里伪造全场平均K；新读者通过统一accessor读取，旧读者应明确拒绝v2。

```json
{
  "format": "scannet_sg_input",
  "schema_version": 2,
  "dataset": "rgb_sequence",
  "scene_id": "example_scan",
  "length_unit": "meter",
  "pose_convention": "T_world_from_camera",
  "world_frame": "reference_camera_world",
  "coordinate_frame_id": "rgb_sequence:example_scan:geometry_run_id",
  "calibration_mode": "per_frame",
  "depth_type": "optical_axis_z",
  "depth_encoding": "uint16",
  "depth_scale": 1000.0,
  "invalid_depth": 0,
  "frame_role": "build",
  "cross_scan_alignment_applied": false,
  "geometry_origin": "predicted",
  "geometry_provenance": "geometry/provenance.json",
  "frames": [{
    "frame_id": "000000",
    "rgb": "geometry/rgb/000000.png",
    "raw_rgb": "raw/color/000000.jpg",
    "depth": "geometry/depth/000000.png",
    "pose": "geometry/pose/000000.txt",
    "intrinsics_rgb": [[500,0,259],[0,500,147],[0,0,1]],
    "intrinsics_depth": [[500,0,259],[0,500,147],[0,0,1]],
    "valid_mask": "geometry/valid/000000.png",
    "pixel_transform": "geometry/transforms/000000.json",
    "origin": {"rgb":"observed_resampled","depth":"predicted","pose":"predicted","intrinsics":"predicted"}
  }],
  "GT_used": false
}
```

这是字段示例，不是只用一张图建房间的运行计划；示例K并非算法默认值，实际必须来自当前帧。相对路径一律相对于manifest目录，进入产品整理时由现有closure机制实体化／重写并复验；`source_index`、原始帧顺序、原文件SHA和可用模态另外在输入plan中完整保存。source manifest同步升为`realsg_shared_geometry_v2`，每帧写实际`intrinsics_depth/intrinsics_rgb`；共享模式保留v1数组兼容。capture和source都携带`geometry_origin=observed|predicted|hybrid`，帧／像素来源分别记录；不能只在顶层写一个predicted就丢失实测与预测支持区别。

#### 6.1.5 与当前代码的逐项接缝及唯一CLI

| 现有文件（仓库根相对路径） | 计划修改及必须保持的行为 |
|---|---|
| `run_realsg.sh`、`scannet/script/run_scene.py` | 仍为唯一公开入口；拟加`--geometry-backend auto|provided|mapanything`，默认auto；`--check-inputs`只发现／冻结与预检，不加载模型、不调用GPT；RGB-only缺元数据时仅需input/output（默认auto），部分几何从原目录明确元数据读取，不要求用户写适配Python |
| `realsg/scan_input.py` | 将发现／采样与完整三元组验证分离；stride只执行一次；holdout在模型推理前排除；不把RGB-only作为坏RGB-D直接拒绝；auto路由必须展示选择原因和未使用先验，不能无记录切换后端 |
| `realsg/geometry.py` | 新增统一`frame_calibration`并核schema；保留v1 `load_capture`返回行为；v2禁止旧shared调用者静默取首K；只有已升级调用者请求逐帧模式才能读取 |
| `realsg/frontends/mv3dis_prepare_source.py` | 用每帧K建立source及raw像素行映射；v2不强读必需`camera_info`；输出帧内K、真实来源以及既有RGB参照 |
| `realsg/frontends/mv3dis_run.py` | `core.color_intrinsics/depth_intrinsics`从帧列表stack，不再`repeat`首帧K；poses、mask、RGB、depth全按同一frame_id双射排序；MV3DIS核心公式不变 |
| `realsg/early_entity_semantics.py`、`frontend_grid_recovery.py` | 回投影、可见性、源点支持和语义关联从统一accessor取当前帧K；禁止用全场常数投影 |
| `realsg/stages/pipeline.py`、`stage_evidence.py` | 将完成几何作为source之前的依赖；几何plan／来源进入binding和阶段SHA；已有RGB-D缓存不因新增未选择后端失效，MapAnything像素不同则必须新缓存；旧run只读 |
| `realsg/visualization_bundle.py`、`semantic_native.py`、`scan_bundle.py`、`product_bundle.py` | 传播来源到source／native／匹配bundle；“RGB为实拍颜色”与“XYZ为预测几何”分列；产品closure涵盖实际几何依赖与逐帧K，无代码／模型权重／提示词副本进成品 |
| `realsg/tools/`及`baselines/v19/`的旧几何消费者 | 不在此轮自动扩展或运行；遇v2应在昂贵计算之前显式拒绝。降噪仍暂停；不能假装旧审计量已支持预测深度 |

路径表中`realsg/`均指`scannet/script/realsg/`。开发时全仓搜索所有共享K／camera_info读取者，必要活动依赖逐个升级，非活动工具加明确不支持v2；只升级source而漏掉目标支持计算属于失败。

拟公开用法如下，**当前尚不能执行**：

```bash
# 完整RGB-D：原命令保持有效
./run_realsg.sh --input <scan_dir> --output <fresh_product> --stride 3 --holdout-count 12
# 少输入：同一命令自动发现缺项、补齐，再进入同一主流程
./run_realsg.sh --input <rgb_or_partial_scan_dir> --output <fresh_product> \
  --stride 3 --holdout-count 12
```

`--resume`沿用同一冻结build帧、预处理、模型revision／SHA、可用模态、尺度／mask policy和几何产物；完成几何后下游出错，恢复时不重算几何、不重复GPT。变化则需要新输出，不跳过哈希校验。公开参数保持少量；模型环境／权重及数值policy在通用配置中管理，用户无需逐stage调用。官方依赖用独立环境，主runner以subprocess调用worker并消费落盘数组，避免把新Torch依赖装进现有`scannet-sg`环境。

#### 6.1.6 推理策略、产物和质量检查边界

首次采用同一组build视图联合推理；`memory_efficient_inference=True,minibatch_size=1,use_amp=True`仅是首测资源方案，不承诺8GB显存可跑。调用`apply_mask=False,mask_edges=False,apply_confidence_mask=False`以保留原始预测和官方non-ambiguous输出；适配器随后应用显式valid policy：finite／positive／non-ambiguous（bool或按固定源码阈值处理）与可编码范围。边缘剔除、最低分位置信度裁剪、跨视图剔除首版均关闭，不把它们混入当前暂停的降噪任务；conf本身有限性／shape必查，不解释为身份或误差概率。遮挡区域不以深度不一致直接删掉；一致性筛查分为可见一致、遮挡、无支持和冲突。

发生OOM立即保留已完成数据并报告阶段；不擅自减少冻结帧、降低分辨率或把序列切成无共同坐标的小批次拼接。先用6–12个有重叠视角的build帧测资源和几何闭环，再按预算扩展；首版不承担长序列滑窗拼接、独立子图或在线SLAM闭环。VGGT-SLAM只作为以后子图坐标与漂移优化参考，本轮不引入第二套位姿系统。

针对可投影且非遮挡的共同支持，可记录跨视图残差：

$$
X_i=z_i(u)K_i^{-1}\tilde u,\qquad
X_j=\left[(T_j^{W})^{-1}T_i^{W}[X_i;1]\right]_{1:3},\qquad
v=\pi(K_jX_j),\qquad
e_{ij}=|X_{j,z}-z_j(v)|.
$$

残差只在$v$域内且$j$有有效深度时有定义；在$j$深度更近时先归为可能遮挡，不直接判坏点。各帧有效比例、可见支持比例、冲突比例、射线到pinhole误差、先验残差以及已知尺寸／尺度均需保存。这些内部一致性指标不能证明预测真实，也不能将预测深度作为§3.5传感器反证。

成品顶层保持现有少量PLY/map/config；`construction/input/geometry/`仅保留实际被消费的RGB画布、float预测、uint16轴向depth、pose、K、valid、像素变换与来源。中间prediction可按每帧一个NPZ存必需量，不保存重复pointmap或每一步无用途截图；用于一次性验证的数据归仓库外`Codex`且明确`validation_only`，验证代码完成后清理，不进主流程／成品。原始数据、浮点模型输出和实际建图编码depth的来源关系不可丢失；权重仅记录SHA与共享位置。

`geometry_provenance`至少含输入模态／frame_id／文件SHA、模型ID/revision/权重SHA、官方源码提交、实际预处理配置及像素变换、模型和原序列顺序映射、规范参考系与变换、逐字段／逐像素来源、尺度状态、mask policy、有效计数、量化误差、契约／质量状态和输出SHA。v2 source体素若混合传感器与预测支持，保留两类原始支持行，统计不能把它们统一称为“实测点”。

#### 6.1.7 开发和验收顺序：不能跳过的四道门

| 门 | 要做的检查与通过条件 | 未通过时 |
|---|---|---|
| M0：契约与数值 | 对轴向/射线转换、resize/crop像素中心、逐帧不同K、cam2world/w2c、世界参考变换、尺度只用一次、量化／无效／超量程、缺项／帧ID错配做独立数值检查；double几何往返误差≤1e-6m、像素往返≤1e-4px；保存float32／uint16后按实际精度和量化界验证。捕捉失配和拒绝用例必须生效 | 不加载大模型、不调用GPT |
| M1：真实模型→现有source/MV接口 | 固定6–12帧，无GT输入；验证官方API的实际keys／batch／shape、预测输出reference、K近似射线残差；build/holdout严格分离；现有source消费v2，逐帧回投影闭环，RGB／mask画布一致；记录峰值显存／内存 | 拒绝标记端口可用，不通过删除有效点掩饰错误 |
| M2：独立质量比较 | 在原来就有深度／pose的扫描上，推理输入隐藏相应模态，预测冻结后只在评价区读取被隐藏参考；同帧RGB-only、RGB+K、RGB+K+depth、RGB+K+pose与给定几何比较。报告未对齐尺度误差、SE(3)及Sim(3)两种轨迹误差、深度AbsRel、覆盖／双表面／局部边界。Sim(3)对齐不能冒充真实尺度正确；预先冻结评价阈值，不以对象数量替代质量 | 内部数值闭环通过也不能宣布质量有保障 |
| M3：一条命令的完整成品 | 通过M1和预定M2后，再允许GPT完整建图；完整输出PLY/topology/RGB/config且来源正确；原v1命令及resume回归通过，冷启动与缓存恢复结果一致；没有手写新场景Python／重复调用GPT；单图退化、无重叠或资源不足清楚失败 | 不替换默认RGB-D路线，不宣称兼容所有输入 |

M0是接口数值检查预算，不是模型精度门。M1首版工程筛查policy先固定为：shape与ID一一对应、RGB/depth尺寸一致、有效支持非空且每帧均可编码；K满足最后一行$(0,0,1)$、零skew、正焦距，非pinhole／不可忽略skew拒绝。保存pose后$\|R^TR-I\|_{\max}\le10^{-4}$、$|\det R-1|\le10^{-4}$，不自动SVD修pose。射线到最终交付K的像素误差P95≤0.5px且P99≤1px；相机空间重建差异P95≤0.01m且P99≤0.02m。给定深度支持上的模型预测与原轴向深度比较，满足$|\hat z-z_{\rm obs}|\le0.02+0.02z_{\rm obs}$的比例至少95%；可信pose先验在统一参考系下预测旋转误差≤2°，平移误差≤max(0.02m,该参考基线长度的2%)。上述是项目保守拒绝门，不是论文推荐常数或精度保证；如果它们不适用于数据，只能修订policy、另建新run并公开比较，不能事后放宽同一run当通过。遮挡不用于混合先验同像素比较之外的跨视图硬认证。

M2是独立效果评价，阈值需结合用户可接受的场景尺寸／完整度在该轮前冻结；缺少独立误差预算时只可发布`screened_unvalidated`研究结果，不能自动升级`independently_validated`或替换默认路线。M2可用首轮开发扫描制定后续预算，但应另留独立扫描验证，不能读完参考再对同一份结果调门槛当通过。

**本轮已经做的有限核对。** 2026-11-11直接以内存命令运行六类独立数值检查：轴向／射线深度互换、已知resize/crop矩阵的投影代数、非单位参考pose的规范变换、以两个不同K调用现有`geometry.project_mask`、uint16量化／NaN／超量程拒绝、本文JSON字段示例解析。六类通过；现有反投影对独立矩阵计算的最大差为$2.22\times10^{-16}$m，量化样例最大差0.00044m。检查没有写入临时Python文件，没有改算法；**未执行官方resize helper、未加载模型、未实现v2消费者，因此尚未完成M0全门或M1–M3**。已确认的接口约定与未验证的模型效果必须分开陈述。

**可交付承诺的界限。** 可以把“通用端口、明确数据契约、错误早拒绝、一条命令、来源可追溯”作为工程验收责任；不能先保证任意少帧／弱视差／动态／反光场景恢复出准确几何，也不能以支持多模态就保证所有输入组合都已验证。MapAnything少输入几何端口仍停留在报告/接口设计，M0–M3和真实模型接入未完成；当前634d11cd已完成的是完整RGB-D下的AMG-only建图链。
### 6.2 无类别 AMG 粗对象 → GPT命名＋DINOv3对象视觉向量（当前实现与边界）

#### 目标和边界

当前已将首轮GPT场景识图和具名mask融合从主链移除；同一批build RGB先用SAM2 AMG生成类别无关候选，MV3DIS完成后冻结owner，再将owner依逐帧RGB-D像素对应、深度可见性和冲突排除投影到原RGB视图。DINOv3在这些可见owner掩码上按patch token加权池化，每个对象输出一条真实视觉向量及其帧/mask来源。当前stage顺序是`segmentation → plan → dino_visual → targets`，不是先提取全图DINO map。不能把一个3D对象直接套用单帧2D特征，必须保留相机投影、可见性和精确owner支持。

代码已经按该边界接通：`target_plan`直接依据冻结owner及其RGB-D可见像素建立所有对象的GPT区域请求；`targets/attributes`负责GPT类别或描述、名称和文本向量；独立`dino_visual`阶段负责DINOv3视觉向量；后续consensus、joint和原生导出继续消费同一批owner。第一轮cache_tags/named_masks不再被stage调用。此修改不改变MV3DIS数学、owner阈值或几何；只改变AMG输入来源以及owner之后的语义/视觉证据接口。

该想法尚不能保证层次关系，也不能据DINOv3 dense features称物体实例分割。AMG是类别无关mask候选生成器；MV3DIS区域生长在阈值停止后的结果，只作为候选coarse objects。它是否是物体需经候选完整度/混区验收。视觉backbone的特征可按mask池化，但表示的语义适合身份匹配与否需要特征ablation验证。

#### 流程顺序

```text
RGB-D＋位姿
 → 原source/normal/superpoints
 → SAM2 AMG 无类别mask池
 → MV3DIS消费AMG并冻结三维owner
 → 根据RGB-D对应和可见性生成逐对象2D可见mask
 → DINOv3按对象mask加权池化视觉向量并保存mask lineage
 → GPT逐对象看原始RGB裁剪＋该对象精确可见mask，输出类别或外观描述
 → 文本向量分别编码类别名或unknown对象描述
 → consensus/joint后输出ScanNet-SG成品
```

“AMG先做初始池”并不等于AMG在算法中不需要融合：MV3DIS可以按其算法跨帧关联和过滤AMG masks，但**候选来源只含class-agnostic AMG**，不再以首轮G-DINO/SAM2具名masks作为补充池。保留AMG生成参数与mask UID以追溯每一最终region的像素来源。

#### 物体visual embedding定义

令DINOv3某固定tap输出$F_{i}\in\mathbb R^{h\times w\times d}$；frame $i$ 中对象$k$的严格投影可见mask为$M_{ik}$，只含正深度、无遮挡、owner归属且可映射回同一RGB pixel grid的像素。patch网格token由其实际感受野回投影到像素后赋予权重，而不能把低分辨率格点冒称与原像素严格一一对应。最简单的mask池化为：

$$
e_{ik}=\frac{\sum_{p}a_{ikp}F_{ip}}{\sum_pa_{ikp}},\qquad
\hat e_{ik}=\frac{e_{ik}}{\max(\|e_{ik}\|_2,\epsilon)},\qquad
E_k=\operatorname{norm}\!\left(\sum_i\alpha_{ik}\hat e_{ik}\right),\quad
\alpha_{ik}=\frac{q_{ik}}{\sum_jq_{jk}}.
$$

$a_{ikp}$是DINO patch/token有效感受野与逐帧object mask的交并覆盖权重；若实际模型接口给的是multi-layer tokens，应先固定tap/层融合，不能混层或混空间。$q_{ik}$采用可观测几何权重（例如可见source测量点数、遮挡有效率），不得把模型conf称校准概率。若某对象mask投影像素/token数低于冻结最小覆盖门则该帧特征标missing；所有帧均missing时不能造零向量。多帧embedding应先逐帧归一再加权，以免某一大分辨率帧因token数量大支配向量。图结构存真实维度、特征空间ID、checkpoint SHA、输入RGB SHA、层/池化/归一化、帧与mask来源。

词嵌入由`name`字符串独立编码进文本特征空间；DINOv3视觉与文本编码不是天然共享空间，**禁止直接计算两者余弦或拼接后伪称一个embedding**。候选匹配如需跨模态融合，需后续独立校准及消融。

#### 粗细层级的硬约束

对每个固定source universe $P$，每层是同一行空间上的owner函数$O_\ell:P\to\{0,1,\dots,n_\ell\}$，0为明确residual。若$C$为coarse、$F$为fine，则每个fine id $j$必须恰有一个coarse parent $\pi(j)$；父图无环。细层切分及残余必须严格partition父support：

$$
S_C(c)=\{p\in P:O_C(p)=c\},\qquad
S_F(j)=\{p\in S_C(\pi(j)):O_F(p)=j\},\qquad
S_C(c)=\biguplus_{j\in child(c)}S_F(j)\;\uplus\;R_c.
$$

因此自动得到$S_F(j)\subseteq S_C(\pi(j))$、$|S_F(j)|\le|S_C(\pi(j))|$、物理面积/包围盒extent在source坐标下不超过父（容差只用于浮点检查），同一level的object supports互斥。这里的“大小”定义为**source point-support集合包含**而非框体积：旋转/非凸对象的box体积不构成可靠粒度偏序。若部件必须完整覆盖粗对象，可要求$R_c=\varnothing$；不满足时残余作为有父级的`unresolved_residual`保留，不把它塞入某一个错误部件。空子集和父子循环拒绝。

现有流程通常得到一组flat互斥MV3DIS owner。不能保证把每个扁平region任意指定为粗对象并天然形成父子关系。需要在AMG到MV3DIS区域生长过程保留raw mask ancestry/region merge tree，再freeze coarse owner；细层算法只能在父mask/父3D support候选内生成child proposals，owner projection仍限制$O_F(p)\in child(\pi^{-1}(O_C(p)))$。**只有硬交集约束才能保证父≥子；DINO、GPT命名或Search3D part prior本身都不保证包含关系。** 任一child超父边界时裁交集但不得把越界support丢失，应退回父`residual`并记审计。

#### 当前接口状态、限制与后续检验

| 阶段 | 当前实现接口/数据 | 验收边界 |
|---|---|---|
| 无类别候选 | `amg/mask_manifest.json`及逐帧`*.npz`，保存SAM2 AMG掩码、UID、权重/输入来源；0掩码帧保留为空观测 | 空观测不能被解释为无物体；C/F存储序规范化不得改掩码内容 |
| MV3DIS owner | `segmentation/min200/instance_labels.npy`、proposal manifest及trace | 本次固定阈值/几何入口与MV3DIS核心算法不变；owner覆盖和混区质量需单独人工/量化验收 |
| 可见区域计划 | `prepared/query_plan.json`与support，按冻结owner的RGB-D投影建立每个对象的逐视角mask/GPT请求 | 同一region_id的视角都来自同一3D owner；跨视角语义冲突是纯度/投影告警，不可当作不同物体投票后直接盖掉 |
| DINO视觉 | `visual_features/features.json`、`observations.json`、`visual_manifest.json`和逐帧projected masks | 本次214/214对象有384维真实DINOv3向量及lineage；“有向量”不证明身份判别质量 |
| GPT与文本 | `targets/responses.json`保留每个局部观察；`finished/attributes.json`、`text_features.json`记录类别/描述和SBERT文本向量 | 保留逐观察名称和描述。仅同一owner内通过冻结嵌入阈值/complete-link的别名才归为同名；几何混杂或不同类别要保留conflict/unknown，不以多数票消除 |
| 导出与打包 | `semantic_refinement/{predicted,reliable}/native/`为ScanNet-SG；顶层成品含PLY、topology、RGB、可视化配置和product索引 | 本次数据包`packaged`且closure完整；质量尚未由用户目视验收 |

同一owner跨视角名不一致时，先保留每条独立观察的`frame_id/region_id/source_rows/mask`，再检查这些2D支持回投到source后的交并、各观察有效点覆盖、遮挡与边界冲突。若不同视角支持的是该owner中空间分离的子集，或者多个类别分别有稳定的高纯度支持，应发布多候选/混合冲突并回看分割；不能以文本相似度把两个不同物体变成一个物体。文本向量只解决别名归一，例如“couch/sofa”，不构成几何同一性证明。当前reducer会先按文本向量complete-link归并别名，再按view group计算名称支持；这能避免简单逐请求重复计票，但不能保证一个被污染owner不会产生winner。因此该机制是语义筛选，不是分割纯度门。

#### 下一步验收顺序

1. **用户查看当前成品。** 对照自然RGB与instance颜色图，重点看跨视角冲突区域、混物、碎片和墙面；暂不更改已冻结owner。
2. **纯度归因。** 对每个冲突region，保存逐视角mask在原图和source点集上的支持；区分owner本身跨物体、投影错位/遮挡、局部看不清、GPT响应不稳定。不要把这些原因合并成单一“名称投票”问题。
3. **决定最小代码改进。** 若是投影污染，修投影证据/视角筛选；若owner混物，做独立分割方案与新run；若仅别名差异，使用既有冻结嵌入归并。不得用文本相似度替代区域纯度验证。
4. **再做层级细分。** 只有粗层质量接受后，才接Search3D等细粒度模块，并以source行集合严格检查子集包含、唯一父级、同级互斥与residual守恒。

#### 6.1.8 自动检测文件夹与统一完整输出（用户补充要求，设计待实现）

**职责划分。** MapAnything原生负责“接受结构化视图字典中的合法模态组合，预测depth／K／pose等几何”；官方`load_images`可载入图片目录，但不会替RealSG理解任意数据集的depth单位、pose方向、同名文件配对或产品目录。RealSG需要实现**文件发现→语义校验→自动选路→统一完整输出**。因此本设计不是重新发明模型，而是补上模型前后的通用数据入口。依据仍为§6.1.1固定提交的README、image.py与inference.py。

**对用户的交付保证。** 对支持布局且可确定同一扫描RGB序列的目录，用户只输入`--input/--output`；系统自动利用可解释的已有几何并补齐缺项。成功交给主流程的每个build帧必须都有RGB、光轴depth文件、K、cam2world pose、有效性与来源。输出完整指字段和文件完整，不指每个像素都有真实深度，更不指估计几何正确。无RGB、混入多个扫描、无法消歧配对或模型运行失败时明确报错，不造单位pose／零深度假装成功。

定义每帧可信可用模态$\mathcal U_i\subseteq\{K,D,T\}$，auto路由为：

$$
b=\begin{cases}
\mathrm{provided},&\text{每个build帧都具备合法 }K,D,T,\\
\mathrm{mapanything},&\text{存在RGB且任意build帧缺少合法几何项}.
\end{cases}
$$

送入MapAnything的可用集合必须满足$D\in\mathcal U_i\Rightarrow K\in\mathcal U_i$，并具有已知depth单位与注册信息；有pose的帧中选一帧作为模型reference，且只使用同一已声明世界／单位的pose。所有build帧联合推理，给定可信数据按§6.1.2保留，缺项取预测；不能只把缺pose的几帧逐帧独立估计后拼起来。

| 文件夹中可信可用的模态 | auto处理 | 成功后的统一输出 |
|---|---|---|
| RGB | 预测K、depth、pose | RGB＋K＋depth＋pose |
| RGB＋K | 用K约束，预测depth／pose | 同上，K来源保留 |
| RGB＋注册depth＋K | 保留depth／K，预测pose | 同上，几何为hybrid |
| RGB＋米制pose（无K） | 可信pose参考先排序，预测K／depth | 同上，pose保留 |
| RGB＋K＋pose | 保留K／pose，预测depth | 同上 |
| RGB＋depth（没有K或注册／单位不清） | depth文件保留但记录不可用，以RGB和其他合法先验预测 | 同上，depth明确为predicted，不宣称用了原depth |
| RGB＋depth＋pose（没有K） | 不使用未标定depth；若pose可解释则作为条件，预测K／depth | 同上，逐项记录用与未用原因 |
| RGB＋K＋depth＋pose | 完整且校验通过则provided直通 | 同上，原几何保留 |
| 各帧模态不齐 | 逐帧可用矩阵，联合预测缺项，保留合法锚点 | 每个选定build帧均完整，不因缺项悄悄丢帧 |
| 无RGB、歧义帧配对、未知必需数据布局 | 失败并指出缺什么／冲突在哪里 | 不生成成功capture，不启动GPT |

**支持布局与识别规则。** 首版识别已有flat `frame-N.color/depth/pose`、`sequence/`、`exported/`，以及`color|rgb/`、`depth/`、`pose/`和纯RGB图片目录。已有`_info.txt`、受支持`calibration.json`及本项目capture manifest按明确schema解析；已有数据集metadata的单位／约定来自已核查loader。未知`.txt/.json`不能凭扩展名猜成相机参数。未识别的可选文件在检测摘要中列出，不自动打开GT／reference alignment或采用它们。

一组扫描只允许一个明确RGB根；不递归把不同子目录／不同扫描的照片凑在一起。帧以规范原ID或明确timestamp精确配对，自然数排序；不同模态不能按目录列表位置zip。纯图片非数字名可按稳定相对路径自然排序生成内部ID，但保留原名双射；数字同值却拼写不同的重复ID、重复RGB、多个候选pose和跨根冲突都拒绝。没有同步协议时不做最近时间戳猜配；多相机／视频／未知数据格式后续通过通用adapter扩展，不称当前支持任意格式。

RGB检查解码／尺寸／位深；标定检查pinhole参数、畸变／注册／坐标解释；depth检查编码、scale和配对；pose检查4×4刚体、方向与单位。EXIF旋转、resize和crop必须作为像素变换作用于K／depth，不能只转RGB。存在可信metadata但数值损坏、相互矛盾时，auto直接报`INVALID_PRIOR`，而不是悄悄当缺失。完全无可解释约定的可选depth／pose可以标`present_but_unusable`且在推理前展示原因；若用户明确要求使用该先验则须补明确元数据。

**拟实现的自动计划接口。** 在§6.1.4同一`geometry_input.py`中增加下列函数，不新增场景专用脚本：

```python
# 所有返回值为可序列化dict，冻结在现有input plan中。
def inspect_input_folder(input_dir, *, adapter_registry) -> dict: ...
def resolve_geometry_backend(inventory, *, requested="auto") -> dict: ...
# inspect结果至少包含layout/scan identity、RGB根、逐帧path/ID、
# 各项present/usable/origin/reason、冲突/未知文件、metadata来源和SHA。
# resolve结果包含requested/resolved backend、每帧传入模态、
# missing fields、排除先验原因、reference/frame order以及输出契约。
```

`present`、`usable`与`predicted`分开；`GeometryInputPlan`新增`requested_backend`、`inventory`、`excluded_priors`和解析后`geometry_backend`。`--check-inputs`输出检测摘要、将使用／忽略的先验、缺失项与选择后端，验证和冻结但不运行模型／GPT。正式命令默认auto且无需用户重写manifest。路由不根据后面建图效果反选数据。stride与holdout只在发现序列后执行一次，模型不得读取holdout来补充视角。

**完整输出后置条件。** `validate_capture`对build帧数量和双射逐一检查，所有文件真实存在并有SHA；K／pose均数值有效，depth有有效像素且编码可读；各帧depth未定义位置保留0及valid mask；单位、画布、参考系、来源和模型revision明确。只有这些检查通过才生成可供source消费的成功CaptureResult。模型缺任一输出、删帧、全零depth、错误frame ID或几何不兼容都停止；不能将“尽量补齐”当作“允许缺字段继续”。完整输出是未来端口实现的强契约，目前尚无实现／端到端实测。

**新增验收用例。** M0除原有几何检查外，应覆盖表中8种RGB＋K/D/T模态组合与逐帧混合：完整输入自动直通且不调用模型；RGB-only自动推理；D无K时排除该D并记录原因；参考pose不在原首帧时只改变模型顺序、不改变发布ID；重复／歧义／损坏先验拒绝。M1验证真实模型对这些合法组合的keys／shape与完整输出；M3核对用户只给input/output可全程完成并能resume。文件名识别用例与真实模型验证必须分别报告，不把路由表检查当成已经验证重建质量。 本次另外以内存方式抽取固定提交的官方`validate_input_views_for_inference`及其原常量，验证RGB-only、带K的depth输入可通过；depth无K及非首帧pose而首帧无pose均被拒绝，调整可信reference后通过。另核对八组合自动路由真值表。此检查只覆盖官方结构约束及设计逻辑，未实现文件夹检测器、未做张量推理或重建质量验收。

## 7. 可视化：两个独立开关与简化命令

`--show_rgb` 只决定是否增加左侧自然 RGB 联动栏；`--enable_picking` 独立决定是否使用 picking 路线。

| 参数组合 | 窗口 | 右侧实例渲染与交互 |
|---|---|---|
| 都不加 | 原单窗 | 基础法线光照路线，无 picking |
| 仅 `--show_rgb` | 左自然 RGB／右实例，同相机 | 基础光照颜色，无 picking |
| 仅 `--enable_picking` | 单窗 | picking 路线，可选择实例 |
| 两者都加 | 左自然 RGB／右实例，同相机 | picking 路线，右窗可选择实例 |

此前浅色图来自联动窗无条件使用 `defaultUnlit`，即使 CLI 的 picking 标志为 false 也像 picking 图；并且 show_rgb 曾强制关闭 picking。现已修正这两处。基础单窗保留原 legacy 法线光照；基础联动窗使用有法线的光照材质、白底和直接实例调色板，picking 保留原无光照材质。legacy 与 Filament 后端存在光照差异，不承诺逐像素一致；点、归属与调色板不随模式重建。

在 Ubuntu-D 终端查看当前成品，最小命令为：

```bash
cd /home/lewisliu/RealSG
RESULT=/home/lewisliu/datasets/realsg-products/3rscan_0988ea78/0988ea78-eb32-2e61-80ee-e4a44170bce9
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true \
  /home/lewisliu/miniconda3/envs/scannet-sg/bin/python script/visualize_map.py \
  --map_ply_path "$RESULT/instance_cloud.ply" \
  --topology_map_path "$RESULT/topology_map.json" --show_rgb
```

需要 picking 时，**只追加 `--enable_picking`**；不加就走基础路线。去掉 `--show_rgb` 则回单窗。保留的X11环境前缀是WSL图形兼容设置，不是算法参数。

旧命令的`--view-front/--view-lookat/--view-zoom`是固定截图相机，`--node_radius`是蓝色节点大小；OMP/OpenBLAS变量只限制CPU线程数。日常看图均可省略，只有复现指定对照图时才保留固定视角/点尺寸。viewer检查覆盖show_rgb与enable_picking四种开关组合、三种Shift/鼠标按键路由，并保存basic、picking和双栏截图；它是程序路由检查，没有进行真实鼠标人工操作。完整冻结检查材料位于`datasets/research_records/viewer_route_20261107/`。

## 8. 论文来源、采用边界与必要记录

### 8.2 主要来源

| 来源 | 保留的核心思想 | 不能据此声称 |
|---|---|---|
| [OpenSGA / ScanNet-SG](https://arxiv.org/html/2605.10484v1) | 早期实例属性绑定、原生图格式、静态重扫图对应；代码依赖是ScanNet-SG公开仓库 | 本地描述符/几何基线就是官方已训练模型 |
| [MV3DIS](https://arxiv.org/html/2604.08916v1) | 原mask池、粗精两阶段、三维引导跨视图一致性和深度权重；代码依赖是MV3DIS公开仓库 | 自动解决名称、任意坏位姿或物理部件语义 |
| [ConceptGraphs](https://arxiv.org/html/2309.16650v1) | 对象多视角 crop 描述与汇总；原文也警告 noisy tags | 整场景候选直接认证某个区域，或多次同答保证正确 |
| [OpenMask3D](https://arxiv.org/html/2306.13631v2) | 可见性选帧、目标 crop 和开放词汇特征 | 已复现其完整 mask proposal 前端 |
| [HOV-SG](https://arxiv.org/html/2403.17846v2) | 原图、局部 crop、去背景特征的作用区分 | 局部/全图语义可以无定位证据直接给 region 赋名 |
| [OASIS-Map](https://arxiv.org/html/2607.14899v1) | 双向 patch 并集、mask 链接、对象分配 | 无公共坐标也自动完成位姿修复；双时相成功等于多扫整合 |
| MultiScan；[Search3D](https://arxiv.org/html/2409.18431v2) | 重扫一致身份/部件的先例；对象内候选与共同检索空间 | 重扫＋部件是空白；过分割等于物理层级 |
| [Khronos](https://arxiv.org/html/2402.13817v2) · [OP3DSG](https://arxiv.org/html/2606.29786v2) | 历史观测与状态、对象部件来源 | 本项目已完成永久身份、功能关系或论文创新证明 |

本轮重新阅读下列孤立证据及表面去噪相关原论文的对应方法／公式及限制段，不声称通读所有论文或完成复现；本轮只改数学／接口报告，没有运行去噪代码。点云双边滤波的算子解释和代码边界以§3.5.6–§3.5.7/§4.2为准，下面只列出处和取舍：

| 原论文与阅读位置 | 对本项的采用 | 不照搬／限制 |
|---|---|---|
| [Curless & Levoy 1996](https://graphics.stanford.edu/papers/volrange/paper_1_level/paper.html)，§3–4、Fig.6 | 测量加权与 empty/unseen/near-surface 区分，采用有方向自由空间证据 | 不引入TSDF重建、等值面、补洞或生成点 |
| [Newcombe et al., KinectFusion, ISMAR 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/ismar_2011.pdf)，depth preprocessing / TSDF fusion | 保边bilateral用于输入depth/tracking，融合则把多帧depth整合到TSDF | tracking输入滤波不等于导出点云的最终降噪；TSDF输出也不是本项目原source行契约 |
| [Keller et al. 2013](https://reality.cs.ucl.ac.uk/projects/kinect/keller13realtime.pdf)，§4.1–4.3及PDF第4页脚注 | 点的测量支持、自由空间矛盾和薄/高曲率、邻像素一致保护 | 不照搬online timeout删点、动态分割或点平均；本文更保守地只诊断 |
| [Breunig et al. 2000，LOF](https://sigmodrecord.org/?download_id=6631&smd_process_download=1)，§4 Definition 5–7 | 核对局部可达密度及相邻密度比，提醒不能把全局稀疏直接叫噪声 | 首版不实现LOF；两半径计数是项目提名政策，无LOF质量保证 |
| [MV3DIS v1](https://arxiv.org/html/2604.08916v1)，§3.3 Eq.1–2、§4.3 | 保留三维引导mask一致性；重核深度门过紧丢有效投影、过松混遮挡的权衡 | 原深度权重服务分割对应，不等于判噪／传感器校准；不改其核心 |
| [Nguyen, Izadi & Lovell 2012](https://users.cecs.anu.edu.au/~nguyen/papers/conferences/Nguyen2012-ModelingKinectSensorNoise.pdf)，§2.1–2.3 | axial/lateral误差与深度、入射角相关，预算需对应设备／条件 | Kinect near-mode经验系数不能直接用于3RScan，标准差不是确定界 |
| [Digne & de Franchis 2017](https://www.ipol.im/pub/art/2017/179/)，§2 Eq.(2)–(4)、§3 | mesh原式用已知法线/1-ring；点集扩展用半径邻域估PCA法线，并以空间距离和切平面法向残差加权沿法线位移；Gaussian是其一般下降权函数的一种实例 | 会移动几何；不是离群点认证或删除规则；点集扩展依赖法线/邻域；IPOL尺度不直接当3RScan阈值；ROI核心已实现，真实准入未过，无位移收益 |
| [Fleishman, Cohen-Or & Silva 2005](https://sci.utah.edu/~csilva/papers/sig2005.pdf)，robust MLS | 鲁棒局部拟合与锐边处理是备选 | 拟合开销和邻域歧义较大；首版不采用，尚未实现／运行 |
| [Reisner-Kollmann & Maierhofer 2011](https://www.cg.tuwien.ac.at/research/publications/2011/reisner-2011-comdm/)，CDC4CV workshop；本轮阅读作者摘要和poster | organized depth 上的 view-dependent locally optimal projection；作为RGB-D后续候选 | 需重新校验3RScan内外参／深度误差；尚未完整复现或验证 |
| [PointCleanNet](https://arxiv.org/abs/1901.01060)，2019预印本/CGF 2020，§3 Eq.1–2 | 核对离群分类与位移回归两阶段职责 | 依赖训练分布与checkpoint；本轮不采用、不训练、不运行 |
| [Wolff et al. 2016](https://people.csail.mit.edu/changil/assets/point-cloud-noise-removal-3dv-2016-wolff-et-al-compressed.pdf)，§3 | 将每帧深度三角化为range surface，投影候选后估计signed depth、可见性与photometric consistency，删除几何/光度不一致点 | 为MVS颜色点云设计，不是实例图通用证据门；需适配组织深度、材质和观测条件；尚未实现 |

这些论文支持方法组成，不为本项目2组反证、邻居阈值或保护代理提供效果认证，也不证明bilateral已能提升当前场景规整度。具体算子、预算和状态机是本项目保守设计；目前仅audit-only诊断已运行，点云双边滤波ROI核心已实现并通过合成检查，真实输入因准入门未过而没有执行非零位移；MLS、LOP和光度证据未实现／未运行。文献复核、设计及检查的结构化记录分别位于`datasets/research_records/noise_literature_design_20261107/`、其`recheck_v2/`子目录和`datasets/research_records/source_quality_design_20261107/`。每次实质算法更改前，重新核对相关原方法/公式和实际代码，写清保留、改写和不采用部分。complete-link、发布门和项目阈值是工程设计，论文不为其提供质量保证。本地OP3DSG知识来源声明记录在`scannet/script/realsg/OP3DSG_NOTICE.md`；方法来源在本节直接说明，不要求点击本地跳转。

### 有效证据与可追溯性

| 必要证据 | 权威入口及可支持的结论 |
|---|---|
| cf 密度 | 同60帧、2.5cm时146,224行/67区；1cm时651,278行/202区，只支持密度变化，不支持精度或规整度结论。证据：`datasets/scannet-sg-processed/frontend_adapter_pilot/a2_density_20261104/comparison_density.json` |
| cd v19/MV对照 | 有限开发集工程AP对照；v19使用60帧，MV3DIS对照使用20帧，不能称等预算全面胜出。共用评价source为33,359行、GT实例18个：v19 AP25/AP50/AP50–95为0.0436/0.0147/0.00286，MV3DIS min50为0.0702/0.0231/0.00566，min200为0.1397/0.0354/0.00665。该结果只说明本次冻结分割对照在所定义指标上的数值；不推翻用户强调的规整点云目标。证据：`datasets/scannet-sg-processed/frontend_adapter_pilot/a2_v19_comparison_20261104/evaluation/evaluation.json` |
| cf当前v7/v8 | 116区上预测名、严格命名和逐区撤回记录均在本报告第1节归纳；几何不变，覆盖与正确性分开。原始决定及目视撤回记录位于`datasets/scannet-sg-processed/frontend_adapter_pilot/a2_naming_v8_20261106/run_v1/decisions.json`和`visual_review.json` |
| 静态五扫 | 第5节冻结预测/评价；主要缺口是漏配，GT 不完整 |
| 历史v19/ARKit | 旧研究日志留在`datasets/research_records/repository_cleanup_20261108/retired/RESEARCH_LOG.html`，仅用于查阅历史，不能当当前配置 |
| 历史完整设计及源码 | v8完成时的字节快照清单在`datasets/research_records/a2_naming_v8_20261107_sealed/manifest.json`；它是事后状态快照，不证明执行时序。旧详细推导按封存目录中的`source/docs`相对路径保存，不在当前docs重复铺开 |

采用方法、有效实验、必要对照与论文图表保留来源；失败／已放弃尝试不要求额外整理。运行前先写目标/数学/输入白名单/验收口径，冻结代码、模型/预处理和 policy SHA，记录精确 argv/cwd、环境、seed 或 unknown、stdout/stderr、退出码和输入输出摘要。预测冻结后再做 GT／人工评价，开发环境不改称盲测。图表另存相机、点尺寸、裁剪和显示处理，不用更浅／更密画面冒充算法改善。

普通建图由唯一通用入口自动保存capture/policy、逐stage argv/输入SHA/输出SHA/必要日志及完成收据，无需用户手写研究spec。独立研究记录器用于明确预先设计的专项实验；如需查阅，源码分别在`tools/research_record.py`和`tools/record_research_run.py`，两者提供命令帮助。它接受plan/inputs/models/config摘要、argv/cwd、环境override、seed或unknown及所需输出白名单，先核快照seal，再执行并复核输入/代码未变。旧有效run不覆写，变化追加版本。事后封存只能证明当前快照字节，不补造历史执行时序或完整复现；大数据/权重仅存SHA不等于备份，同机副本不等于离机容灾。

2026-11-08仓库整理：活动docs仅保留主建议报告、通用setup与结论索引；旧A2单次报告、恢复材料、过时接口说明与旧RESEARCH_LOG已移入仓库外留档。当前代码使用`realsg/config/`内的通用提示词/名称校准，旧报告不再作为运行依赖。原始数据、冻结run及其历史绝对路径不回写。结论索引文件为`docs/RESEARCH_CLAIM_INDEX.md`，它的主要结论已在本报告直接展开；清理文件清单、旧SHA/封存映射和验证保存在`datasets/research_records/repository_cleanup_20261108/`。

## 2026-11-09：恢复 v19 与原 ScanNet-SG 的同输入对照

用户已观察当前 MV3DIS 结果基本无明显碎裂，原 ScanNet-SG 更规整、对象更少。本轮恢复历史 v19 主干并实际运行同场景两种对照；不据对象数量预判优劣，不把算法来源直接当作已验证的层级。现有主流程及其成果只读。

恢复源为 Git `3200d4b` 中明确继承 `dd8c09f` 的 v19 构建注册表；独立代码根 `baselines/v19`。保留实际参与推理、融合、几何及图导出的组件和依赖；移除历史多版本实验入口、独立打榜、跨扫描匹配示例和只生成观察图的代码。原 ScanNet-SG 对照关闭 v19 增强，采用原 DINO+SAM、C++ 融合、generate_json 及原点云后处理。两者共用现有 GPT 逐帧识别缓存，不重新调用 GPT。SAM3、VLPart、SAM 等依赖恢复到基线私有目录和运行环境，不改当前建图环境。

输入使用当前 ARKitScenes 47333462 的冻结 199 帧（596 帧每 3 帧取 1，holdout=0），RGB、深度、位姿和帧序完全相同；旧流程深度像素采样步长保留历史默认 2。恢复不引入新的数学融合规则：v19 沿用原有几何覆盖、视觉/文本支持和多视图共识关联，ScanNet-SG 沿用原实现。适配仅限路径、原始数据清单和缓存接口。两套产品分别保存到 `scannet-sg-processed/arkitscenes_47333462_v19/47333462` 与 `scannet-sg-processed/arkitscenes_47333462_scannet_sg/47333462`，顶层为点云、topology_map、RGB参照、可视化配置和construction；不包含源码、提示词或模型副本。必要缓存、掩码、原回答和实际计算中间数据保留在construction。

验收：完整构建退出0；每个公开对象的点云ID与图节点一致，特征不伪造，JSON缩进；RGB参照明确区分完整源点云与对象点云，若点序不同不得冒称可使用逐点同步查看；对现有产品哈希核对不变。记录执行命令、源码/输入/模型哈希、日志和真实结果。只有实际成功结果才记为已完成，算法质量交由同视角可视化判断。
