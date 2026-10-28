# RealSG：低质量 RGB-D 采集修复与静态多粒度 Scene Graph 自动构建

更新：2026-10-29。维护源为 `docs/RESEARCH_REPORT.md`，唯一正式入口为仓库根 `RESEARCH_LOG.html`，同源导出 `RESEARCH_LOG.tex`。源码根为 `/home/lewisliu/RealSG`，以核验过的 PartAware-v19 为开发基础。

**研究包含两项相互连接但必须分别验证的贡献：研发新的低质量 RGB-D 采集修复算法；利用修复后的真实观测，自动构建可复用的静态对象—部件场景图数据资源。** 修复不再被降格为“调用 COLMAP 的辅助步骤”。分割模型是构图工具，不以无类别分割 AP 为研究主线。此前完成清理、更名与数学设计；本轮新增一次真实ARKitScenes原始手机RGB-D的完整构图，已生成图/点云/部件及截图，但发现语义与层级错误，未通过高质量数据生产验收。没有实现新采集修复算法，没有训练或批量生产。

本文先保留支撑现有流程的有效数学，再定义目标、拟研究的修复算法、构图主干与可检查的生产过程。公式是方法依据，不能替代真实采集上的效果证据。

## 1. 数学基础：从采集测量到可追溯的场景图

### 1.1 坐标、单位与像素对应

深度像素为 $q_d=(u_d,v_d,1)^T$，原始读数 $d$，单位换算因子 $s$，光轴深度为 $z=d/s$。$K_d,K_c$ 分别是深度和彩色内参，$T_{cd}$ 将深度相机坐标转到彩色相机，$T_{wc,t}=(R_t,t_t)$ 将相机坐标转到世界坐标。前向运算为

$$
a_d=K_d^{-1}q_d,\quad p_d=z a_d,\quad p_c=R_{cd}p_d+t_{cd},\quad q_c=\pi(K_cp_c),\quad p_w=R_t p_d+t_t. \tag{1}
$$

这里 $\pi(x,y,z)=(x/z,y/z)$。原始深度和彩色像素不是同一个索引；世界点也不是数组行号。像素、局部 mask、点索引与实例 ID 之间必须显式记录映射。多个深度像素落在同一彩色像素时还需要可见性处理，不能以最近数组位置替代。

**当前源码范围。** `scannet/script/realsg/geometry.py::load_capture,project_mask` 核验米制、`T_world_from_camera`、`optical_axis_z`、uint16 与旋转合法性。现有三场 3RScan 元信息声明彩色/深度外参为单位阵，所以源码可使用内参比例映射。对于带非单位外参、未对齐深度或不同时间戳的 ZED 输入，式(1)是必须实施的完整模型，现有简式还不能直接胜任。不能将三场适配成功宣称为任意设备支持。

权威数据约定见[3RScan官方序列源码摘录](restoration/3rscan_sequence_authority.cc)和[坐标核查收据](restoration/3rscan_coordinate_authority.json)。已核查的 RGB 为960×540，深度224×172，$s=1000$；不是按经验猜测单位。

### 1.2 深度与位姿误差如何改变形态

取右扰动 $T'_t=T_t\operatorname{Exp}(\delta\xi_t^\wedge)$，$\delta\xi=(\delta v,\delta\theta)$，$[p]_\times v=p\times v$。局部一阶展开为

$$
\delta p_w\simeq R_t a_d\delta z+
R_t\begin{bmatrix}z/f_{dx}&0\\0&z/f_{dy}\\0&0\end{bmatrix}\delta(u_d,v_d)
+R_t[I,-[p_d]_\times]\delta\xi_t. \tag{2}
$$

偏导分别是深度方向、像素切向方向和6维位姿方向。远距离点对转角更敏感：约3米处1度小旋转可产生约5.2厘米横向偏移。这是局部几何估算，不是本地 ZED 数据的测量结果。若将雅可比并为 $J$，协方差一阶近似为 $\Sigma_{p_w}=J\Sigma J^T$，相关帧的交叉项不能省略后又把帧数解释为独立证据数。

将世界点投到另一帧，$p_b=R_b^T(p_w-t_b)$，则

$$
J_\pi=\begin{bmatrix}f_x/z_b&0&-f_xx_b/z_b^2\\0&f_y/z_b&-f_yy_b/z_b^2\end{bmatrix},\qquad
\delta q_b=J_\pi R_b^T\delta p_w. \tag{3}
$$

深度重投影残差为 $r_z=z_b-D_b(q_b)$，局部可微表面上的偏导是

$$
\delta r_z=(e_3^T-\nabla D_b(q_b)J_\pi)\delta p_b. \tag{4}
$$

忽略深度图梯度会低估边界误差；但在遮挡边界、像素跳变及对应发生切换处，此导数不适用，必须冻结对应、缩小步长或拒绝该残差。双层表面可能来自轨迹、深度、同步或错误关联，不能先认定是分割问题。

### 1.3 可见、遮挡、自由空间与未知

对有有效投影和有效深度的候选点，令 $r_z=z_b-D_b(q_b)$。容差 $\tau$覆盖测量和位姿的不确定性，则

$$
\mathcal V=\{|r_z|\le\tau\},\qquad
\mathcal F=\{r_z<-\tau\},\qquad
\mathcal O=\{r_z>\tau\}. \tag{5}
$$

$\mathcal V$ 为表面支持，$\mathcal F$ 表示侵入相机已看见的自由空间，$\mathcal O$ 可能被遮挡。无深度、出画和无覆盖属于未知，不是空。假定大范围位姿错乱时，当前可见性本身也不可靠，不能用它不可逆删除原始点。`instance_consensus.Views` 与各证据组件采用这种支持/反证/未知区分。

**同表面不等于同物体。** 接触的两个物体可能共面，一个物体的互补表面也可能不重叠。只有几何最近邻不足以建立身份。语义同名同样不是合并依据，模型没有检测某物体也不是其不存在的独立证据。

### 1.4 实例掩码、跨帧对应与独立证据

SAM3 概念查询的检测与存在分数相乘，掩码由 logit 阈值化：

$$
s_{qk}=\sigma(\ell_{qk})\sigma(\ell_q^{\rm presence}),\qquad
M_{qk}(u)=\mathbf1[\sigma(L_{qk}(u))>0.5]. \tag{6}
$$

这不是已校准的正确概率。`sam3_frontend.py` 保存整图非互斥掩码和局部放大观测，公共标签则是单像素单ID，两者不能混同。现有通用裁剪、面积/物理尺度门控沿用源码，不在本轮搜索阈值。DINO公共256维特征来自实际骨干区域池化，SBERT384来自真实描述；不以 SAM3 内部特征或随机向量替代。

对两次实测点集 $A,B$，方向覆盖与语义余弦为

$$
c(A,B)=\frac1{|A|}\sum_{a\in A}\mathbf1[d(a,B)\le r],\quad
G=\max(c(A,B),c(B,A)),\quad S=\hat s_A^T\hat s_B. \tag{7}
$$

`multiview_association.py` 结合可见性、几何、投影和语义，带未匹配列做 Hungarian 分配。细小实例使用物理尺度半径和较细体素，防止小片单向覆盖吞并大物体；跨尺度可能暂留重复，需要后续共同可见证据，不能靠名称直接删除。

`whole_object_consensus.py`、`native_assembly.py` 查询真实掩码，$H$ 为同一完整掩码支持双方的帧数，$D$ 为同时被不同掩码独立支持的帧数，$N$ 为有效共同可见帧数：

$$
C(A,B)=H/N,\qquad
Q(A,B)=\min(c(A,B),c(B,A)). \tag{8}
$$

共同可见不足时未知；独立分离证据否决合并。高表面覆盖、完整掩码支持和唯一归属要联合成立。这是项目对多视角共识思想的适配，不是完整复现 MaskClustering 网络。掩码由同一模型产生，跨帧一致不能消除系统性同源错误。

### 1.5 实测表面、所有权与完整物体

当前深度一致权重与归属支持采用

$$
\tau_t=0.025+0.01D_t(\pi_t(p)),\quad
w_t(p)=V_t(p)\max(0,1-|r_{z,t}|/\tau_t),\quad
v_i(p)=\frac{\sum_tw_t(p)\mathbf1[\pi_t(p)\in M_{i,t}]}{\sum_tw_t(p)}. \tag{9}
$$

$V_t$ 仅接纳有效可见投影，分母零表示未知。上述数值是继承的工程容差，不是传感器校准结果。`consensus_ownership.py` 用独立帧、足够基线、掩码正负票和已有所有权核验低分或少视角实例；重叠裁剪不算新视角。边缘点只有多次独立可见反证、充分正确核心和范围保留条件同时成立才裁去，未知和被遮挡点保留。

实测残片合并只转移有来源的原点，保持父体范围并排除其他独立前景种子：

$$
P_k'=\operatorname{Voxel}\left(P_k\cup\{p\in P_i\cap B_k:d(p,P_\ell)>\epsilon,\ \ell\ne k\}\right). \tag{10}
$$

`visibility_ownership.py` 等同时检查语义兼容、真实表面覆盖、完整掩码与独立分离；多个候选均可拥有时保留歧义。包含只是一种几何条件，容器中的瓶子不能因此并入容器。地面/水平面规则只在明确米制Z-up的对应分支启用，不能把 Hypersim 的坐标假设套到3RScan或ZED。

`surface_densification.py` 等从原始深度重新取密集实测点，并以视角和所有权再核验；这能恢复被采样遗漏的细节，不能创造传感器从未测到的结构。细杆连续性、反光/开口反证、连通分量和稳健包络仍是既有后处理，未成为新RGB-D修复算法的实验成果。

### 1.6 部件融合与多粒度表示

`realsg/fusion.py` 对 VLPart 的独立 RN50 1024维区域特征归一化，结合3厘米方向覆盖、同名和父归属兼容进行匹配。颜色采用四通道32箱归一化直方图。其一维 Wasserstein 距离、颜色分数和当前融合分数为

$$
W_1(h_A,h_B)=\frac1{32}\sum_{k=1}^{31}\left|\sum_{j=1}^{k}(h_{A,j}-h_{B,j})\right|,\quad
S_c=(1+3\overline W_1)^{-1},\quad
S=2[0.4(G+(1+\hat f_A^T\hat f_B)/2)+0.6S_c]. \tag{11}
$$

当前门槛 $S\ge1.5$，部件至少两个不同帧确认，父归属至少2票且占比不小于0.7才建立 `part_of`。这些是实际代码规则，不是普适概率模型。几何部件没有图像特征时使用显式 geometry-only 状态与 `null`，不伪填向量。

整体与部件可以共享测量来源，但不把同一表面重复计成两个独立完整物体。`part_body_assembly.py`、`visual_part_anchoring.py` 以唯一实测连接、边界和多视角父归属组织层级，不凭薄面板推断隐藏柜深。`part_geometry.py` 的实测水槽回填要求

$$
P_{\rm accept}=\{p:\sum_f\mathbf1[\text{深度一致}]\mathbf1[\pi_f(p)\in M_f^{\rm part}]\ge3\}. \tag{12}
$$

通过的部件点仍须连接到原整体种子、有界并重新发布几何。目前该回填不是所有类别的通用功能。

数据设计应保存一套可追溯的整体—部件层级，再导出粗、细视图。例如粗图将门及可确认附件归为完整门，细图保留把手与 `part_of`。**不能仅靠换名字或重复导出文件宣称多个独立图样本；也不能宣称现在已有通用门把手覆盖。** 未观测或归属不明的部件保留未知，当前13个候选不是13个可靠部件GT。

### 1.7 形状假设与真实采集修复的区别

既有可选 AdaPoinTr-PCN 用残缺点云预测候选。归一化和还原为

$$
P_n=R_c(P-\mu)/\rho,\qquad S=\rho R_c^Tf_\theta(P_n)+\mu. \tag{13}
$$

`shape_completion.py` 用有界 Sim(3) 对齐、多视角观测锚定、其他物体冲突及自由空间反证验收。其锚定率与反证率分别为

$$
A=\frac{\#\{p\in P:d(p,S)\le\epsilon\}}{|P|},\qquad
L_{\rm free}=\frac{\#\{q\in S:\exists t,\ z_t(q)<D_t(\pi_t(q))-\tau_t\}}{\#\{q\in S:\text{至少一次有效深度投影}\}}. \tag{14}
$$

高锚定率不能证明隐藏背面正确。一个旧多模态补全候选锚定覆盖99.98%，但前四帧已有3.93%自由空间冲突，超过当时3%限制而拒绝；旧生成模型代码/权重已清理，不继续发展此路线。有效反例是“吻合已见表面仍可能捏造背面”，无需保留历史AP表。

`verified_cuboids.py` 的封闭柜体假设需要实测正面、侧面延伸、后界和全部视角验证，名称只选形状族，不提供尺寸。生成点单独保存为 `instance_cloud_completed.ply`、标记非测量；不用于新增身份或凑确认次数。当前三场正式图使用 `instance_cloud_cleaned.ply`，不是生成形状。新RGB-D修复必须与这些形状假设分离，不能拿模型补出来的表面当校正传感器的真值。

### 1.8 原生图、特征与事务一致性

`script/include/topology_map.py::ObjectNode` 的真实字段是 `id,name,visual_embedding,text_embedding,shape,position`；根节点在 `object_nodes.nodes`，空间边在 `edge_hypotheses`，部件扩展在 `part_nodes,part_relations,scene_graph`。视觉为DINO256，文本为SBERT384，部件RN50另为1024维，DINO不能称CLIP视觉语言向量。跨帧轨迹保存 `(scan_id,frame_id,local_id)` 到全局ID的来源；跨扫描同数字ID不代表同一物体。

轨迹的实际特征融合及类别投票为

$$
\bar f_i=\frac1{|\mathcal O_i|}\sum_{o\in\mathcal O_i}f_o\in\mathbb R^{256},\quad
\bar s_i=\frac1{|\mathcal O_i|}\sum_{o\in\mathcal O_i}s_o\in\mathbb R^{384},\quad
\hat c_i=\arg\max_c\operatorname{votes}_i(c). \tag{15}
$$

同源类别误判会被多数票巩固，柜门反复被叫door仍可能错误。平均后向量未必单位化。实例色按原接口解码 $id=r+255g+255^2b$，不是常见256进制。

`canonical_geometry.py` 根据最终点集重算中心、框和边；已知竖直轴时在水平凸包边方向搜索最小矩形，否则用任意方向OBB。当前边规则为

$$
\delta_{ij}=\mu_j-\mu_i,\quad d_{ij}=\|\delta_{ij}\|_2,\quad
E=\{(i,j):0<d_{ij}<2\mathrm m\},\quad v_{ij}=\delta_{ij}/d_{ij}. \tag{16}
$$

边标签多数为 `next to`，数值正确不等于支撑/包含/功能语义正确。修复轨迹后必须从**同一批原始观测**重新投影、融合、分类聚合、求框和关系，保存前后ID来源。不能移动点云后继续保留不再对应的节点或向量。新增、合并、拆分或撤销对象时同时更新点、轨迹、类别、特征和边；无法确认的对应记录分裂/合并而不伪造一对一。

## 2. 研究目标、论文贡献与提纲

### 2.1 已正式修正的目标

RealSG 服务于设备和标注预算有限的小型实验室：把普通RGB-D采集修复为更可用的测量，再自动产生具有可信来源的语义、合理形态和可解释关系的静态多粒度图。**修复算法是要创造的方法，不是现成COLMAP命令的包装；数据资源是另一项贡献，不以文件数量代替有效场景、多样性、部件覆盖与可使用性。**

研究重点不是让所有低质量输入达到高端设备同等精细程度。缺少真实观察、分辨率不足、反射透明表面或长时间失跟造成的信息不可辨识时，算法应拒绝或标未知；不能声称可以恢复真实隐藏结构。高精度公开输入可用于开发、生成和受控退化分析；真实低质量采集必须单独验证，合成噪声不能替代真实设备问题。

对象分割只修复明确妨碍语义、几何、归属和构图的问题。不继续ESAM/MV3DIS融合、旧无类别分割基线或AP优化，不改造 PartAware-v19 为新的分割训练系统。动态、室外和完整跨扫描匹配留待后续。

### 2.2 论文与研究内容安排

建议按“现实采集缺口 → 测量修复方法 → 可复用构图流程与层级规范 → 数据规模和多样性 → 独立抽样与具体失败”展开。无需最后机械追加一套分割消融榜，但方法论文仍必须提供能排除替代解释的证据：同输入、同构图流程的修复前后，以及用于判断新机制是否必要的最小比较。取消AP主线不等于取消检验。

拟验证的核心假设是：**在部分测量误差与轨迹误差可区分的输入上，避免用错误轨迹吸收深度偏差，再用独立视角检验对象边界与表面一致性，能减少构图中的重复表面、错误身份和几何畸变。** 当前没有真实修复结果支持这一假设；下节是明确的研究设计，而非已定稿的原创性结论。

## 3. 拟研发算法：区分误差来源并保留细结构的 RGB-D 修复

### 3.1 要解决的具体问题及现有方法位置

COLMAP可提供图像对应、SfM/BA轨迹或初始化，但单目轨迹存在尺度规范问题，且不自动解决RGB/深度配准、深度偏差、时间偏移、低纹理/重复结构及语义实例重投影。普通ICP可把错误深度解释为相机运动，整图刚体对齐更不能修复内部漂移。对全部相机同时左乘 $A$ 时

$$
(T'_i)^{-1}T'_j=(AT_i)^{-1}(AT_j)=T_i^{-1}T_j. \tag{17}
$$

本研究拟解决的是**扫描内部的测量与轨迹修复**。新思路的重点是：在低维传感器误差与轨迹误差之间做可观测性分离；以不同时间/视角的原始测量验证修复，防止把局部细结构平滑掉；只重建可核实的图对象。没有证据的“图应该更整齐”不能反向迫使几何成规整形状。

需要明确：鲁棒核、Schur消元、可切换约束、观测性分析和多视角验证都已有成熟先例。下述组合是**候选研究机制**，目前未完成面向相关工作的专门原创性核查，不能仅因写出新目标函数就宣称新算法已成立。后续必须明确比普通联合标定/BA多解决了什么问题。

### 3.2 修复变量与输入边界

以实测标定为基准，$T_t$ 为逐关键帧轨迹，$\beta$ 为少量时段/空间基函数深度偏差系数，$E$ 为深度到彩色外参修正，$\Delta t$ 为有时间戳时的同步偏差。假设静态区域，修正测量为

$$
\widetilde z_t(u)=\exp(\gamma_b)z_t(u)+B_t(u)^T\beta_b,\quad
p_w=T_d(t)[\widetilde z_t(u)K_d^{-1}q_d;1],\quad
q_c=\pi(K_c E T_d(t+\Delta t)^{-1}p_w). \tag{18}
$$

$B_t$ 选有限低频基函数，禁止自由逐像素位移吸收一切残差。深度尺度 $\gamma_b$ 默认固定为已核验标定；只有独立已知米制基线/尺寸或其他尺度依据时才开放。世界规范固定首帧；尺度与相机平移不能同时无锚开放。时间偏移和外参也默认冻结，只有时间戳、充分变化运动和独立图像对应支持时才考虑释放，否则作为无法识别的输入问题报告。

这不是承诺一次优化能校正所有误差。建议首个实现只解**轨迹+低维深度偏置**，以核验标定的同步和外参为条件；若输入不满足，就先补测/重标定，而不是任意拟合。固定像素仍保存原深度值、修正值、误差分组、原帧时间戳和原始相机约定。

### 3.3 几何、图像与边界残差

以下图像重投影式先假定已用式(18)完成同步与外参配准，轨迹和点位于同一注册光学相机系；未注册时必须保留完整的外参/时间变换，不能直接使用简式。对应 $p_i,p_j$ 必须来自同一静态表面的证据，法向 $n$ 归一化。点到平面残差、图像特征对应和RGB/深度边缘配准残差分别为

$$
r^g_{ij}=n^T(R_i\widetilde p_i+t_i-R_j\widetilde p_j-t_j),\quad
r^u_{ij}=\pi(K_cT_j^{-1}T_i\widetilde p_i)-u_j,\quad
r^e_t=\psi_{\mathcal E_c}(q_c). \tag{19}
$$

$\psi_{\mathcal E_c}$ 是RGB边缘距离场，只对有可靠RGB/深度共同边界的样本使用；纹理边不是必然几何边。$r^u$ 的 $u_j$ 是独立图像匹配，不能用当前轨迹投影再当“匹配真值”。物体掩码可门控跨实例对应，但不得按生成类别把不同表面强制拉在一起。移动物体不能按静态世界点参与；无法判定的区域先屏蔽，动态重建不在本轮范围。

固定对应、法向和权重时，$r^g$ 的关键雅可比为

$$
J_{T_i}=n^TR_i[I,-[\widetilde p_i]_\times],\quad
J_{T_j}=-n^TR_j[I,-[\widetilde p_j]_\times],\quad
J_{\beta_i}=n^TR_i a_i B_i^T,\quad
J_{\gamma_b}=n^TR_i a_i\exp(\gamma_b)z_i. \tag{20}
$$

这里 $a_i=K_d^{-1}q_i$ 是射线，$\gamma_b$ 是尺度对数。若两帧共享同一偏差块，其雅可比为两侧贡献之差，不能只取i侧。边界残差的雅可比为 $J_e=\nabla\psi J_{\pi_c}(\partial p_c/\partial\vartheta)$，由式(18)对释放的变量 $\vartheta$ 求导，其中 $J_{\pi_c}$ 已包含彩色内参。距离场拐角、遮挡切换、对应更新为非光滑环节，内层冻结，外层重算，不能声称端到端可微。

残差使用各观测误差尺度白化，避免像素与米直接相加。暂定目标形式为

$$
L(\vartheta,s)=\sum_m\left[s_m^2\rho(\|\Sigma_m^{-1/2}r_m(\vartheta)\|^2)+c^2(1-s_m)^2\right]
+\lambda_\beta\|L_B\beta\|^2+\lambda_0\|\vartheta-\vartheta_0\|_{\Lambda_0}^2. \tag{21}
$$

$L_B$ 是低维偏差的平滑算子；参数差与先验在固定局部坐标图中表达，旋转先验实际使用相对变换log，不能直接减旋转矩阵。先验来自标定/原里程计而非类别尺寸；$s_m\in[0,1]$为可撤销对应开关。固定其他量，记残差代价为 $e_m\ge0$，则

$$
\frac{\partial L}{\partial s_m}=2s_me_m+2c^2(s_m-1),\qquad
s_m^*=\frac{c^2}{e_m+c^2}. \tag{22}
$$

所有开关趋近零会制造虚假“好结果”，所以支持数量、视角覆盖、被拒测量比例必须另行记录；不能只报告加权目标下降。$c$及先验不得从最终抽样GT调出。

### 3.4 核心候选机制：从深度误差可解释方向中分离轨迹更新

将固定对应、IRLS权重白化后的局部线性系统写成

$$
\min_{\delta\xi,\delta\beta}\|A\delta\xi+B\delta\beta+r\|^2,\quad
P_B=I-BB^\dagger,\quad
\min_{\delta\xi}\|P_B(A\delta\xi+r)\|^2. \tag{23}
$$

$A$ 为轨迹雅可比，$B$为低维深度误差雅可比，$\dagger$为广义逆。对 $\delta\beta$ 求偏导得 $B^T(A\delta\xi+B\delta\beta+r)=0$，因此消去该变量得到右侧。$P_B$ 消去可由深度误差解释的残差方向：避免这些方向直接驱动相机运动。但它也可能消去真正运动的可用信息，所以必须检查秩，而不是一律投影。

实际部署时先验、平滑与阻尼都应作为附加行纳入增广系统；一般不再是对数据块简单作一个正交投影。等价Schur系统是

$$
S=H_{\xi\xi}-H_{\xi\beta}H_{\beta\beta}^{-1}H_{\beta\xi},\quad
\delta\xi=-S^{-1}(g_\xi-H_{\xi\beta}H_{\beta\beta}^{-1}g_\beta),\quad
\delta\beta=-H_{\beta\beta}^{-1}(g_\beta+H_{\beta\xi}\delta\xi). \tag{24}
$$

$H=J^TJ$、$g=J^Tr$包含白化、先验和选定阻尼；不可逆时不能伪称唯一解。计算时不显式求逆，用线性求解/稀疏消元。对无强先验的数据可观测矩阵 $P_BA=U\operatorname{diag}(\sigma)V^T$，只更新有足够信息的方向：

$$
\delta\xi=-\sum_{\sigma_l>\epsilon_\sigma}
\frac{\sigma_l}{\sigma_l^2+\lambda}v_l u_l^TP_Br. \tag{25}
$$

固定规范后仍有小奇异值，表示该窗口中测量不能区分对应运动方向。**冻结这一方向或要求额外观察，比输出一个被先验决定的“精确修正”诚实。** 信息量依赖白化及变量尺度，旋转/平移必须先指定尺度，不可对不同单位直接比较奇异值。深度偏差更新也限幅并保留原值。新算法的待验证增益在于误差分离、方向选择与对象细结构保护的实际结合，而非声称Schur消元本身原创。

### 3.5 可手算的修正与退化例子

两个独立残差分别是6厘米和2厘米，第一项同时受位姿平移 $x$ 和深度偏差 $b$ 影响，第二项是约束相同平移方向的独立已知米制测量：

$$
\min_{x,b}(0.06+x+b)^2+(0.02+x)^2,\quad
A=[1,1]^T,\ B=[1,0]^T,\quad P_B=\operatorname{diag}(0,1). \tag{26}
$$

更新得到 $x=-0.02$米、$b=-0.04$米；两项残差均归零。若强制 $b=0$，则 $x=-0.04$米，两项残差成为2厘米和负2厘米，轨迹吸收了部分深度偏差。这个算例证明计算关系，不证明真实误差确实遵循该模型。

若只有第一项 $0.06+x+b$，则 $P_B=0$，无穷多组 $x+b=-0.06$，数据不能唯一识别二者。重复观察同一法向平面不自动补足缺失约束；错误对应也可零残差。若所谓独立米制测量实际由同一错误深度导出，算例的可辨识结论失效。这正是实际ZED数据必须核验来源的原因。

### 3.6 留出视角、细结构保护与可回退更新

对应发现、求解和验收使用不同观测块；按时间段/观察方向划分，不能随机相邻帧就假定独立。用求解块更新后，在未参与拟合的测量上计算白化残差、可见自由空间冲突和真实边界偏移。拟合对应缺失、留出视角无覆盖时，不宣布恢复成功。

设可比较留出测量集合为 $\mathcal H$，保留集大小与覆盖率单独记录，不能靠删难点降低均值。候选步 $\Delta$ 的保守接受条件为

$$
L_{\mathcal H}(\vartheta+\Delta)-L_{\mathcal H}(\vartheta)<-\eta,\quad
C_{\rm free}^{\rm new}\le C_{\rm free}^{\rm old}+\epsilon_f,\quad
C_{\rm coverage}^{\rm new}\ge C_{\rm coverage}^{\rm old}-\epsilon_c. \tag{27}
$$

还须检查事先固定的小结构/物体边界观测集：位置、可见性和重投影不得整体恶化。边界集只能由原RGB-D/独立图像对应产生，不能从修复后的图挑好案例。对象先验仅能提示哪里复查，不能给不可见厚度提供真值。

这些规则是无GT运行时的拒绝和回退依据，**不是绝对正确证明**：相关错误或重复结构可能同时骗过拟合和留出帧。必须保留独立人工抽样/真实几何核验。$\eta,\epsilon_f,\epsilon_c$尚未定稿，需用开发集噪声与采集重复性选择，当前不捏造阈值和通过率。

外层重算对应与可见性，内层解有界增量，接受后重新融合原始深度和图对象；拒绝则恢复轨迹/深度/关联状态。停止条件包括可观测方向耗尽、留出收益不足、支持覆盖下降、达到预算或反证上升。不是轮数越多越好。

### 3.7 能修复什么、不能修复什么

可尝试修复：有重叠和约束的轨迹漂移、能与运动区分的低频深度偏差、在独立标定/时间信息充分时的RGB-D配准偏差；目标是减少重复表面、边界错位及错误跨帧身份。不能保证修复：完全失跟且无重新定位依据、无纹理且仅单平面约束、未拍到的把手、低分辨率不存在的细节、未知非刚性运动、透明/镜面深度假值。

这项机制必须先用小批量真实采集证明值得实现扩展。高精度数据的受控退化用于检验已知扰动是否能恢复；真实低质采集用于检验模型外误差。只恢复人为注入的SE(3)扰动，不足以宣称解决普通RGB-D采集问题。

## 4. 当前可运行主干与新算法接入位置

### 4.1 来源、命名与运行状态

唯一活动工程为 `/home/lewisliu/RealSG`；依据 PartAware-v19 提交 `dd8c09fae97539ea9f19efe4e522b8baaaa907d2`，本次清理前活动HEAD为 `b47bb8f87af9c4484a751285e0fa3f40eb768fe3`。没有强制回退或创建分支。旧 `/home/lewisliu/PartAware-SG` 是指向同一活动工程的兼容软链接，不是第二份代码。

自有包已更名 `scannet/script/realsg`，入口为 `run_realsg.sh`（直接转发参数）、`scannet/script/run_pipeline.py` 与 `scannet/script/run_realsg_parts.py`；旧RAM/Florence默认shell入口已替换。默认注册表直接使用核验的v19组件，移除了旧对照profile依赖和自动AP后处理；不用再设置 `PARTAWARE_COMPARISON_PROFILE`。旧图中的 `partaware_*` 原生扩展字段及原结果目录保留来源语义，不盲改外部契约和历史证据。原ScanNet-SG、OP3DSG、VLPart及基础模型署名保留。

主环境为 `/home/lewisliu/miniconda3/envs/scannet-sg/bin/python`，SAM3使用独立 `sg-sam3` 环境，部件依赖保留 `.venv-vlpart`。当前不训练，不替换模型，不调用新的付费API。已完成三场依赖签名语义/SAM3缓存；缓存命中耗时不等于新设备首次端到端成本。

### 4.2 从原始输入到完整图

1. **原始输入与约定核查：** RGB、原始深度、标定、时间戳、原轨迹；检查单位/方向/同步/覆盖，保存原始哈希与映射。
2. **新采集修复组件，待实现：** 第3节算法输出独立修复manifest、轨迹和深度校正字段；原始文件不覆盖。输入已足够准确时允许原样通过。
3. **既有识图与可见实例：** `gpt_recognition.py`、`sam3_frontend.py`；真实RGB分类与描述、概念掩码、DINO/SBERT特征。无缓存首次识图的模型访问/费用须单独说明。
4. **实测跨帧融合：** `op3dsg_fusion.py`、`multiview_association.py`、`instance_consensus.py`；保留未匹配和歧义，不依赖分类文字“创造”深度点。
5. **整体—部件组织和几何核验：** `vlpart_graph.py`、`realsg/fusion.py`、现有表面/所有权组件；实测与形状假设分开，未知不补作GT。
6. **原生发布：** `canonical_geometry.py`、原 `TopologyMap`；实例云、对象/部件、真实向量、框、距离与关系、来源同时发布。
7. **只读一致性验收与人工抽样：** `validate_pipeline.py` 检查已有图，无自动性能评估/基线/训练钩子；原版viewer显示真实图。

**第2项尚未实现，其余为既有可运行构图主干。** 不能把更名、175项检查或三场可视化写成新修复算法已能工作。构图中的体素化、Hungarian、候选过滤、ID分配和语义请求是硬离散/外部操作，不把它们误写成可回传的训练路径。

### 4.3 修复接口约束，供下一项实施

输入保持 `scan_id,frame_id,rgb,depth,pose,intrinsics,depth_scale,depth_type,pose_convention,length_unit`；ZED需补设备实际外参和每模态时间戳，不能从3RScan复制。原始和修复manifest独立，修复记录包含释放/冻结变量、规范锚、支持/反证、迭代步、可观测秩、留出帧、拒绝/回滚原因及源码/输入哈希。

输出点需要 `(scan_id,frame_id,depth_pixel,local_mask_id)` 来源，重融合建立新点索引到原始测量的映射。对象可一对多/多对一变化，必须保存旧对象到新对象的证据映射。默认不得覆盖 `partaware_v19` 现成结果；未来修复产物放真实 `/home/lewisliu/datasets/scannet-sg-processed/` 下的RealSG专属目录，保留原始输入根。

此处只定接口，没有编写空壳“已实现修复器”，也未批量生成新图。

### 4.4 新手机序列的实际接入：标定统一化、免费语义与资源恢复

本轮在既有主干上新增 `scannet/script/prepare_arkitscenes.py`，没有替换SAM3、DINO、VLPart或SAM-H权重，没有训练。官方 `TrajStringToMatrix` 将文件中的世界到相机外参求逆，本适配器用Rodrigues求旋转再求逆得到相机到世界位姿；深度uint16毫米转米。三者都来自官方源码，不从常见ARKit约定猜测。扫描使用ARKitScenes官方处理坐标，不能直接套用ARKit SDK的Y-up命名。

该序列逐帧焦距变化，现有多个Python组件及原生输入约定共用一个相机模型，所以先做**纯内参统一化**。目标内参取第一个合格原始帧，不拟合结果；对目标像素按下式反向查原始像素：

`u_src=(u_target-cx_target)*fx_src/fx_target+cx_src`，`v_src=(v_target-cy_target)*fy_src/fy_target+cy_src`。

它使相机射线满足 `K_src^-1 q_src = K_target^-1 q_target`，对应式(1)。RGB双线性采样，实测深度/置信度最近邻，越界深度置未知。最近邻带来每轴至多半个原始像素的位置量化，边界不连续处不能忽略；不生成新深度值、不填洞、不优化位姿。每帧保留浮点RGB源像素、整数深度源像素、有效域、原/目标内参和源文件哈希。首次运行manifest中的`depth_values_modified=false`表示没有更改采样到的深度数值，并不表示没有重采样；交付适配器已明确拆为`depth_samples_resampled=true`与`new_depth_values_synthesized=false`，原运行manifest不改以保持语义收据哈希。接入兼容性处理不能充当新修复算法成果。

新增显式参数 `--local-ram-checkpoint`，调用已有RAM++原生4585词表和模型阈值，从实际RGB生成标签；SAM3仍结合原有室内词表查询。`recognition_provenance.json` 记录checkpoint、源码、manifest、每帧RGB/标签SHA，进入SAM3前核验RGB及标签未变。不伪造`relay_gpt`收据，不调用付费API。这里的描述就是预测类别名称，没有凭空产生属性，也不能将它等价为已核验v19的GPT分类质量。DINO256、SBERT384与部件CLIP RN50 1024均来自原有真实模型，互不混用。

首次运行在VLPart与SAM-H同时占用CUDA时显存溢出，完整失败日志保留。最小兼容修复增加 `--part-sam-device cpu`：仅把同一个SAM-H放到CPU，VLPart仍在CUDA；没有部件检测时不编码SAM图像。从`parts`阶段恢复成功，临时部件目录仅在构建完成后发布。默认设备保持原设置，既有3RScan产物不改。代价是部件阶段约5分钟CPU/GPU混合推理，不能宣称全GPU实时构图。

## 5. 真实结果：三场既有图与新手机输入

### 5.1 真实来源与检查范围

三场ID由用户确认，为不同物理环境的3RScan test reference，**不是同场景三次扫描**。此前已从真实RGB-D、签名语义响应和SAM3缓存运行v19，不是旧RealSG图改名。共166个选用帧，不等于全扫描帧。对象云、原生图、文本和视觉特征、运行日志、六张原版viewer截图均保留。本次未重新构图；迁移后实际再运行20c原版viewer，显示25节点、25框、299边并成功截图，原图未修改。

| scan ID | 选用帧 | 对象 | 空间边 | 实测对象点 | 历史缓存构建秒 | 部件候选 / part_of |
| --- | --- | --- | --- | --- | --- | --- |
| `20c993bb-698f-29c5-8569-0db38352364f` | 46 | 25 | 299 | 29339 | 135.464 | 0 / 0 |
| `751a5598-fe61-2c3b-8cf2-1c23632af9b4` | 60 | 57 | 346 | 42655 | 150.012 | 12 / 3 |
| `634d11cd-6833-255d-8c5c-2b0cf661494a` | 60 | 74 | 1207 | 39633 | 157.122 | 1 / 0 |

共156个对象、1852条空间边、13个部件候选与3条part_of。数量不证明正确性。现有固定抽样：按数值ID等距取每场6对象，取最早观测；RGB按序列四分位取4帧；三维用固定正反视角。它是诊断，不能估计总体误差率。原证据见[运行](restoration/3rscan_execution.json)、[原版截图](restoration/3rscan_visualization.json)、[固定18对象](restoration/object_checks.json)。

本次迁移后再次用原生Python类验证三场，节点/点ID、256/384维、OBB包含、边距离/方向、部件父归属及无悬空引用通过；三份图SHA与迁移前完全一致。见[当前读取验证](restoration/reset_graph_validation.json)和[原图哈希](restoration/reset_existing_graph_hashes.json)。当前未重新运行C++读取器，也没有得到修复效果结果。

### 5.2 20c993bb-698f-29c5-8569-0db38352364f

实际结果目录：`/home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/20c993bb-698f-29c5-8569-0db38352364f`。

固定ID为1、12、35、49、56、78。sign/chair/paper/plant pot有RGB支持；ID49 framed picture较模糊，单帧证据弱。ID78 book在frame000003仅是很窄边条，三维跨度约0.172×0.022×0.013米，完整书身份与几何范围不可靠，尚不能据此断言不存在。IDs10/78同名且中心相距0.0272米，是需要多视角检查的疑似重复，未确认/删除。299边接近25节点完全图的300边，这是距离关系生成规则问题。

![固定序列原始RGB：20c993bb-698f-29c5-8569-0db38352364f](figures/3rscan_v19/20c993bb-698f-29c5-8569-0db38352364f_raw_rgb.jpg)

![原生Scene Graph正向：20c993bb-698f-29c5-8569-0db38352364f](figures/3rscan_v19/20c993bb-698f-29c5-8569-0db38352364f_front.png)

![原生Scene Graph反向：20c993bb-698f-29c5-8569-0db38352364f](figures/3rscan_v19/20c993bb-698f-29c5-8569-0db38352364f_reverse.png)

![固定6对象与原始RGB证据：20c993bb-698f-29c5-8569-0db38352364f](figures/3rscan_v19/20c993bb-698f-29c5-8569-0db38352364f_object_evidence.jpg)

已实测同一入口和参数的完整交互命令（去掉截图参数即可交互）：

```bash
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET \
XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true \
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python \
/home/lewisliu/RealSG/script/visualize_map.py \
--map_ply_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/20c993bb-698f-29c5-8569-0db38352364f/instance_cloud_cleaned.ply \
--topology_map_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/20c993bb-698f-29c5-8569-0db38352364f/topology_map.json \
--show_bboxes --show_edges --node_radius 0.02
```


### 5.3 751a5598-fe61-2c3b-8cf2-1c23632af9b4

实际结果目录：`/home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/751a5598-fe61-2c3b-8cf2-1c23632af9b4`。

固定ID为1、19、70、150、185、236。box和computer monitor有可见证据；radiator部分可见、cup模糊。ID185在frame001187显示为储物柜门，而生成name为door：名称过泛且整体/部件粒度错位；不能当成独立房间门解释。尚未按手工判断改节点或向量。

![固定序列原始RGB：751a5598-fe61-2c3b-8cf2-1c23632af9b4](figures/3rscan_v19/751a5598-fe61-2c3b-8cf2-1c23632af9b4_raw_rgb.jpg)

![原生Scene Graph正向：751a5598-fe61-2c3b-8cf2-1c23632af9b4](figures/3rscan_v19/751a5598-fe61-2c3b-8cf2-1c23632af9b4_front.png)

![原生Scene Graph反向：751a5598-fe61-2c3b-8cf2-1c23632af9b4](figures/3rscan_v19/751a5598-fe61-2c3b-8cf2-1c23632af9b4_reverse.png)

![固定6对象与原始RGB证据：751a5598-fe61-2c3b-8cf2-1c23632af9b4](figures/3rscan_v19/751a5598-fe61-2c3b-8cf2-1c23632af9b4_object_evidence.jpg)

已实测同一入口和参数的完整交互命令（去掉截图参数即可交互）：

```bash
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET \
XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true \
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python \
/home/lewisliu/RealSG/script/visualize_map.py \
--map_ply_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/751a5598-fe61-2c3b-8cf2-1c23632af9b4/instance_cloud_cleaned.ply \
--topology_map_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/751a5598-fe61-2c3b-8cf2-1c23632af9b4/topology_map.json \
--show_bboxes --show_edges --node_radius 0.02
```


### 5.4 634d11cd-6833-255d-8c5c-2b0cf661494a

实际结果目录：`/home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/634d11cd-6833-255d-8c5c-2b0cf661494a`。

固定ID为4、78、121、143、230、260。ID4 desk在frame000004只覆盖工作台窄部分，完整对象范围不足。ID78 workbench框较大，有混入台面/下方的风险，但未逐点证实误合并。box/paper有RGB支持；ID260 panel为局部板件，整体/部件粒度含糊。IDs136/138 box中心相距0.0388米，密集tape roll也有近邻，只标疑似重复，不等同已确认重复。

![固定序列原始RGB：634d11cd-6833-255d-8c5c-2b0cf661494a](figures/3rscan_v19/634d11cd-6833-255d-8c5c-2b0cf661494a_raw_rgb.jpg)

![原生Scene Graph正向：634d11cd-6833-255d-8c5c-2b0cf661494a](figures/3rscan_v19/634d11cd-6833-255d-8c5c-2b0cf661494a_front.png)

![原生Scene Graph反向：634d11cd-6833-255d-8c5c-2b0cf661494a](figures/3rscan_v19/634d11cd-6833-255d-8c5c-2b0cf661494a_reverse.png)

![固定6对象与原始RGB证据：634d11cd-6833-255d-8c5c-2b0cf661494a](figures/3rscan_v19/634d11cd-6833-255d-8c5c-2b0cf661494a_object_evidence.jpg)

已实测同一入口和参数的完整交互命令（去掉截图参数即可交互）：

```bash
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET \
XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true \
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python \
/home/lewisliu/RealSG/script/visualize_map.py \
--map_ply_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/634d11cd-6833-255d-8c5c-2b0cf661494a/instance_cloud_cleaned.ply \
--topology_map_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan/634d11cd-6833-255d-8c5c-2b0cf661494a/topology_map.json \
--show_bboxes --show_edges --node_radius 0.02
```


### 5.5 生成问题、显示问题与尚未定位

生成层已见：局部几何对应完整对象名称、柜门粒度混淆、统一近邻边过密。疑似重复和workbench可能误合并需要多视角原观测进一步确认，不能写成根因。原图自身的侧转与3D默认相机方向不同，不足以判断pose方向错误；当前没有证据声称已发现轨迹漂移量。

显示层：实例ID色用来区分对象，不是原RGB纹理；对象name/ID可从真实图及证据图读取，默认窗口不启用picking，不能宣称每个文字标签都悬浮显示。密线来自真实边集合而非渲染凭空加线。原生截图已实际目视检查；Windows窗口抓取曾抓到背景，未把那张截图当验收成果。

### 5.6 3RScan输入与已下载组

已有核查确认可用的三场原始目录为 `/home/lewisliu/datasets/3rscan/<UUID>`，对应独立manifest为 `/home/lewisliu/datasets/scannet-sg-input/3rscan/<UUID>/manifest.json`。三者均是官方test中的不同reference组。完整组与下载情况见[数据收据](restoration/3rscan_data_check.json)，官方元信息保留为[3RScan.json](restoration/3RScan.json)及[test列表](restoration/3rscan_official_test.txt)。

| reference | 官方rescan | 本地rescan |
| --- | --- | --- |
| 20c993bb… | `20c993b9-698f-29c5-87f1-4514b70070c3` | 未下载 |
| 751a5598… | `751a55a9-fe61-2c3b-8e89-f44525dd6f15`；`751a5592-fe61-2c3b-8f3b-7440579b4138` | 均未下载 |
| 634d11cd… | `634d11cf-6833-255d-8fbc-ed09c93a8d35`；`634d11d1-6833-255d-8d07-73e59b2db4a9` | 均未下载 |

RGB960×540、depth224×172、深度shift1000、光轴z米制、相机到世界位姿已逐帧检查。所选46/60/60帧无缺文件或非法旋转，行列式范围约0.9999986–1.0000014。精确帧ID、原始路径和SHA在manifest/输入validation中，生成不读取语义GT、对象对应或官方reference对齐。

当前输入接口已接入这三场，没有替换v19主干或增设可训练模块。前端缓存是已取得的付费识图响应，本次无新增请求；“从原始RGB-D可复现”以保留相应签名缓存和本地模型为前提，不等于可免费重新调用远端模型。


### 5.7 ARKitScenes原始手机扫描：已跑通完整图，质量仍未验收

**选择与阅读先于生成。** 选择官方文档下载示例 `47333462`，`visit_id=467138`，Training；在看到生成图之前固定选择，不挑好结果。联网核查综述的表征一致性与数据评价部分，并阅读ARKitScenes原文的采集/GT生成与深度修复章节、Hydra的多层图修正、S-Graphs2.0的分层优化，以及BundleFusion的重新积分机制。[阅读来源与PDF哈希](restoration/arkitscenes_47333462/reading_sources.json)保留核查范围。

- [ARKitScenes原文](https://arxiv.org/abs/2111.08897)与[官方RAW说明](https://github.com/apple-aiml-research/ARKitScenes/blob/main/raw/README.md)：普通iPad LiDAR的256×192实测深度包含传感器固有伪影，不能用FARO渲染高分辨率深度代替。低分辨率不是严重位姿漂移的证据。本轮只取原始lowres RGB、depth、confidence、intrinsics和轨迹，不取家具标注、FARO或改进位姿。
- [SceneFun3D官方说明](https://scenefun3d.github.io/documentation/dataset/file-structure/)：其高分辨率图像与ARKit位姿不同步，插值及原有误差在部分情况下造成约1–2厘米错位；它使用SuperGlue/COLMAP重新定位，高分辨率深度由FARO渲染。该结论不能外推为所有原始低分辨率序列严重漂移，也说明“再跑COLMAP”不是尚无人做过的创新。
- [Hydra](https://arxiv.org/abs/2201.13360)第四节：闭环修正嵌入形变图，随后插值网格、重算对象框和撤销错误合并。可借鉴**修正必须传播到全部图层且能回滚**，不等于它已解决原始深度偏差或物体/部件歧义。
- [S-Graphs2.0](https://arxiv.org/abs/2502.18044)：按楼层、房间和局部窗口优化并限制不合理闭环；原系统输入是3D LiDAR与里程计，不能未经验证当成现成RGB-D细物体修复器。[BundleFusion](https://arxiv.org/abs/1604.01093)将稀疏对应与密集几何/光度优化结合，位姿改变后撤销旧积分并重新积分；本项目未来重新构图应遵守同样的测量一致性原则，本轮未复现这两个系统。

**输入与固定采样。** 官方资产下载约361.19MB，原始压缩文件与解压共约748MiB，均在Ubuntu。RAW有3610帧深度，596帧同时具备所需模态和5毫秒内轨迹；其余不插值补造位姿。按时间排序后等间隔取24帧，跨度59.492秒，最大位姿时间差0.499毫秒。此降采样用于小样本可行性，不能推断全序列处理耗时或细物体覆盖上限。

|已实际计算的输入量|结果|能说明什么|
|---|---:|---|
|原始RGB和深度尺寸|256×192|细部信息先天受像素限制，上采样不创造观测|
|24帧原始有效深度比例均值|100%|本片段不存在“大片零深度”证据；稠密深度不代表测量真实完整|
|有效像素低/高置信度比例均值|2.704% / 93.864%|来自设备置信图，不是精度真值或概率校准|
|逐帧fx、fy范围|211.786–214.558像素|必须处理变化内参；不可直接平均|
|统一化后最小有效像素域|97.284%|越界设未知，保留源像素映射|
|固定32对相邻合格帧的表面残差|每对绝对深度残差中位数的中位数3.169毫米|相邻对≤0.2秒、步长3、3×3邻域深度跨度<0.1米；不是轨迹ATE，也不能检测所有累计漂移|

上述残差混合深度、轨迹、量化、遮挡与近似对应误差；相邻ARKit深度还可能时序相关。因此**尚无证据将此序列认定为严重位姿偏差数据**。它适合先核查消费级低分辨率输入，但若研究修复漂移，需要同序列远距离回访对应或独立参考，不能从图不好就倒推出轨迹坏。[输入诊断收据](restoration/arkitscenes_47333462/input_quality_receipt.json)包含逐对数值与规则。

![按固定时间采样的全部原始RGB，未按输出挑选](figures/arkitscenes_47333462/source_rgb.jpg)

**实际端到端结果。** RAM++本地标签→SAM3→原DINO/SBERT→实测跨帧关联→原ScanNet-SG图→VLPart/SAM-H部件→统一几何和关系发布全部运行完成。新图含47个对象、27个已确认部件、36个暂定部件、19条确认part-of边、467条空间边；47个对象对应93,748个原生实例色编码点。暂定部件不冒充确认对象，27个确认部件也并非全部已有父关系。原始RGB-D彩色场景点云237,173点，包含对象以外观测，不能和实例云混同。

原生Python读取与点云ID/包围盒/向量维度/关系检查通过；直接编译调用现有 `include/topology_map.h::TopologyMap::load` 也读取47对象和467边成功。C++只读取原生对象/空间图，部件扩展由Python另外核验，不能把C++忽略扩展字段说成验证了部件。全部178项现有和新增输入检查通过；这些是工程一致性证据，不能替代语义质量。[运行与产物哈希](restoration/arkitscenes_47333462/run_receipt.json)、[Python检查](restoration/arkitscenes_47333462/native_integrity.json)、[C++检查](restoration/arkitscenes_47333462/native_cpp.log)可复查。

首次语义阶段到最终发布共703.8秒，包含显存失败、诊断和恢复等待，不是纯算法计时。SAM3实际帧推理合计218.1秒，峰值已分配显存约4.97GiB；部件恢复约308.6秒。原生viewer实际启动截图，显示47节点、47框和467边，未新建图渲染器，未开启picking。原始彩色点云预览只作输入对照，不充当场景图成果；两幅视图分别按各自点集自动取景，不能直接以屏幕位置比较对象。

![原始手机RGB-D按原位姿投影的彩色场景，仅作输入对照](figures/arkitscenes_47333462/raw_color_cloud.png)

![原版ScanNet-SG viewer显示真实TopologyMap、实例点云、对象节点、框及实际关系](figures/arkitscenes_47333462/scene_graph.png)

**固定规则的具体错误，而非漂亮截图筛选。** 在检查最终图前，固定每4帧取0/4/8/12/16/20，检查最小8个对象ID，另以三厘米双向表面覆盖筛查前三对潜在重复。原始框/ID与实际RGB对应如下；这只是诊断，不估计总体准确率。

![固定六帧与真实对象ID/类别对应，含无检测画面](figures/arkitscenes_47333462/fixed_observations.jpg)

|场景对象/帧|实际可见证据及问题|归因边界|
|---|---|---|
|ID7，帧0/1/23|贴在地砖上的海报最终为book；前端确有poster和framed picture观测，跨帧别名/投票后为book|语义/身份聚合错误，不能归因为位姿；约30×27厘米薄片尺寸本身并不荒谬|
|ID1/2/3/5/6，帧0/1/23|五块地砖被独立对象化；ID10为相邻rug|不是全部重复；属于材料表面与对象粒度混杂，地砖关系不是家具关系|
|ID14，帧3/5|实际墙上画框，framed picture，约29×25厘米薄片|本固定样本中的合理对象；没有因此推断全部类别正确|
|帧8，床区域|bedding、mattress、pillow与bed frame多个对象层级并列|有真实物理内容，但“整床—部件”层级尚未统一，不自动宣布错误合并或正确多粒度|
|帧16|墙上复杂装饰清晰存在，却无对象输出|实际漏检，不得因只抽已生成节点而忽略|
|ID71/72、ID30|blue、room进入对象层|RAM标签包含属性/场景词，`names_for_frame`只排wall/floor/ceiling；后续未建立实体词类型检查。属于免费语义路径的确定接口缺陷|
|ID65/73|computer desk与desk，三厘米双向覆盖36.3%/34.2%|潜在桌面碎片或重复，需要共同可见原始mask核查；覆盖不足以直接判定整物重复|
|ID59/72|chair与blue，三厘米覆盖26.6%/62.7%|同椅子与属性区域竞争的强疑点；几何和身份均需保留来源核验|
|固定前五条空间边|都为next to，端点为地砖节点，距离约0.24–0.66米|距离计算及端点一致，但没有证明支撑、包含或功能；关系网过密并非丰富关系语义|

[抽样协议](restoration/arkitscenes_47333462/inspection_protocol.json)与[对象/边/重复疑点原始数值](restoration/arkitscenes_47333462/fixed_inspection_data.json)保留完整对应。上述错误未经手工修饰后重新报成好结果。本轮不为追求更好图片调参、不创建新编号或训练对照。**完成的是新数据端到端可运行性；尚未通过可作为高质量自动数据集的验收，也没有实现或证明新修复收益。** 下一步应先解决通用实体词约束和身份/层级一致性，再用独立证据确定是否需要轨迹或深度修复，避免用位姿算法解释所有语义失败。

真实路径：

- 原始输入：`/home/lewisliu/datasets/arkitscenes/raw/Training/47333462`。
- 标定统一化与显式映射：`/home/lewisliu/datasets/scannet-sg-input/arkitscenes/47333462`。
- 本轮原生图、原始场景彩云、实例云、部件与所有日志：`/home/lewisliu/datasets/scannet-sg-processed/realsg_mobile/arkitscenes/47333462`。
- 报告图片：`/home/lewisliu/RealSG/docs/figures/arkitscenes_47333462`，原始文件不迁到Windows，不改现成v19三场结果。

从原始数据复现适配命令（输出目录必须尚不存在，防止覆盖）：

```bash
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python \
/home/lewisliu/RealSG/scannet/script/prepare_arkitscenes.py \
--raw /home/lewisliu/datasets/arkitscenes/raw/Training/47333462 \
--output /home/lewisliu/datasets/scannet-sg-input/arkitscenes/47333462 \
--frames 24
```

已实际执行的主流程命令与恢复命令；全新运行直接在首次命令加 `--part-sam-device cpu` 可避免本次相同的模型驻留峰值，但此合并命令未再完整重复计时：

```bash
cd /home/lewisliu/RealSG
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ./run_realsg.sh \
--manifest /home/lewisliu/datasets/scannet-sg-input/arkitscenes/47333462/manifest.json \
--processed-scene /home/lewisliu/datasets/scannet-sg-processed/realsg_mobile/arkitscenes/47333462 \
--local-ram-checkpoint /home/lewisliu/models/ram/ram_plus_swin_large_14m.pth

OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 ./run_realsg.sh \
--manifest /home/lewisliu/datasets/scannet-sg-input/arkitscenes/47333462/manifest.json \
--processed-scene /home/lewisliu/datasets/scannet-sg-processed/realsg_mobile/arkitscenes/47333462 \
--start-stage parts --part-sam-device cpu
```

已实际成功的完整图截图命令，删除最后的 `--screenshot ...` 两项即可交互旋转原图，默认不开picking：

```bash
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET \
XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python \
/home/lewisliu/RealSG/script/visualize_map.py \
--map_ply_path /home/lewisliu/datasets/scannet-sg-processed/realsg_mobile/arkitscenes/47333462/instance_cloud_cleaned.ply \
--topology_map_path /home/lewisliu/datasets/scannet-sg-processed/realsg_mobile/arkitscenes/47333462/topology_map.json \
--show_bboxes --show_edges --node_radius 0.02 \
--screenshot /home/lewisliu/datasets/scannet-sg-processed/realsg_mobile/arkitscenes/47333462/scene_graph.png
```

## 6. 数据生产、零样本边界与独立人工验收

### 6.1 两类输入与目前缺口

高位姿精度公开数据用于扩展对象—部件层级、核对流程和受控退化诊断；真实低质量设备输入用于新修复算法。3RScan三场是可检查的构图起点，不应为了证明修复有效而先宣称它们原有位姿很差。当前没有测得三场内部漂移。用户报告的20个ZED场景、每场3–4次扫描、已跑COLMAP，是潜在真实采集子集；尚未定位原文件、标定、时间戳和修复轨迹，不能计入已处理资源或声称有修复收益。

下一项算法实现前必须核验ZED的深度含义、单位、RGB-D注册方式、左右相机/深度外参、同步、坐标方向、COLMAP尺度与原里程计关系，并保留未修复版本。仅有导出点云而无原始RGB-D/时间对应，会限制可研究的变量，不能事后凭空补齐。本轮已补一个ARKitScenes消费级原始输入，其低分辨率已证但严重轨迹漂移未证；ZED缺项仍阻止对该采集的修复结论。

### 6.2 小批量、冻结、批量与抽样

生产顺序为：小批量开发核验采集修复和构图 → 固定代码/模型/提示词/门控/层级规范/抽样规则 → 自动批量构建 → 独立人工盲标抽样 → 按预先容差发布或拒绝。修复参数是每次采集的几何求解，不是训练网络；冻结的是方法与规则，运行时仍需正常计算数据相关对应。

“zero-shot”限定为不在待构建数据集上进行模型参数训练。它不证明基础模型从未见公开场景或类别，也不掩盖历史场景驱动规则开发。现有提示词偏好完整物体，尚未证明适合通用细粒度资源；后续在开发集修改后必须锁定，不能在最终抽样结果上反复调到通过。

规模同时报告独立物理环境、扫描、有效图、对象、确认部件和实际关系；失败/拒绝/未处理场景也入账。一个场景的三次扫描或三个粒度不是三个独立环境。数据发布还需核查原数据与模型许可、派生标注及实际分发条件，不能因流程可运行就默认可以重发全部图像。

### 6.3 3%或5%是预算，不是充分验收

先定义用途、关键错误、容忍度、未知项和区间准入；再按物理场景、设备质量和场景类型分层随机抽样。重复扫描按物理环境成簇，避免把同源节点当独立样本。人工先不看自动图，标注可观察对象、部件与关系，再与生成图比较。既查已有节点的误报，也从独立覆盖区域查漏检，否则无法发现“模型没有生成所以没被抽到”的实体。

若第h层有 $N_h$ 个物理环境、抽 $n_h$ 个，场景错误比例为 $e_{hi}$，平均每场错误率估计为

$$
\widehat e_{\rm scene}=\sum_h\frac{N_h}{N}\frac1{n_h}\sum_{i\in S_h}e_{hi}. \tag{28}
$$

这不是节点加权错误率。另列对象/部件/关系分母和场景分布，用适合设计的分层成簇区间；小场景数bootstrap同样不稳定。几何查同输入的重影、尺度、边界和对象位置，语义查可见内容与整体/部件粒度，关系查证据与矛盾；不恢复AP排行榜。

独立同分布二项近似下，若n场完整检查且零关键失败，95%单侧失败概率上界为

$$
p_U=1-0.05^{1/n}. \tag{29}
$$

30场约9.50%，50场约5.82%，100场约2.95%；有限总体不放回、分层与成簇需相应修正。这说明“只抽3%/5%而差别不大”需要预先界定差别和统计精度，不能自动宣布整批数据可靠。抽样通过也不把未查节点改称逐项人工GT。

### 6.4 方法检验不等于恢复旧分割打榜

新方法必须回答是否真的修复采集，而非靠删点、降分辨率或换模型改善观感。至少保留同一批输入的原轨迹、现有COLMAP初始化与新修复轨迹，固定后续构图流程，检查留出测量、物理尺度和具体对象变化；仅在定位新机制作用时做最小必要拆分，不增加编号实验矩阵。

受控退化有已知扰动可验证可恢复性，但不能代表所有真实设备噪声。真实采集可用未参与拟合的观测、独立尺度/标定、重复覆盖及盲标检查，披露不可观察区域。没有高质量几何真值时，不能把内部残差下降称为绝对精度提高。低纹理/单平面/同步错误反例必须保留，失败数据不能从统计中消失。

## 7. 当前代码验证与尚未证明的判断

### 7.1 本次实际执行

- 直接删除已核验的旧RealSG工程、旧分割评价/对照入口、废弃模型及其派生产物；原始数据、v19图、签名语义缓存和必要依赖保留。
- 活动工程迁入 `/home/lewisliu/RealSG`，自有包和部件入口改名，默认运行无需旧对照profile；原生输出契约与来源标记保留。
- 原175项加3项手机适配/语义来源检查共178项通过。注册表与清理前的有效v19阶段核对，仅删除自动AP后处理。命令为主环境下 `python -m unittest discover -s scannet/script/tests_realsg -v`，需设置 `PYTHONPATH=/home/lewisliu/RealSG/scannet/script`。
- 三场已有图读取和一致性检查再次通过，三份图SHA不变；本轮ARKitScenes完整重建、原生Python/C++读取和原版viewer截图也已通过。没有以接口通过冒充新修复算法或语义质量验收。
- 新修复设计的合成数值检查：点到平面右扰动雅可比最大有限差分误差约 $7.99\times10^{-11}$；式(26)条件消元与完整线性求解一致；单残差反例秩退化；开关解析解有限差分驻点为0。见[数学计算收据](restoration/reset_repair_math_check.json)。这不是任何真实采集的统计结果。

### 7.2 研究判断

**可以继续实施小批量新算法原型，不能开始大规模生产或宣布新方法有效。** 局部雅可比、Schur消元与规范退化的数学关系成立；只有固定对应、小扰动、局部静态及正确噪声模型时，局部下降才有意义。硬对应变化、错误掩码、非刚性和遮挡可破坏这些条件。

新机制是否在真实低质输入上优于现有修复、是否保留细结构、是否改善对象身份和图，以及是否具有足够原创性，均未验证。当前三场证明既有主干能产生完整原生图，也暴露语义粒度、局部几何和过密关系问题；不能支撑新算法性能结论、完整多粒度覆盖或大规模标签正确率。

本轮已得到消费级输入的实际图与失败案例。后续先修复免费语义路径中实体词与属性/场景词混入问题，定位别名和部件层级，再对同一原始数据核查长间隔重访残差；仅在采集误差有证据且可辨识时实施第3节轨迹/深度修复。不会因需要新算法贡献就假定所有输入都必须修复；不启动训练、动态或全量生成。

## 8. 清理、版本与唯一维护入口

### 8.1 本次真正删除的范围

本次删除251个核验目标、65,061个文件/链接条目、21,670,777,558逻辑字节（约21.67GB）。包含已停用的旧RealSG/RealSG-v1克隆及专属派生文件、旧分割基线/结果、v19以前的重复processed产物、AP/对照驱动与产物、失败生成模型权重和无人使用的源码。先写逐文件路径/SHA/用途及版本来源，再按边界清单删除；不跟随软链接目标。

证据在现有 `docs/restoration`，不另造清理报告：[版本来源](restoration/reset_version_sources.json)、[主删除清单](restoration/reset_deletion_manifest.jsonl.gz)、[主统计](restoration/reset_deletion_summary.json)、[补充清单](restoration/reset_supplement_deletion_manifest.jsonl.gz)、[补充统计](restoration/reset_supplement_deletion_summary.json)、[有效注册表核对](restoration/reset_registry_validation.json)。删除逻辑字节不等于WSL虚拟磁盘立刻缩小。

`D:\RealSG报告`本次以Windows原生路径再次核验，目录已空，0文件/0字节；没有往里面生成新报告。更早一次清理的135.45GB及D盘删除记录仍保留为[历史收据](restoration/cleanup_summary.json)，不得把它与本次重复报成新增释放量。

### 8.2 保护与明确保留

原始 `/home/lewisliu/datasets/3rscan`、`scannet`、`scannet-sg-input`，现成 `scannet-sg-processed/partaware_v19`、签名 `gpt_vision_cache`，原始 ScanNet/ScanNet-SG，当前v19必要模型、环境与Git版本均保留。数据根不按名称整删。保留的v19目录中只删除废弃AP/对照文件，不改点云、图、缓存和生成收据。

PartAware旧路径兼容软链接、已有图内 `partaware_*` 字段、公共构建目录名、私有凭据环境变量/锁路径不盲目改写，以免破坏来源或运行依赖。旧OP3DSG声明文件与Grounded-Segment-Anything存在原先未提交变动，本次不覆盖；新算法不会以取消上游署名来冒充原创。原始ZED数据尚未定位，不在本次删除范围。`yoloe_frontend.py`中的ROI/掩码工具被SAM3和支撑发布实际导入，不能按旧模型文件名整删；未单独核验可拆卸性的公共推理环境暂保留，不宣称所有旧依赖已清零。

唯一维护源 `/home/lewisliu/RealSG/docs/RESEARCH_REPORT.md`；唯一正式HTML `/home/lewisliu/RealSG/RESEARCH_LOG.html`。原 `//wsl.localhost/Ubuntu-D/home/lewisliu/PartAware-SG/RESEARCH_LOG.html` 经兼容链接仍指向同一份文件。无需维护Windows平行报告。

### 8.3 报告与交付边界

已删除历史AP表、逐版榜单和废弃训练/分割研究队列，合并重复几何叙述；有效投影、误差传播、可见性、身份、表面、部件、形状验收和原生图数学留在正文。新增并置于主线的是**需要创造的新采集修复算法**、可辨识性、具体求导/数值反例、生产目标和主干连接，而非再给旧结果增加实验代号。

HTML采用左侧分级导航、离线内嵌MathJax SVG、可横向滚动表格与真实图片，静态检查公式/目录/本地资源链接。当前会话浏览器对本地文件访问曾明确拒绝，未绕过该限制；因此不声称本轮完成浏览器目视验收。三场三维截图来自此前实际运行的原版viewer，本轮ARKitScenes图截图也实际通过同一入口生成。此限制与原图运行成功是两件事。

## 9. 数学来源与实现依据

项目复用的数学原理必须署名，新采集修复仍需专门相关工作核查。以下链接是方法/源码依据，不是本轮声称新增复现。

- [ScanNet-SG官方工程](https://github.com/tud-amr/ScanNet-SG)：原生TopologyMap、读取与可视化；本地接口见 `script/include/topology_map.py`、`script/visualize_map.py`。
- [3RScan](https://github.com/WaldJohannaU/3RScan)：原始RGB-D与官方scan分组；官方对应/对齐仅离线核查，不注入构图。
- [SAM3](https://github.com/facebookresearch/sam3)：概念查询与可见mask；公共DINO256与SBERT384仍由各自真实模型生成。
- [VLPart](https://github.com/facebookresearch/VLPart)、[OP3DSG](https://github.com/AutoCompSysLab/OP3DSG)：部件模型、知识与融合适配；保留 `scannet/script/realsg/OP3DSG_NOTICE.md`。
- [MaskClustering](https://github.com/PKU-EPIC/MaskClustering)：多视角完整掩码共识方向；本项目规则不是其训练网络复现。
- [Open3DIS](https://github.com/VinAIResearch/Open3DIS)：二维掩码与三维实例证据的研究背景；没有重新把它加入基线比较或默认生成。
- [Sentence-BERT](https://aclanthology.org/D19-1410/)、[CLIP](https://proceedings.mlr.press/v139/radford21a.html)：不同特征空间必须分开。
- [AdaPoinTr](https://github.com/yuxumin/PoinTr)：既有选择性形状候选，不是新采集修复的真值来源。
- [COLMAP](https://colmap.github.io/)：图像SfM/BA和可用初始化；运行现成程序本身不构成本文待研究的方法贡献。
- Lie群局部线性化、鲁棒最小二乘、Schur补与SVD可观测性均为通用优化工具；本项目不能将这些标准工具本身宣称为原创。

- [ARKitScenes](https://arxiv.org/abs/2111.08897)、[官方数据说明](https://github.com/apple-aiml-research/ARKitScenes/blob/main/DATA.md)、[SceneFun3D数据接口](https://scenefun3d.github.io/documentation/dataset/file-structure/)、[Hydra](https://arxiv.org/abs/2201.13360)、[S-Graphs2.0](https://arxiv.org/abs/2502.18044)、[BundleFusion](https://arxiv.org/abs/1604.01093)：本轮实际阅读范围与哈希见第5.7节，方法启发与实际复现分开。
