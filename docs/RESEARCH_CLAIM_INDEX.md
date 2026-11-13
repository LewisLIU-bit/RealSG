# 采用路线与必要对照的结论索引

更新：2026-11-08。当前流程、数学、接口与计划只维护在[主建议报告](SCENE_GRAPH_IMPROVEMENT_PROPOSAL.md)。此表用于定位已有有效结果，不另铺单次实验报告。

| Claim | 可写的事实 | 原始证据 | 限制 |
|---|---|---|---|
| C-DENSITY-60 | cf同60帧，2.5cm为146,224点，1cm为651,278点 | [comparison](../../datasets/scannet-sg-processed/frontend_adapter_pilot/a2_density_20261104/comparison_density.json) | 只支持密度变化 |
| C-AP-DEVELOPMENT | cd有限v19/MV开发对照，保留工程评价 | [evaluation](../../datasets/scannet-sg-processed/frontend_adapter_pilot/a2_v19_comparison_20261104/evaluation/evaluation.json) | 60/20帧预算不等；非官方榜单和盲测 |
| C-NAME-REPAIR-V8-20261107 | cf固定116区/651,278点上输出92预测名、15严格支持名；0新增视角；原生读回/不变性通过 | [summary](../../datasets/scannet-sg-processed/frontend_adapter_pilot/a2_naming_v8_20261106/run_v1/result_summary.json)、[decisions](../../datasets/scannet-sg-processed/frontend_adapter_pilot/a2_naming_v8_20261106/run_v1/decisions.json)、[gallery](../../datasets/scannet-sg-processed/frontend_adapter_pilot/a2_naming_v8_20261106/run_v1/index.html) | 名称覆盖不是准确率；用户目视采用为开发基线不改旧run的质量状态 |
| C-POINT-QUALITY-AUDIT-20261107 | cf只读诊断完成，1475局部提名/1474未验证/1多来源保护/0隔离，651278行全保留 | [summary](../../datasets/research_records/source_quality_pilot_20261107/run_v1/audit/summary.json)、[run verification](../../datasets/research_records/source_quality_pilot_20261107/run_v1/final_verification.json)、[cards](../../datasets/research_records/source_quality_pilot_20261107/gallery_v1/index.html) | 只证明诊断工程贯通；预算及保护代理未知，未证明去噪质量提高 |
| C-A3-SINGLE-SCAN | 新环境131帧/784211点/48区，47预测名、26内部严格支持名、24视觉向量；135区域和24联合请求完成。精简成品索引15阶段、0缺失自有依赖 | [精简成品](../../datasets/realsg-products/3rscan_0988ea78/0988ea78-eb32-2e61-80ee-e4a44170bce9/product.json)、[原完整收据](../../datasets/scannet-sg-processed/a3_20261107/0988ea78-eb32-2e61-80ee-e4a44170bce9/run_v7/completion.json)、[结果](../../datasets/scannet-sg-processed/a3_20261107/0988ea78-eb32-2e61-80ee-e4a44170bce9/run_v7/v8/result_summary.json) | 只证明工程贯通和覆盖；用户目视认为对象质量不足、墙面过多，几何/语义准确性未独立验收 |
| C-STATIC-MATCHING | 两环境五扫四对，23几何提案含21已标注正确/2未知；召回21/62；特征MNN为6/62 | [freeze](../../datasets/scannet-sg-processed/opensga_pilot_20261103/evaluation/frozen_predictions.json)、[evaluation](../../datasets/scannet-sg-processed/opensga_pilot_20261103/evaluation/evaluation.json) | 非官方OpenSGA复现；GT不完整，扫描对相关 |

旧细节和原稿可从[完成时封存](../../datasets/research_records/a2_naming_v8_20261107_sealed/manifest.json)的source/docs按原相对路径回查。仅记录采用方法、有效实验、必要对照与论文图表；失败和被放弃工作无需继续整理。已有run不回写，新结论绑定新输入/代码/输出和评价收据。
