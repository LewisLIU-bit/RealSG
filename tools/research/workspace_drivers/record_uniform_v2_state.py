"""Record verified local source integration without inventing candidate AP."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v20_work"
BUNDLE = WORK / "coherent_identity_bundle_v2"
OUT = ROOT / "outputs"


def main():
    probe = json.loads((BUNDLE / "actual_source_probe/probe_receipt.json").read_text())
    queue = json.loads((BUNDLE / "queued_cycle/service_status.json").read_text())
    service = json.loads((WORK / "independent_entity_frontend/fullshape_v2_service_run/service_status.json").read_text())
    if (probe.get("complete") is not True or probe["actual_original_frames_consumed"] != 60
            or probe["AP_computed"] is not False or queue["state"] != "waiting_existing_source_GPU_job"):
        raise ValueError("Actual source probe and queued waiting process must be verified before publication")
    completed = [(row["scene"], row.get("complete_signed_v2_original_frames"))
                 for row in service["scene_results"] if row["exit_status"] == 0]
    status = ", ".join(f"{scene}: {frames} original frames" for scene, frames in completed)
    cleanup = json.loads((BUNDLE / "interrupted_control_cleanup.json").read_text())
    if cleanup.get("cleanup_completed") is not True or cleanup.get("frozen_originals_unchanged") is not True:
        raise ValueError("Interrupted control cleanup must preserve the frozen original cache")
    section = f'''### 27.16 统一v2来源接入、实际读入核验与持续执行队列

整套实体身份、最终点归属、精确最终排序、命名/部件权限和真实云图发布守卫保持同一策略。本次将独立输入消费者接到严格的fullshape v2来源，隔离于`v20_work/coherent_identity_bundle_v2`；原正在运行的前端及所有v1字节未改。消费者只接受同一模型签名、同一原帧序列的完整v2 index，不混合v1/v2，不把旧0015的14帧写成已消费。部分来源没有完成index时继续保持待办，完整域可用同一策略推进。

三个真实恢复控制经重新核验可复用：0011/0015/0019保留原context哈希，并验证失败归档、只修复内置模块枚举的代码差异、实际四份阶段副本、恢复完成和publish-only来源。新增三项真实恢复链/重绑定拒绝回归后，隔离WSL共60项契约测试通过；这不是准确率或新增方法族。三场原SAM锚点已经由唯一`prepare_stage_anchor_evidence`生产器实际准备；本次只准备证据，没有重跑这些控制的融合/模型。

0011的真实v2读入接口探针已经完成：从独立实测阶段云均匀取4096点，保留其真实原生所有权，以全部60个原RGB-D帧的已完成v2掩码生成标签/原像素绑定。来源签名、XYZ、标签、像素、相机中心及后续身份消费者契约通过；没有新模型前向、API、GT读取、节点发布或AP。采样仅用于限制接口核验的CPU内存，不能当作完整建图结果。探针初次把上游Open3D云交给只接受本候选最终二进制PLY的解码器，在创建输出前失败；已改为真实上游格式读入，候选算法和冻结前端未因此改变。

本次签署的三个关键声明为：continuation seed `f26a8c31c8309bf1120ccf8feb73c3f0241fd9409d286f06fcd6770392a463bb`，固定评价seed `6eb022643cc123d97478157506fc0451de790fadca83658e67557def60166253`，持续队列spec `68f75fbc7c002720d50c246c67abc787f52a9d6b77508e6fcc6bbe17a9642cf6`。七个可用域的输入/源码/模型/实际分数和最终云图继续分别绑定；已完成的ESAM和冻结v19结果直接引用，不重新推理。

`queued_cycle/service_status.json`已确认实际WSL队列进程{queue['pid']}处于等待现有来源GPU作业的状态，不是只写计划。后续顺序为：四个尚缺控制的实际阶段取证 → 统一完整候选融合/部件/最终云图重放 → 固定独立评价。新四域控制明确跳过独立GT发布后诊断；保留原canonical几何发布，不把GT带进构建。0025旧运行在VLPart阶段中断，没有阶段/完成收据，不能冒称已恢复；新合法目标与旧部分产物分开。控制或某域输入失败仍不阻止其他已完成来源的建图/评价，不自动重试前端。

旧0025中断副本已经清理141769655字节，保留逐文件哈希/大小、阶段日志及源缓存哈希的紧凑收据。删除前核实解析绝对路径位于指定失败控制根、没有活进程引用、没有可恢复阶段或完成收据；删除后复核原v19观测缓存不变。三份恢复控制、正式v19和历史成品均保留，新的四域控制目标尚未构建。这项清理不是新实验或收益。

第一轮CLI准备把等待v2 index的异常类因`__main__`与命名模块的重复导入记成`context_guard_failure/PendingIndependentInterface`；原始状态和退出1保留，含义是输入待办，没有失败的完整候选或可填AP。持续队列通过正常命名导入调用同一个公开`continue_coherent_cycle.main`，共享该异常类型；没有运行时替换函数，没有修改已冻结源。这一入口修正避免把待办写成算法失败。

记录时已由签署index验证的v2完整来源为：{status}；其余来源继续由原服务顺序执行。实时成功帧数以实际frame/index收据为准，状态中的初始missing数量不代表当前剩余。缓存、锚点和接口探针都不计完整云图/AP。正式默认仍v19，15方法族计数不增加、训练未启动；0050永久停止，0063没有共享识图缓存/地图/AP。010仍分别保留109GT历史严格框（`strict=False`、>=、平均.50–.95）与104可计GT共同观测点（>、平均.50–.90），都要相对冻结v19验证。全部目标尚未完成。

'''
    report = OUT / "RESEARCH_REPORT.md"
    text = report.read_text(encoding="utf-8")
    if "### 27.16 " in text:
        raise FileExistsError("Preserve the existing integration record; no duplicate section")
    location = text.index("## 28.")
    report.write_text(text[:location] + section + text[location:], encoding="utf-8")
    agents = ROOT / "AGENTS.md"
    with agents.open("a", encoding="utf-8") as stream:
        stream.write("\n### 15.23 2026-10-14统一v2消费者和持续队列\n\n" + section.split("\n", 1)[1])
        stream.write("\n后续首先读`coherent_identity_bundle_v2/queued_cycle`的service.pid/.exit/status、三个阶段log/.exit/started收据；队列实际运行时不得再启动missing_core_plan、continuation或固定评价的重复作业。仍同时核fullshape_v2_service_run状态，不改其冻结源。队列失败后先核具体阶段，不盲重试已完成域。原恢复索引、旧plan/seed/首次准备退出1保留。下一次实际云图成绩出来再据逐扫描退步继续成套一般修复，不因本节文档或60契约测试结束研究。\n")
    readme = OUT / "README_PartAware-SG.md"
    with readme.open("a", encoding="utf-8") as stream:
        stream.write(f"\n### Uniform v2 consumer and durable local cycle\n\nThe isolated `v20_work/coherent_identity_bundle_v2` consumes only complete same-source v2 original indexes. Sixty WSL contracts pass, including actual recovery-chain checks. A real 60-original/4096-measured-point source probe passes; it is an interface result, not full reconstruction or AP. Three existing controls and their original context hashes are reused. The signed local queue (WSL PID {queue['pid']}) waits for the existing source GPU worker, then runs four missing controls, the unified real cloud/graph candidate, and separate fixed evaluations. No source retries, new API requests, training or baseline inference are introduced. See report27.16, AGENTS15.23 and `queued_cycle/service_status.json`; running queues must not be duplicated. Formal default v19 and the stopped0050/uncached0063 boundaries remain.\n")
    receipt = dict(complete=True, report_source_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
        contract_tests=60, actual_source_probe=probe, queued_state=queue,
        complete_v2_sources=completed, candidate_AP_available=False, training=False, new_API_calls=0,
        initial_prepare_exit=1, initial_prepare_partial_source_misclassification_recorded=True)
    (BUNDLE / "integration_record.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(complete=True, report_source_sha256=receipt["report_source_sha256"],
        source_probe_passed=True, actual_queue_pid=queue["pid"], candidate_AP_available=False)))


if __name__ == "__main__":
    main()
