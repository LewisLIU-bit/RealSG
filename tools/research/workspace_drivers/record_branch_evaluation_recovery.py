"""Record real construction completion and isolated evaluation-entry recovery."""
import hashlib
import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
BRANCH = WORK / "branch_preserving_bundle"
RECOVERY = WORK / "branch_evaluation_recovery"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    preflight = read(RECOVERY / "recovery_preflight.json")
    queue = read(BRANCH / "queued_cycle/service_status.json")
    service = read(RECOVERY / "service/service_status.json")
    if queue["stages"][1]["exit_code"] != 0 or queue["stages"][2]["exit_code"] != 1:
        raise ValueError("Real full construction and failed evaluation entry required")
    if not preflight["failed_before_AP"] or len(preflight["actual_complete_construction"]) != 7:
        raise ValueError("Do not mislabel partial construction as complete")
    status_path = RECOVERY / "fixed_evaluation/evaluation_status.json"
    completed = [] if not status_path.exists() else [r["scene"] for r in read(status_path)["states"] if r["state"] == "evaluation_complete"]
    report = ROOT / "outputs/RESEARCH_REPORT.md"
    text = report.read_text()
    if "### 27.20 " in text:
        raise FileExistsError("Preserve existing recovery chapter")
    section = f'''### 27.20 七域构建完成后的评价入口恢复

branch_preserving_native_geometry的七域实际云图构建、canonical发布、来源/所有权/分数/部件/规范形状守卫全部通过，七个场景exit均为0，统一重放阶段exit0。旧队列随后评价阶段exit1，七域均在正式AP调用前失败；service.exit1不能写成整套成功，也不是算法AP退步结果。现有完整云图没有重跑。

共同错误是复制的publish_construction_record.py仍硬编码evidence_preserving_local_identity，拒绝本轮真实completion的branch_preserving_native_geometry。之前82项契约没有覆盖新策略名与兼容记录发布器的组合，这是本地评价启动接口遗漏。失败evaluation seed9d335c14、原发布器/监督器、每场stage log/.exit及队列退出均保留原字节和SHA，不修改旧声明伪造成功。

恢复隔离在v20_work/branch_evaluation_recovery，只修改兼容记录接口：从已签名continuation seed传入expected_algorithm，同时核验completion与publication proof的策略一致。完整真实completion、原最终云图/轨迹/观测图字节守卫仍在。5项专用回归通过：真实声明策略可发布；旧/未知策略、proof冲突、云字节篡改和未完成/GT参与输出仍被拒绝。兼容元数据只记录本次真实完成来源，不生成预测、置信度、GT或历史v19记录。

新评价seed {sha(RECOVERY / 'evaluation_seed.json')}与失败声明仅有独立监督器、兼容记录发布器和新收据目录三项差异。其余构建声明、逐域GT、基线、评价实现/哈希、阈值和统计保持原值。ScanNet仍原5cm转移及.50–.90；010仍109GT历史框strict=False、>=、.50–.95与104可计GT共同观测点>、.50–.90，分别对v19。七域runtime source及全部完成输出哈希复核通过，399原帧、GPT/v2缓存与原ESAM结果未重跑。

真实恢复服务PID {service['pid']}已处于{service['state']}，service spec {sha(RECOVERY / 'service_spec.json')}。记录时恢复评价已有{len(completed)}域退出0（{', '.join(completed) or '尚无'}）；其余仍继续，不据部分成绩宣布升级。持久监督器完成后复核原七份completion/输出及旧失败文件不变，保存evaluation.log/.exit和逐域新评价收据。构建/模型/缓存/API/训练重跑均为0，运行中不重复启动或修改冻结恢复源码。正式默认仍v19，16方法族不因这次接口修复增加。

'''
    pos = text.index("## 28.")
    report.write_text(text[:pos] + section + text[pos:])
    with (ROOT / "AGENTS.md").open("a") as stream:
        stream.write("\n### 15.27 2026-10-14七域构建完成与评价专用恢复\n\n" + section.split("\n", 1)[1])
        stream.write("\n先查branch_evaluation_recovery/service与fixed_evaluation实际PID/status/log/.exit。branch_preserving旧构建七域完整exit0，旧evaluation七域入口失败保留，不启动旧队列。恢复全完后读取逐域实际AP，诊断并继续成套一般修改，不把仅构建完成说成已超过ESAM。0050永久停止、0063无缓存/地图/AP，其余授权/协议/路径边界不变。\n")
    with (ROOT / "outputs/README_PartAware-SG.md").open("a") as stream:
        stream.write(f"\n### Completed branch maps and evaluation-only recovery\n\nAll seven branch-preserving maps completed exit0. The old metadata publisher rejected the new policy before official AP calls; all seven old evaluation entries exited1. Original files and maps remain. Isolated recovery binds the signed policy and passes5 targeted tests; real service PID {service['pid']} is active with{len(completed)} evaluations completed so far. No construction/model/cache/API/training repeats or protocol changes. No promotion; see report27.20/AGENTS15.27. Formal v19 and16 method families remain.\n")
    ledger_path = WORK / "algorithm_attempt_ledger.json"
    ledger = read(ledger_path)
    ledger.update(active_candidate="branch_preserving_bundle", evaluation_recovery="branch_evaluation_recovery",
        active_construction_complete=True, active_full_evaluation_pending=True,
        original_evaluation_startup_failed=True, conservatively_grouped_completed_hypotheses=16,
        new_method_family_count_increased=False)
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    receipt = dict(complete=True, seven_actual_maps_complete=True, old_evaluation_failed_before_AP=True,
        original_queue=queue, actual_recovery_service=service, completed_recovery_evaluation_scenes=completed,
        protocols_unchanged=True, full_evaluation_pending=True, construction_rerun=False,
        new_API_calls=0, training=False, formal_default="v19", method_families=16,
        report_source_sha256=sha(report))
    (WORK / "branch_recovery_handoff.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(complete=True, recovery_pid=service["pid"], completed_evaluations=len(completed),
        source_report_sha256=sha(report))))


if __name__ == "__main__":
    main()
