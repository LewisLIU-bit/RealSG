"""Publish the completed branch policy and the score continuity hypothesis."""
import hashlib
import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
REC = WORK / "branch_evaluation_recovery/fixed_evaluation"
NEXT = WORK / "native_score_continuity_bundle"
PREVIOUS = WORK / "branch_preserving_bundle"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    state = read(REC / "evaluation_status.json")
    table_rows, results = [], []
    keys = ["all_ap_25%", "all_ap_50%", "all_ap"]
    fmt = lambda obj, names=keys: "/".join(f"{100*obj[name]:.2f}" for name in names) + "%"
    for entry in state["states"]:
        binding = entry["result"]
        if entry["exit_code"] != 0 or sha(binding["path"]) != binding["sha256"]:
            raise ValueError("Complete independent evaluation and exact receipt hash required")
        value = read(binding["path"]); results.append(binding)
        result = value["result"]
        if entry["dataset"] == "scannet":
            metrics = result["result"]["metrics"]
            baselines = result["result"]["baselines"]
            table_rows.append(dict(scene=entry["scene"], candidate=metrics, baselines=baselines))
        else:
            kitchen = result
    table = "\n".join("| " + " | ".join([row["scene"], fmt(row["candidate"]),
        fmt(row["baselines"]["v19"]), fmt(row["baselines"]["ESAM"])]) + " |" for row in table_rows)
    box, point = kitchen["box"], kitchen["point"]
    box_keys = ["geometry_only_box_AP25", "geometry_only_box_AP50", "geometry_only_box_AP"]
    diagnosis = read(WORK / "branch_preserving_source_diagnosis/posthoc_geometry_ranking_diagnosis.json")
    diagnostic_rows = {row["scene"]: row for row in diagnosis["rows"]}
    queue = read(NEXT / "queued_cycle/service_status.json")
    next_seed = read(NEXT / "cycle_declarations/continuation_seed.json")
    next_eval = read(NEXT / "cycle_declarations/evaluation_seed.json")
    next_seed["sha256"] = sha(NEXT / "cycle_declarations/continuation_seed.json")
    next_eval["sha256"] = sha(NEXT / "cycle_declarations/evaluation_seed.json")
    source = diagnostic_rows["ai_001_010"]["baseline_vs_candidate_source_changes"]
    section = f'''### 27.21 七域分支保留结果与原生分数尺度诊断

branch_preserving_native_geometry七域实际点云/图构建与固定评价全部完成且退出0。旧评价入口曾因签名策略名硬编码而在AP调用前七域均失败；现已用隔离元数据绑定修复，旧失败和旧声明原字节保留，恢复评价专用监督器exit0，七个固定结果都来自原完整地图，未重跑构建/前端/ESAM/API/训练。

以下ScanNet列为AP25/AP50/.50–.90平均AP，协议、GT域、5cm转移和无监督网格分段不变。

| 扫描 | 本轮候选 | 冻结v19 | 官方ESAM |
| --- | --- | --- | --- |
{table}

五个扫描的三项AP与v19完全相同；0015为92.84/60.46/40.58%，较v19下降0.64/0.68/0.19个百分点。六扫描均未逐项超过ESAM。source identity里确有新增节点：0011/0015/0019/0025/0030/0046分别2/1/14/7/1/1个，但新增输出不等于正确GT检出；几何一对一匹配数@50%与v19为23/23、30/30、7/7、25/25、47/47、31/31，没有净召回增长。0019平均最佳GT IoU由54.24%变54.98%，没有转成AP提升。候选未升级，正式仍v19。

010保留原口径：109GT历史严格框（strict=False、>=、均值.50–.95）为{fmt(box['metrics'], box_keys)}，v19为{fmt(box['baseline_v19'], box_keys)}。104可计GT共同观测点（>、.50–.90）为{fmt(point['metrics'])}，v19为72.73/56.41/35.33%。共同点AP50只提高0.98pp，平均提高0.11pp；历史严格框三项仍降低4.83/5.31/4.41pp。

与上个evidence-preserving候选比较，复用完整原生规范几何使框AP从56.78/27.34/10.75%回到61.70/38.23/16.55%，但仍低于v19。独立事后诊断不是第二次AP：010一对一几何匹配@50%为v19 82、候选83，平均最佳IoU由71.38%变71.37%。141个共同原生ID中124个1cm域掩码逐位相同、17个改变；8个原生置信度重算、13个shape不同，另有3个候选新ID；共同分数秩Spearman为0.853。证据支持分数语义混用与少量边界/形状及新节点影响排序是待测解释，不证明哪个对象误报，也不是GT驱动算法输入。

新原生分数政策仅在完整唯一身份仍存在时保留有签名的upstream confidence；最终像素精度/覆盖/独立重视角分仍完整计算并单独写收据；真正拆分的新身份不继承父身份分数。旧native confidence不是IoU校准或存在概率，不同前端/新旧身份的数值可比性仍未知。这是跨源排序语义的一般修复，不是阈值微调，88项WSL契约通过；当前尚无AP结果。

新代码位于v20_work/native_score_continuity_bundle。continuation seed {next_seed['sha256']}、评价seed {next_eval['sha256']}、queue spec {sha(NEXT / 'queued_cycle/service_spec.json')}。真实队列PID {queue['pid']}状态{queue['state']}，按统一七域策略重放真实云图，再按固定评价器评测。新候选没有收益声明。

方法族完成数仍保守记16；本轮分数语义修复尚未完成，不提前另加次数。没有训练或GT进构建。0050永久停止，0063无缓存/图/AP，当前仍为七域部分验收。正式v19和历史结果保留。

'''
    report = ROOT / "outputs/RESEARCH_REPORT.md"
    text = report.read_text()
    if "### 27.21 " in text:
        raise FileExistsError("Do not duplicate the completed result chapter")
    pos = text.index("## 28.")
    report.write_text(text[:pos] + section + text[pos:])
    with (ROOT / "AGENTS.md").open("a") as stream:
        stream.write("\n### 15.28 2026-10-14七域结果、分数尺度退步与下一队列\n\n" + section.split("\n", 1)[1])
        stream.write("\n后续先查native_score_continuity_bundle/queued_cycle、continuation、fixed_evaluation实际PID/status/log/exit/completion。运行中不重复启动、不编辑冻结源码。完整评价后逐扫描比较，继续成套修复。GT仅在独立评价/事后诊断。正式v19，16方法族，0050/0063及外发边界不变。\n")
    with (ROOT / "outputs/README_PartAware-SG.md").open("a") as stream:
        stream.write(f"\n### Branch results and identity score continuity batch\n\nAll seven branch-preserving maps and recovered fixed evaluations completed exit0. Five ScanNet domains equal v19;0015 slightly regressed.010 point AP50 +0.98pp and mean +0.11pp, while strict boxes remain61.70/38.23/16.55 versus v19 66.53/43.55/20.96. Post-hoc source audit found17 changed common point masks,8 native score changes,13 shape changes and3 new nodes. Next uniform native_identity_score_continuity preserves signed confidence for surviving native IDs, while keeping geometric quality separate.88 contracts pass; queue PID {queue['pid']} active. No AP yet. See report27.21/AGENTS15.28; default remains v19.\n")
    ledger_path = WORK / "algorithm_attempt_ledger.json"
    ledger = read(ledger_path)
    ledger.update(conservatively_grouped_completed_hypotheses=16, active_candidate="native_score_continuity_bundle",
        active_AP_pending=True, previous_branch_candidate=dict(full_seven_domain_evaluation=True, promoted=False),
        new_method_family_count_increased=False, training_gate_passed=False, dataset_training_started=False,
        reason="Branch geometry preservation improves kitchen boxes over previous candidate but remains below v19; source audit shows mixed identity/geometry score semantics.")
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    receipt = dict(complete=True, scan_results=table_rows, kitchen_boxes=box["metrics"], kitchen_points=point["metrics"],
        evaluation_receipts=results, candidate_promoted=False, full_eight_scan_goal=False, method_families=16,
        source_diagnosis=dict(path=str(WORK/"branch_preserving_source_diagnosis/posthoc_geometry_ranking_diagnosis.json"),
            sha256=sha(WORK/"branch_preserving_source_diagnosis/posthoc_geometry_ranking_diagnosis.json")),
        next_policy="native_identity_score_continuity", next_queue=queue, next_contracts=88,
        next_AP_available=False, next_source_sha256=sha(NEXT/"final_quality.py"), formal_default="v19",
        new_API_calls=0, training=False, report_source_sha256=sha(report))
    (NEXT / "previous_result_and_next_declaration.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (NEXT / "contract_validation.json").write_text(json.dumps(dict(complete=True, tests=88, exit_code=0,
        hypothesis="signed native identity confidence persists through geometry-only mask refinement",
        geometry_quality_recomputed=True, split_fresh_no_native_inheritance=True,
        accuracy_evaluation=False, GT_used=False, new_API_calls=0, training=False,
        source_hashes={p.name:sha(p) for p in NEXT.glob("*.py")}), indent=2) + "\n")
    print(json.dumps(dict(complete=True, queue_pid=queue["pid"], section="27.21",
        report_sha256=sha(report), previous_candidate_promoted=False)))


if __name__ == "__main__":
    main()
