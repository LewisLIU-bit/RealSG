"""Publish genuine per-scene failure analysis and the already launched next batch."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v20_work"
PREVIOUS = WORK / "coherent_identity_bundle_closed"
NEXT = WORK / "evidence_preserving_bundle"
KEYS = ["all_ap_25%", "all_ap_50%", "all_ap"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def triple(metrics, keys=KEYS):
    return "/".join(f"{100 * metrics[key]:.2f}" for key in keys) + "%"


def main():
    evaluation = PREVIOUS / "cycle_declarations/fixed_evaluation"
    status = json.loads((evaluation / "evaluation_status.json").read_text())
    rows, receipts = [], []
    kitchen = None
    for row in status["states"]:
        record = row["result"]
        if row["state"] != "evaluation_complete" or sha(record["path"]) != record["sha256"]:
            raise ValueError("Every fixed evaluation must be complete and byte-identical")
        value = json.loads(Path(record["path"]).read_text())
        result = value["result"]
        receipts.append(record)
        if row["dataset"] == "scannet":
            data = result["result"]
            rows.append(dict(scene=row["scene"], candidate=data["metrics"], baselines=data["baselines"],
                             delta=data["delta_percentage_points"]))
        else:
            kitchen = result
    if len(rows) != 6 or kitchen is None or not kitchen["complete"]:
        raise ValueError("Six scans and both actual010 protocols required")
    table = "\n".join(f"| {row['scene']} | {triple(row['candidate'])} | {triple(row['baselines']['v19'])} | {triple(row['baselines']['ESAM'])} |" for row in rows)
    diagnostic = json.loads((WORK / "coherent_cycle_diagnosis/geometry_ranking_diagnosis.json").read_text())
    diag_table = "\n".join(f"| {row['scene']} | {row['v19']['possible_one_to_one_geometry_matches']['0.5']} → {row['candidate']['possible_one_to_one_geometry_matches']['0.5']} | {100*row['v19']['mean_best_GT_IoU']:.2f} → {100*row['candidate']['mean_best_GT_IoU']:.2f}% |" for row in diagnostic["scenes"])
    queue = json.loads((NEXT / "queued_cycle/service_status.json").read_text())
    points = kitchen["point"]
    boxes = kitchen["box"]
    boxkeys = ["geometry_only_box_AP25", "geometry_only_box_AP50", "geometry_only_box_AP"]
    section = f'''### 27.18 七域完整候选实测、否决原因与下一组成套修复

`coherent_identity_bundle_closed`的七域实际云图重放、独立固定评价和队列全部退出0，七份完成/点序/分数/部件/来源证明及评价收据已核验。它是完整构建成绩；输入取证和筛mask结果没有混入本表。其研究假设是：跨源原生锚点保护、重复独立实体与精确最终排序能恢复误合并和遗漏。实测不支持整体升级，正式默认保留v19。

下表三项依次为AP25/AP50/平均AP，均为相同GT、原5cm域转移、几何分段平滑和.50–.90阈值范围。没有重新推理ESAM，没有按场景选不同策略。

| 扫描 | 本轮完整候选 | 冻结v19 | 官方ESAM |
| --- | --- | --- | --- |
{table}

仅0030三项较v19提高3.35/5.49/3.55个百分点；0046的AP25/平均稍升而AP50降低。原0011/0015/0019三项均下降，0025也未进步。六个扫描均未达到三项全部超过ESAM，不能靠0030、0011平均AP超过ESAM或合并平均宣布升级。

010原口径分别实测：109GT历史严格框（>=、.50–.95）为{triple(boxes['metrics'], boxkeys)}，v19为{triple(boxes['baseline_v19'], boxkeys)}；104可计GT共同观测点（>、.50–.90）为{triple(points['metrics'])}，v19为{triple(points['baselines']['v19'])}。框AP25/AP50分别下降12.44/14.86个百分点，点AP25/AP50/平均分别下降1.73/7.23/5.88个百分点，010没有满足必须进步的要求。本轮完整候选否决，不能以其仍胜ESAM弱迁移结果替代与v19的比较。

独立诊断将几何和排序分开：复用原评价域读取v19与候选实际掩码，统计固定阈值下最大一对一可匹配数量；另外用GT最大IoU作纯诊断排序，明确标为不可用于算法的oracle。GT没有导出给构建或训练，oracle数字不能当本方法AP或可实现收益。几何诊断如下，最佳GT IoU仍是独立描述，不能冒称最终AP：

| 场景 | 可一对一匹配GT数@50% | 平均最佳GT IoU |
| --- | --- | --- |
{diag_table}

0011可匹配数量23→21、0015 30→27、0046 31→29；010 82→75。0019虽然@50%数量仍7，高IoU覆盖及平均最佳IoU下降。因此退步不能只归咎于排序。实际原生实例发布数也明显减少：0019由50降至21，0015由77降至63，0011由63降至56；没有独立实体替换和新身份获准进入，七域最终独立新身份数均为0。独立模型确实被读取并产生重复几何，但准入被`competitor_identity_unknown_or_shared`拦住（0019为32次）；不能把接口读入说成已解决叠放椅子。

根因审计指向两处一般机制：初始归属只锁原生正锚点，并允许peer在其余原生实测区域竞争，原生弱/小/少视角实例会损失表面或发布行；新的独立身份又要求对所有可见竞争者各有两视角明确分离，使远处或模型未分配的对象也能阻塞准入。随后很多被改动的原生掩码改用未校准的精确像素/足迹/重复性分数，排序尺度也产生损失。以上是本轮实际证据与一般机制解释，不用GT或已知节点数量作为构建条件。

下一组`evidence_preserving_local_identity`已经成套实现并通过75项WSL契约：完整原生实测所有权先保留，peer只在原生并集外的残余域竞争，不再以跨源分数或<100原生点过滤删除原生；分裂仍交给完整最终身份证据。新身份仅被重复的正重复/原SAM整体证据否决，远处未知竞争者中性；保留原整体现象防部件误升，不能凭两个二维ID断定两实体。已有身份扩展必须有同一个稳定独立实体在同一分离原帧对内共同支持原生和残余。最后仍重新核验精确掩码、分数、实际PLY、部件与canonical，未改判定统计。不是小调阈值，也没有新训练/API。

新源位于`v20_work/evidence_preserving_bundle`。七份实际原生控制和唯一生产器锚点逐字节复用，399原帧保持同一缓存；新seed `2e478e022987952a1e24f38c9c30da8a9157b52f1bc9b102e1fcc9a04df28d9b`，原协议评价seed `58500206ee69498f3bc8d78bddfa0b71d803740afea07d7ee40492c189510e81`，队列spec `cbe84d4d26a51f3f1447d69174715bbfa67922ce87f17b777d9597ecc1f43ea2`。实际新队列PID {queue['pid']}已处于`{queue['state']}`，会统一重放七域真实云图、独立评价、分析退步继续。新方案尚无AP，75项测试与计划不写成改善。上一候选七域负结果保持可核验，正式v19/历史最终产物不动；0050永久停止、0063缺缓存仍明确缺失。

'''
    report = ROOT / "outputs/RESEARCH_REPORT.md"
    text = report.read_text()
    if "### 27.18 " in text:
        raise FileExistsError("Do not duplicate the actual results chapter")
    pos = text.index("## 28."); report.write_text(text[:pos] + section + text[pos:])
    with (ROOT / "AGENTS.md").open("a") as stream:
        stream.write("\n### 15.25 2026-10-14七域真实负结果与证据保留下一轮\n\n" + section.split("\n", 1)[1])
        stream.write("\n先读evidence_preserving_bundle/queued_cycle和continuation/fixed_evaluation状态、日志、exit/完成收据与实际PID。该队列运行时不重启。上一closed的三阶段exit均0且独立结果已完成，禁止重跑已完成模型/评价来掩盖退步。独立诊断oracle不进构建，不作成绩，GT不训练。先检查新的实测归属/分数/所有权回归，再继续下一组成套修复；不因为报告发布或一次改进停止原授权研究。\n")
    with (ROOT / "outputs/README_PartAware-SG.md").open("a") as stream:
        stream.write(f"\n### Completed coherent negative result and evidence-preserving next batch\n\nAll seven closed maps and fixed evaluations completed. The original three development scans and010 regressed;0030 improved but no scan surpassed ESAM in all three metrics. Formal v19 is retained. Independent geometry/ranking diagnosis shows real geometry losses and zero fresh independent admissions. The next uniform `evidence_preserving_local_identity` batch protects complete native measurements, uses local positive duplicate/whole vetoes, and requires stable dual-source native extensions.75 contracts pass; real queue PID {queue['pid']} is active, with no new AP/training/API yet. See report27.18 and AGENTS15.25; no duplicate dispatch.\n")
    ledger_path = WORK / "algorithm_attempt_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    if not any(row["id"] == "coherent_final_measurement_identity" for row in ledger["attempts"]):
        ledger["attempts"].append(dict(ordinal=16, id="coherent_final_measurement_identity",
            hypothesis="Cross-source original anchors, repeated independent identities and exact-final ranking improve all domains",
            receipts=[dict(file=str(evaluation / "suite_evaluation_receipt.json"), sha256=sha(evaluation / "suite_evaluation_receipt.json"), full_pipeline=True)],
            representative_source="coherent_identity_bundle_closed/bundle_replay.py",
            source_sha256=sha(PREVIOUS / "bundle_replay.py"), complete=True,
            outcome="Completed six scans and010 dual protocols; original three and010 regress, not promoted",
            current_eight_scan_and_010_validation=False))
    ledger.update(conservatively_grouped_completed_hypotheses=16, active_candidate="evidence_preserving_bundle",
        new_method_family_count_increased=True, training_gate_passed=False, dataset_training_started=False,
        reason="16 distinct method families completed; no simultaneous per-scan/010 success or independent training/calibration data. No automatic training.")
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    receipt = dict(complete=True, scan_results=rows, kitchen_points=points["metrics"], kitchen_boxes=boxes["metrics"],
        evaluation_receipts=receipts, candidate_rejected=True, all_required_goal_achieved=False,
        geometry_ranking_diagnosis=dict(path=str(WORK / "coherent_cycle_diagnosis/geometry_ranking_diagnosis.json"), sha256=sha(WORK / "coherent_cycle_diagnosis/geometry_ranking_diagnosis.json")),
        next_uniform_queue=queue, next_contract_tests=75, next_AP_available=False,
        formal_default="v19", training=False, new_API_calls=0, report_source_sha256=sha(report))
    (NEXT / "previous_result_and_next_declaration.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print({"complete": True, "actual_method_families":16, "report_source_sha256":receipt["report_source_sha256"],
           "next_actual_queue_pid":queue["pid"], "previous_candidate_rejected":True})


if __name__ == "__main__":
    main()
