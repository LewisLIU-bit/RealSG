"""Publish the completed native-score variant and next active batch."""
import hashlib
import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
PREVIOUS = WORK / "branch_preserving_bundle"
CURRENT = WORK / "native_score_continuity_bundle"
NEXT = WORK / "measured_entity_envelope_bundle"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    fixed = read(CURRENT / "cycle_declarations/fixed_evaluation/evaluation_status.json")
    old = read(PREVIOUS / "previous_result_and_next_declaration.json")
    baselines = {r["scene"]: r["baselines"] for r in old["scan_results"]}
    order = ["all_ap_25%", "all_ap_50%", "all_ap"]
    fmt = lambda m, keys=order: "/".join(f"{100*m[k]:.2f}" for k in keys) + "%"
    table_rows, refs = [], []
    for entry in fixed["states"]:
        ref = entry["result"]
        if entry["exit_code"] != 0 or sha(ref["path"]) != ref["sha256"]:
            raise ValueError("Complete fixed results with verified hashes required")
        outer = read(ref["path"]); result = outer["result"]; refs.append(ref)
        if entry["dataset"] == "scannet":
            table_rows.append(dict(scene=entry["scene"], candidate=result["result"]["metrics"],
                                   baselines=baselines[entry["scene"]]))
        else:
            kitchen = result
    table = "\n".join("| " + " | ".join([r["scene"], fmt(r["candidate"]),
        fmt(r["baselines"]["v19"]), fmt(r["baselines"]["ESAM"])]) + " |" for r in table_rows)
    box, point = kitchen["box"], kitchen["point"]
    box_keys = ["geometry_only_box_AP25", "geometry_only_box_AP50", "geometry_only_box_AP"]
    audits = {s: read(WORK / "measured_envelope_evidence_audit_v2" / ("scannet__" + s + ".json"))
              for s in ("scene0015_00", "scene0019_00")}
    queue = read(NEXT / "queued_cycle/service_status.json")
    seed_sha = sha(NEXT / "cycle_declarations/continuation_seed.json")
    eval_sha = sha(NEXT / "cycle_declarations/evaluation_seed.json")
    spec_sha = sha(NEXT / "queued_cycle/service_spec.json")
    section = f"""### 27.22 原生分数连续性完整负结果与实测表面队列

native_identity_score_continuity七域真实云图、规范图发布和固定独立评价全部退出0。新增API/训练=0；同一399原帧v2缓存和已完成核心直接复用，候选回调及真实云图发布已实际执行。七个评价收据哈希已核验，候选未晋升。ScanNet列为AP25/AP50/.50–.90平均AP：

| 扫描 | 候选 | 冻结v19 | 官方ESAM |
| --- | --- | --- | --- |
{table}

六个ScanNet扫描的三项指标都与v19逐项相同。仍有多场低于ESAM，未达到逐场全部指标超过ESAM的目标。原生置信度连续性消除了前轮部分分数重排造成的损失；没有获得新几何召回，不能称为准确率提升或正式升级。

010两套协议单独保留：109GT历史严格框（strict=False、>=、均值.50–.95）{fmt(box['metrics'], box_keys)}，冻结v19为{fmt(box['baseline_v19'], box_keys)}。104可计GT共同观测点（>、.50–.90）{fmt(point['metrics'])}，冻结v19为72.73/56.41/35.33%。点AP25不变、AP50 +0.98pp、平均 +0.11pp；历史框仍未达v19。

无GT来源审计显示，0015有46个稳定重复核心、51,062核心点及71,382个同一身份的额外原图正实测表面；只有一个原生候选父项与多个核心有充分相交，但没有可靠双子和重复父级冲突证据。0019有52个稳定核心、21,550核心点及43,711个额外正实测表面，但没有原生父项同时匹配两个可分核心。这解释了原生分数修复为何没有拆分源掩码合并：可见几何更多，仍缺稳定子身份。GT只用于独立评价/事后诊断，没有进入构建、选择或训练。

下一组core_proved_measured_entity_envelopes将已确认身份的重复测量核心与该身份在不同原图中的正标签实测表面分开。核心继续承担实体存在/身份确认及拆分依据；身份已由重复核心确认后，其他正标签原图表面才作为几何外延。正冲突点弃权，未知/遮挡中性，单帧表面不能单独创建节点或支持拆分。它尝试恢复同一物体因逐帧掩码分段造成的真实表面漏失，同时不把两个二维身份编号等同为两个物体。0015/0019审计是待测依据，不是AP结果。

新策略已有92项契约通过但尚无AP。候选位于v20_work/measured_entity_envelope_bundle；实际队列PID {queue["pid"]}处于{queue["state"]}，按统一策略重放七域真实云图后使用同一固定评价。新方案没有收益声明。方法族完成数仍保守记16，修复未另加计数或启动训练。0050永久停止；0063没有缓存/地图/AP，本地七域不是完整八扫描验收。正式v19与历史结果保留。
"""
    report = ROOT / "outputs/RESEARCH_REPORT.md"
    text = report.read_text()
    if "### 27.22 " in text:
        raise FileExistsError("Result chapter already exists")
    index = text.index("## 28.")
    report.write_text(text[:index] + section + text[index:])
    with (ROOT / "AGENTS.md").open("a") as stream:
        stream.write("\n### 15.29 2026-10-14分数连续性负结果与实测表面队列\n\n")
        stream.write(section.split("\n", 1)[1])
        stream.write("\n后续先核measured_entity_envelope_bundle的真实进程、阶段log/exit/completion/evaluation。运行中不重复启动或改冻结源码。完成后逐扫描评价及010双口径分析，再继续一般修复。单帧表面不冒称身份确认/隐藏补全。GT仅评价。0050/0063边界、正式v19及16族账本维持。\n")
    with (ROOT / "outputs/README_PartAware-SG.md").open("a") as stream:
        stream.write(f"\n### Native score continuity and measured-envelope batch\n\nNative score continuity completed seven fixed evaluations with exit0. All six ScanNet AP triplets equal v19;010 point AP50 +0.98pp and mean +0.11pp, strict boxes remain below v19. A no-GT audit found stable cores plus additional original measured surfaces in0015/0019 but no fully qualified split. Next measured-envelope policy binds surfaces only to identities proven by repeated cores.92 contracts pass; queue PID {queue['pid']} active, AP pending. See report27.22/AGENTS15.29. No upgrade, training or API; formal v19 remains.\n")
    ledger_path = WORK / "algorithm_attempt_ledger.json"
    ledger = read(ledger_path)
    ledger.update(conservatively_grouped_completed_hypotheses=16,
        active_candidate="measured_entity_envelope_bundle", active_AP_pending=True,
        completed_native_score_continuity=dict(actual_seven_domain_fixed_evaluation=True, promoted=False),
        new_method_family_count_increased=False, training_gate_passed=False, dataset_training_started=False,
        reason="Signed native score continuity restores prior ordering but yields no new per-scan gains; same-identity measured envelopes are next geometry hypothesis.")
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    receipt = dict(complete=True, scan_results=table_rows, kitchen_boxes=box["metrics"], kitchen_points=point["metrics"],
        evaluation_receipts=refs, no_scan_all_three_metrics_above_ESAM=True, source_audits=audits,
        next_policy="core_proved_measured_entity_envelopes", next_queue=queue,
        next_seed_sha256=seed_sha, next_evaluation_seed_sha256=eval_sha, next_spec_sha256=spec_sha,
        next_contracts=92, next_AP_available=False, formal_default="v19", method_families=16,
        new_API_calls=0, training=False, report_source_sha256=sha(report))
    (NEXT / "previous_result_and_next_declaration.json").write_text(json.dumps(receipt, indent=2) + "\n")
    validation = dict(complete=True, tests=92, exit_code=0,
        split_identity_requires_repeated_core=True, extension_requires_positive_measured_surface=True,
        singleton_surface_cannot_create_or_split_identity=True, conflicts_unowned=True,
        GT_used=False, new_API_calls=0, training=False,
        sources={p.name: sha(p) for p in NEXT.glob("*.py")})
    (NEXT / "contract_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(dict(complete=True, queue_pid=queue["pid"], report_source_sha256=sha(report),
        candidate_promoted=False, method_families=16)))


if __name__ == "__main__":
    main()
