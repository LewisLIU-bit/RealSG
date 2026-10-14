"""Publish completed same-protocol results and an explicitly pending next batch."""
import hashlib
import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
OLD = WORK / "evidence_preserving_bundle"
NEW = WORK / "branch_preserving_bundle"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    states = read(OLD / "cycle_declarations/fixed_evaluation/evaluation_status.json")
    prior = read(OLD / "previous_result_and_next_declaration.json")
    baseline = {row["scene"]: row["baselines"] for row in prior["scan_results"]}
    order = ["all_ap_25%", "all_ap_50%", "all_ap"]
    fmt = lambda data, fields=order: "/".join(f"{data[k] * 100:.2f}" for k in fields) + "%"
    rows, bindings, kitchen = [], [], None
    for entry in states["states"]:
        binding = entry["result"]
        if sha(binding["path"]) != binding["sha256"] or entry["exit_code"] != 0:
            raise ValueError("Completed authenticated result required")
        data = read(binding["path"])
        bindings.append(binding)
        if entry["dataset"] == "scannet":
            metrics = data["result"]["result"]["metrics"]
            rows.append(dict(scene=entry["scene"], candidate=metrics,
                baselines=baseline[entry["scene"]]))
        else:
            kitchen = data["result"]
    queue = read(NEW / "queued_cycle/service_status.json")
    table = "\n".join("| " + " | ".join([r["scene"], fmt(r["candidate"]),
        fmt(r["baselines"]["v19"]), fmt(r["baselines"]["ESAM"])]) + " |" for r in rows)
    box_fields = ["geometry_only_box_AP25", "geometry_only_box_AP50", "geometry_only_box_AP"]
    box, point = kitchen["box"], kitchen["point"]
    seed = read(NEW / "queued_cycle/service_spec.json")
    section = f'''### 27.19 原生证据保护的完整结果与分支/规范几何下一组

`evidence_preserving_local_identity`的六扫描及010实际云图重放和固定独立评价全部完成，队列、构建及评价退出码均为0。输入/源缓存/运行代码/权重/点序/分数/部件/最终云图哈希已核验；没有新增API、训练或ESAM重跑。下表为AP25/AP50/平均AP，ScanNet均值仍为.50–.90，原5cm转移与作者无监督几何分段平滑不变。

| 扫描 | 本轮完整候选 | 冻结v19 | 官方ESAM |
| --- | --- | --- | --- |
{table}

0011、0019、0025、0030与v19三项完全相同；0015三项略低，0046的AP50/平均AP略低。六扫描均未逐场三项超过ESAM。这组修复主要恢复了上一轮误损失的原生表面，不能称为完整目标达成或正式升级。

010两套原协议分开：109GT历史严格框（`strict=False`、>=、均值.50–.95）为{fmt(box['metrics'], box_fields)}，冻结v19为{fmt(box['baseline_v19'], box_fields)}。104可计GT共同观测点（>、均值.50–.90）为{fmt(point['metrics'])}，冻结v19为72.73/56.41/35.33%。点AP25不变，AP50仅提高0.98个百分点、平均仅提高0.11个百分点；框三项退步，不能以点的小幅收益替代历史严格框目标。正式默认仍为v19，本候选未升级。

独立完成收据审计未再次运行评价器。不同于上一候选，本轮确有新独立身份进入：0011/0019/0025/0030/010分别为2/14/8/1/2，0015/0046为0；这是实际发布节点数，不是正确GT检出数。0019仍没有源合并身份替换，AP未提高。多场原图关联出现`cross_view_branch_identity_ambiguity`：只要一条传递链包含同一帧的两个身份，旧策略就整条拒绝。另一方面，所有保留下来的原生节点均在新采样域重拟合规范形状，010原有正则化/已验证形状源没有被保留；这是可审计的发布机制差异，尚不能将全部AP损失归因于它。

下一组`branch_preserving_native_geometry`已成套实现并通过82项WSL契约。一般关联修改要求两个分支各有不依赖合并观察者的重复原图对应，随后隔离合并观察者、保留其他稳定测量链。单帧拆分不自动证明两个实体；未知/遮挡不作负，编号/帧/点置换检查通过。规范几何修改仅在最终测量归属与原身份完整一致时复用实际完整核心的签名最终图/几何；被扩展、拆分或新身份重新拟合，不能继承旧框。形状来源及正则化/已验证假设明确保留，不改写为新实测/新补全；关系和scene_graph按实际最终位置重建，守卫检查身份、测量掩码、源字节与最终框绑定。没有改评价规则或用GT选择框。

新源目录`v20_work/branch_preserving_bundle`。七域实际核心及唯一生产器锚点均直接复用，399原帧仍为统一v2来源；新continuation seed `{seed['continuation_seed']['sha256']}`、评价seed `{seed['evaluation_seed']['sha256']}`、队列spec `{sha(NEW / 'queued_cycle/service_spec.json')}`。真实队列PID {queue['pid']}处于`{queue['state']}`，按同一策略重放全部七域真实云图，再固定独立评价。新方案尚无AP结果，82项契约不等于准确率收益；不能修改正在运行的冻结源或重复启动。

本轮按已有方法族的退步修复保守归并，完成方法族仍为16，不把参数/重复/工程契约另凑次数。优先零新增训练，GT没有进入构建或训练。0050永久停止；0063缺共享识图缓存/地图/AP，当前本地七域并非八扫描完整验收。正式v19、历史正式参照和原始失败收据均保留，数据路径未迁移。

'''
    report = ROOT / "outputs/RESEARCH_REPORT.md"
    text = report.read_text()
    if "### 27.19 " in text:
        raise FileExistsError("Do not repeat publication")
    pos = text.index("## 28.")
    report.write_text(text[:pos] + section + text[pos:])
    with (ROOT / "AGENTS.md").open("a") as stream:
        stream.write("\n### 15.26 2026-10-14原生保护结果与分支/规范几何队列\n\n" + section.split("\n", 1)[1])
        stream.write("\n后续先读branch_preserving_bundle/queued_cycle、continuation与fixed_evaluation实际进程/阶段log/exit/完成收据。旧evidence_preserving队列已完整退出0，不再启动。新队列运行时冻结源不修改，不并行重复建图；结果完整后分析六扫描与010双协议再继续一般修复。\n")
    with (ROOT / "outputs/README_PartAware-SG.md").open("a") as stream:
        stream.write(f"\n### Native preservation result and branch/canonical geometry batch\n\nThe seven-domain evidence-preserving maps and fixed evaluations completed with exit0. Four scans equal v19,0015/0046 slightly regress. Kitchen common-point AP50 gains0.98pp but historical boxes regress; no promotion. Read report27.19/AGENTS15.26. The next uniform batch quarantines independently corroborated merged observers and retains authenticated actual upstream canonical shapes only for exact unchanged native measured identities.82 contracts pass; actual queue PID {queue['pid']} is active. No new AP/training/API. Six scans plus010 remain partial requested scope;0050 stopped,0063 unavailable.\n")
    ledger_path = WORK / "algorithm_attempt_ledger.json"
    ledger = read(ledger_path)
    ledger.update(conservatively_grouped_completed_hypotheses=16, active_candidate="branch_preserving_bundle",
        new_method_family_count_increased=False,
        completed_native_preservation_variant=dict(actual_seven_domain_evaluation=True, promoted=False,
            receipt_sha256=sha(OLD / "cycle_declarations/fixed_evaluation/suite_evaluation_receipt.json")),
        reason="16 conservative families retained. Native-preserving variant restores baseline masks but not all-scene/010 improvement; no automatic training.")
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    receipt = dict(complete=True, scan_results=rows, kitchen_boxes=box["metrics"], kitchen_points=point["metrics"],
        evaluation_receipts=bindings, completed_full_maps_and_fixed_evaluation=True,
        formal_default="v19", promoted=False, distinct_completed_method_families=16,
        completed_diagnosis=dict(path=str(WORK / "evidence_preserving_diagnosis/completed_cycle_diagnosis.json"),
            sha256=sha(WORK / "evidence_preserving_diagnosis/completed_cycle_diagnosis.json")),
        next_policy="branch_preserving_native_geometry", next_queue=queue,
        next_contract_tests=82, next_AP_available=False, next_source_sha256=sha(NEW / "bundle_replay.py"),
        new_API_calls=0, training=False, report_source_sha256=sha(report))
    (NEW / "previous_result_and_next_declaration.json").write_text(json.dumps(receipt, indent=2) + "\n")
    test_receipt = dict(complete=True, command="python -m unittest discover -s branch_preserving_bundle -p test_*.py",
        tests=82, exit_code=0, observed_duration_s=12.395,
        prior_failed_test_runs=[dict(tests=81, failures=1, reason="single split view must not quarantine repeated whole"),
            dict(tests=81, failures=1, reason="new test expected quarantine without repeated branch support")],
        immutable_runtime_sources={p.name: sha(p) for p in NEW.glob("*.py")},
        accuracy_evaluation=False, new_API_calls=0, training=False)
    (NEW / "contract_validation.json").write_text(json.dumps(test_receipt, indent=2) + "\n")
    print(json.dumps(dict(complete=True, next_pid=queue["pid"], method_families=16,
        source_report_sha256=sha(report), previous_candidate_promoted=False)))


if __name__ == "__main__":
    main()
