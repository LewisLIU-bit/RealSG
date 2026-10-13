"""Record actual failures, completed sources and corrected live resume scope."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v20_work"
OLD = WORK / "coherent_identity_bundle_v2"
NEW = WORK / "coherent_identity_bundle_closed"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    archive = json.loads((OLD / "box_guard_failure_archive/archive_receipt.json").read_text())
    interrupted = json.loads((OLD / "queue_configuration_interruption.json").read_text())
    prepared = json.loads((NEW / "cycle_declarations/continuation/continuation_status.json").read_text())
    queue = json.loads((NEW / "queued_cycle/service_status.json").read_text())
    source = json.loads((WORK / "independent_entity_frontend/fullshape_v2_service_run/service_status.json").read_text())
    if (len(archive["confirmed_repeated_failures"]) != 4 or not interrupted["complete"]
            or source["state"] != "complete" or len(source["scene_results"]) != 7
            or len(prepared["statuses"]) != 7
            or not all(row["state"] == "context_prepared" for row in prepared["statuses"])):
        raise ValueError("Record must match actual failure/completion/preparation receipts")
    section = f'''### 27.17 发布阶段声明失败的取证与统一恢复

七域fullshape v2的399个原帧输入已全部完成，各场index验证及退出均为0：0011/0015/0019为60/50/15帧，0025/0030/0046为49/63/62帧，010为100帧。原v1字节及失败不变，v2没有混合或改贴来源，也没有新API或训练。随后四个缺失的真实核心控制均完成并退出0，010也已取得同阶段实际图、轨迹、原生云、独立实测云和完整来源收据。这些是构建输入成果，尚不是新候选AP。

原`coherent_identity_bundle_v2`的实际候选重放在0011/0015/0019/0025被同一个配置守卫拒绝。声明生成器把`configure_profile`之后的初始`plane_boxes`（SHA `6254a437…`）当作最终发布组件；v19的`face_boxes.construct`在后续FINAL_GEOMETRY内会把注册切换为`face_boxes`（SHA `853dab397…`）。因此原守卫正确阻止了声明与实际状态不一致，四场均退出1、没有候选完成证明和AP。0030刚开始时已只停止本队列及其三个核实进程，0046/010没有继续撞同一错误。旧声明、代码、日志和退出全部封存；中断没有伪造成正常退出。

此次错误来自阶段声明，而不是可报告的算法精度退步。修复不关闭守卫、不把实际face组件强换回plane、不针对场景换策略。新`publication_configuration`从实际配置的有序组件源码中解析直接自模块安装，显式绑定初始到发布的转换；未知动态安装拒绝。在昂贵建图之前执行这一预检，发布回调与最终审计仍核实实际组件路径及组件SHA。阶段绑定和实际源复用检查已有67项通过，完整原源码闭包加入后70项契约通过；这些数量不作为新算法尝试或准确率。

四个失败前缀的原生节点/部件状态、轨迹和云哈希均与签署的实际核心快照一致。七个控制都已经真正执行上游融合、部件及原几何，因此新队列统一复用这些实际阶段，运行候选最终身份/唯一归属/精确排序/部件权限、真实PLY和图发布及canonical审计。不会再重复上游模型。每个新完成收据必须明确承载原实际控制、独立实测云、部件样本、共享缓存及新回调/发布来源；只有新回调和云图证明全部通过，才标为完整建图。已有历史v19图绝不能代替阶段快照；仅复制快照或筛mask不能写AP。

010另有一个来源声明边界：`verified_cuboids`晚加载`image_shape`，原初始模块清单没有单列它，因此准备守卫先拒绝。该文件实际字节为`fbd3e291…`，已包含在原固定构建指纹`250368fb…`的全部pipeline源码枚举中。新的独立审计对88个原文件逐项签名，复算枚举聚合值并和未修改的权威`construction_fingerprint`核对；仅允许这个既有完整指纹内的精确源成员，不跳过文件、不给010开例外。遗漏或加入外国文件的闭包测试拒绝。第一次独立审计进程缺正常本地导入路径，在产生声明前退出；补齐生产脚本路径后，鲜进程已核验88文件及七个实际快照，没有模型调用。原010控制和旧声明不改。

六个已经由唯一`prepare_stage_anchor_evidence`实际生成的锚点输出已按原CLI/生产器/快照/输入逐字节验证后直接复用，010由同一生产器补齐。七域现在统一绑定完整v2 index（399帧），缺失原帧为0。当前正式恢复源是`v20_work/coherent_identity_bundle_closed`：seed `9bb329cd1070879a819b7c5a6d653616be7ca3cacec8bd22a5c0aa5834d3b578`，固定评价seed `b6706ad8ee199ceeb93860e1c06aa057b688f97173f262c030171040ec9adddb`，队列spec `9521a9dd53c0872a8be33ef7d6965a35dd2f8347dfe6cc7db19138bbb28291e0`。实际队列PID {queue['pid']}已处于`{queue['state']}`，先前准备锁已释放；0011真实候选处理已经派发。每场仍用同一策略，失败域不得填成绩，已有作业不重复启动。

正式默认仍v19，15个完成方法族不增加，新增训练/识图API为0。源码与配置修复不是收益；当前没有新候选AP。后续仍按各扫描AP25/AP50/平均AP逐场与ESAM对照；010保留109GT历史框的>=和平均.50–.95、104可计GT共同观测点的>和平均.50–.90，分别与v19比较。0050永久停止、0063没有共享识图缓存/地图/AP，不把七个可用域冒称八扫描全部验收。新云图成绩出来后继续分析退步并成套修改。

'''
    report = ROOT / "outputs/RESEARCH_REPORT.md"
    text = report.read_text()
    if "### 27.17 " in text:
        raise FileExistsError("Preserve the already written recovery record")
    pos = text.index("## 28.")
    report.write_text(text[:pos] + section + text[pos:])
    with (ROOT / "AGENTS.md").open("a") as stream:
        stream.write("\n### 15.24 2026-10-14发布配置与完整来源闭包恢复\n\n" + section.split("\n", 1)[1])
        stream.write("\n运行入口以closed为准。先读其queued_cycle的dispatcher.pid/status、service.pid/status/.exit、阶段started/log/exit，以及continuation/fixed_evaluation收据。原v2队列已明确中断，不得重启f26/68f的错误声明；stagefix仅做过准备且被010闭包拦截，没有新完整候选。closed实际运行时不得重复启动其continuation/evaluator。源399缓存和七个已完成控制继续复用；不要重跑模型来修复元数据。故障归档保留，正式v19和OP3DSG/GSA脏项不动。\n")
    with (ROOT / "outputs/README_PartAware-SG.md").open("a") as stream:
        stream.write(f"\n### Publication-stage binding recovery\n\nThe old v2 candidate queue was stopped after four repeated plane/face publication binding guard failures; no AP was produced. `coherent_identity_bundle_closed` binds the actual final face fitter, authenticates late dependencies through the unchanged complete88-file v19 fingerprint, and uniformly reuses seven actual completed upstream stages. Six sole-producer anchor outputs are reused;010 preparation is complete. The real queue PID {queue['pid']} is active. See report27.17/AGENTS15.24 and its queued_cycle/continuation receipts before dispatch. Seventy contracts and fresh source verification are input checks, not accuracy. Formal v19, the fixed separate010 protocols, stopped0050 and unavailable0063 remain.\n")
    ledger = json.loads((WORK / "algorithm_attempt_ledger.json").read_text())
    ledger["active_candidate"] = "coherent_identity_bundle_closed"
    ledger["publication_configuration_failure_is_algorithm_attempt"] = False
    ledger["new_method_family_count_increased"] = False
    (WORK / "algorithm_attempt_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    receipt = dict(complete=True, source_report_sha256=sha(report), repeated_global_failures=4,
        old_queue_interruption=interrupted, complete_original_source_frames=399, completed_actual_upstream_controls=7,
        contracts_passed=70, fresh_complete_source_files=88, sole_producer_preparations_reused=6,
        all_contexts_prepared=True, active_queue=queue, candidate_AP_available=False,
        new_algorithm_method_family=False, GT_used_in_construction=False, new_API_calls=0, training=False)
    (NEW / "publication_recovery_record.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print({"complete": True, "report_source_sha256": receipt["source_report_sha256"],
           "queue_pid": queue["pid"], "candidate_AP_available": False})


if __name__ == "__main__":
    main()
