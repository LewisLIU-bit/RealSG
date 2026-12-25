"""Standalone offline inspection of both sides, including abstentions."""
from html import escape
from pathlib import Path


def write_review(data, path):
    def label(n):
        prefix = "F" if "parent" in n else "C"
        parent = " · C" + n["parent"] if "parent" in n else ""
        return escape(prefix + n["id"] + parent + "　" + n["name"])

    def option(m):
        return label(m["target"]) + f' ({m["score"]:.3f})'

    def row(item, state, a, b, score="", gap="", extra=""):
        evidence = item["change_evidence"]
        details = []
        for key, direction in (("source_in_target", "A→B"), ("target_in_source", "B→A")):
            record = evidence[key]
            if record:
                pct = " / ".join(f"{record[k]:.0%}" for k in ("surface", "clear", "occluded"))
                details.append(f"{direction}　{pct}")
        if evidence["best_opposite_affinity"] is not None:
            details.append(f'对侧最高相似度 {evidence["best_opposite_affinity"]:.2f}')
        note = reasons[item["change_reason"]] + "<br>" + "<br>".join(details)
        kind = item.get("granularity", "baseline")
        group_id = item.get("group_id")
        detail = kind
        if group_id is not None:
            group = layer["groups"][group_id]
            ids = " → ".join(", ".join(map(escape, group[k])) for k in ("source", "target"))
            detail += f'<br>{ids}<br>最低覆盖 {group["min_coverage"]:.0%}'
            if group["semantic_conflict"]:
                detail += "<br>语义冲突"
        values = [state, a, b, item["change"], score, gap, note, detail, extra]
        return "<tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>"

    title = escape(data["source"]["scan"] + " → " + data["target"]["scan"])
    states = dict(review="低置信", proposed="候选", unresolved="左侧未配")
    reasons = {
        "reciprocal_surface": "双向表面覆盖与深度一致",
        "granularity_conflict": "粒度冲突，保留不确定",
        "unreliable_depth": "反光或透明表面需复查",
        "insufficient_views": "有效视角不足", "occluded": "遮挡",
        "surface_remains": "原位置仍有表面", "weak_free_space": "空出证据不足",
        "possible_counterpart": "对侧存在相似实例", "verified_free_space": "多视角显示原位置空出",
        "weak_identity": "身份有歧义", "no_alignment": "配准不足",
        "conflicting_geometry": "几何证据冲突", "stable_surface": "位置与表面一致",
        "weak_surface": "表面证据不足", "displaced_and_vacated": "位移且原占据区域空出",
        "unconfirmed_displacement": "位移缺少深度支持", "motion_deadband": "位移落在不确定区间",
    }
    blocks = []
    for level, name in [("fine", "层次匹配"), ("coarse", "粗层"), ("flat", "平层对照")]:
        layer = data[level]
        rows = []
        for item in layer["rows"]:
            m = item["match"]
            gap = f'{m["residual_m"]*100:.1f}' if m and "residual_m" in m else ""
            rows.append(row(item, states[item["status"]], label(item["source"]),
                            label(m["target"]) if m else "—", m["score"] if m else "", gap,
                            "<br>".join(map(option, item["alternatives"]))))
        for n in layer["unmatched_target"]:
            rows.append(row(n, "右侧未配", "—", label(n)))
        counts = "　".join(f"{k} {v}" for k, v in data["changes"]["counts"][level].items())
        blocks.append(f'<section><h2>{name} · {layer["assigned"]} 对</h2><p>{counts}</p>'
                      '<table><thead><tr><th>状态</th><th>源节点</th><th>目标节点</th>'
                      '<th>变化</th><th>得分</th><th>中心残差 cm</th><th>依据 · 表面 / 空出 / 遮挡</th><th>粒度候选 · A → B</th><th>其他候选与得分</th></tr></thead>'
                      '<tbody>' + "".join(rows) + "</tbody></table></section>")
    joint = data["joint"]
    aliases = {"cross": "跨层", "mixed": "混合", "fine": "细层", "coarse": "粗层"}
    def describe(event, side):
        ids = joint["by_id"][side]
        return "<br>".join(escape(k+" "+ids[k]["name"]) for k in event[side])

    def joint_row(event, idx=None):
        coverage = event.get("coverage")
        accepted = idx is not None
        state = f"入选 #{idx}" if accepted else "备选"
        evidence = (f'双向最低覆盖 {coverage:.0%}，小半径 {event["inner_coverage"]:.0%}'
                    if coverage is not None else "原细层对应")
        if "global_margin" in event:
            rep = event.get("representation_margin")
            evidence += f'，全局差值 {event["global_margin"]:.3f}'
            if rep is not None:
                evidence += f'，表示差值 {rep:.3f}'
        patch = event.get("patch")
        if patch and patch.get("support", 0):
            evidence += (f'，Patch 质量 {patch["quality"]:.3f}，'
                         f'覆盖 {patch["sigma_source"]:.1%}/{patch["sigma_target"]:.1%}，'
                         f'支持 {patch["support"]}')
        if not accepted:
            evidence += "<br>与入选组 " + "、".join("#"+str(k) for k in event["conflicts"]) + " 竞争"
        leaves = []
        for side in ("source", "target"):
            leaves.append(" ".join(f for k in event[side] for f in joint["by_id"][side][k]["leaves"]))
        cells = [state, describe(event, "source"), describe(event, "target"), event["change"],
                 event["utility"], aliases[event["route"]], evidence,
                 f'{event["kind"]}（节点分组 {event.get("node_kind", event["kind"])}）', " → ".join(leaves)]
        return f'<tr data-route="{event["route"]}" data-pick="{int(accepted)}">' + "".join(
            f"<td>{v}</td>" for v in cells) + "</tr>"

    events = joint["events"]
    first = sorted(enumerate(events), key=lambda pair: pair[1]["route"] not in ("cross", "mixed"))
    body = "".join(joint_row(e, i) for i, e in first)
    body += "".join(joint_row(e) for e in joint["alternatives"])
    blocks.append(f'<section><h2>联合分配 · 入选 {len(events)} 组</h2>'
                  '<p>C 为粗节点，F 为细节点。同侧的同一细节点只计一次。备选不计入结果。'
                  '求解器最大化总收益。跨层或重新分组的候选不自动继承变化结论。</p>'
                  '<table><thead><tr><th>方案</th><th>源节点</th><th>目标节点</th><th>变化</th>'
                  '<th>收益</th><th>层级</th><th>依据</th><th>粒度</th><th>占用的细节点</th></tr></thead>'
                  '<tbody>' + body + '</tbody></table></section>')
    Path(path).write_text("""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>RealSG Match</title><style>body{margin:3%;font:15px/1.6 system-ui;color:#153444}
input,select{padding:8px;margin:4px;font:inherit}table{border-collapse:collapse;width:100%}
th{text-align:left;position:sticky;top:0;background:#164651;color:white}
th,td{padding:10px}td:first-child{white-space:nowrap;font-weight:bold}
tr:nth-child(even){background:#eef5f5}td:last-child{font-size:12px;color:#526575}
td:nth-child(4){font-weight:700;color:#62727b}
tr[data-change=unchanged] td:nth-child(4){color:#167352}
tr[data-change=moved] td:nth-child(4){color:#b15809}
tr[data-change=appear] td:nth-child(4){color:#2550bc}
tr[data-change=disappear] td:nth-child(4){color:#a32f63}
td:nth-child(7){min-width:220px;font-size:13px}tr[data-flag] td:first-child{color:#9e4d1a}</style><h1>""" + title + """</h1>
<p>A → B 自动预测。粒度描述节点分组，物理变化独立判断。split 拆分，merge 合并，resegmented 多对多重分割。双方匹配计一次，单侧观测各计一次。unknown 保留不确定性。表面、空出、遮挡表示对侧深度证据占采样点的比例。</p>
<select id="level"><option>层次匹配</option><option>粗层</option><option>平层对照</option><option selected>粗细联合</option></select>
<select id="route"><option value="">全部层级</option><option value="cross">跨层</option>
<option value="mixed">混合</option><option value="coarse">粗层</option><option value="fine">细层</option></select>
<select id="pick"><option value="1">只看入选</option><option value="0">只看跨层与混合备选</option>
<option value="">全部方案</option></select>
<select id="state"><option value="">所有状态</option><option>候选</option><option>低置信</option>
<option>左侧未配</option><option>右侧未配</option></select>
<select id="change"><option value="">全部变化</option><option>unchanged</option>
<option>appear</option><option>disappear</option><option>moved</option><option>unknown</option></select>
<select id="grain"><option value="">全部粒度</option><option>one_to_one</option>
<option>split</option><option>merge</option><option>resegmented</option><option>unresolved</option></select>
<input id="query" type="search" placeholder="搜索 door、C3、F21 等"><b id="count"></b>
""" + "".join(blocks) + """
<script>
function update(){
 let total=0;
 const find=id=>document.getElementById(id);
 const joint=find('level').selectedIndex===3;
 find('route').hidden=find('pick').hidden=!joint;
 find('state').hidden=joint;
 find('grain').disabled=find('level').selectedIndex===2;
 document.querySelectorAll('section').forEach((block,i)=>{
 block.hidden=i!==find('level').selectedIndex;
 if(block.hidden)return;
 for(const r of block.querySelectorAll('tbody tr')){
 let [s,a,b,c]=Array.from(r.cells,c=>c.textContent);
 r.toggleAttribute('data-flag',s!=='候选');
 r.dataset.change=c;
 r.hidden=(joint && ((find('route').value && find('route').value!==r.dataset.route)||
 (find('pick').value && find('pick').value!==r.dataset.pick)))||(i!==2 && find('grain').value && r.cells[7].firstChild.textContent!==find('grain').value)||(find('change').value && c!==find('change').value)||(!joint && find('state').value && s!==find('state').value)||
 !(a+' '+b).toLowerCase().includes(find('query').value.trim().toLowerCase());
 if(!r.hidden)total++;
 }
 });
 find('count').textContent=total+' 行';
}
document.addEventListener('input',update);update();
</script></html>""", encoding="utf-8")
