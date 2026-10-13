const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const {chromium}=require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
 const b=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 try{
  const p=await b.newPage({viewport:{width:1500,height:1050}});
  await p.goto('file:///C:/Users/22174/Documents/Codex/2026-10-03/nin/outputs/RESEARCH_LOG.html');
  const text=await p.locator('#section-27-18').evaluate(h=>{let t=h.textContent;for(let e=h.nextElementSibling;e&&e.tagName!=='H2'&&e.tagName!=='H3';e=e.nextElementSibling)t+=e.textContent;return t;});
  const result=JSON.parse(fs.readFileSync('v20_work/evidence_preserving_bundle/previous_result_and_next_declaration.json','utf8'));
  const keys=['all_ap_25%','all_ap_50%','all_ap'];
  const fmt=m=>keys.map(k=>(100*m[k]).toFixed(2)).join('/')+'%';
  for(const r of result.scan_results){assert.ok(text.includes(r.scene));assert.ok(text.includes(fmt(r.candidate)));for(const m of Object.values(r.baselines))assert.ok(text.includes(fmt(m)));}
  assert.ok(text.includes(fmt(result.kitchen_points)));
  const boxes=['geometry_only_box_AP25','geometry_only_box_AP50','geometry_only_box_AP'];assert.ok(text.includes(boxes.map(k=>(100*result.kitchen_boxes[k]).toFixed(2)).join('/')+'%'));
  for(const s of ['正式默认保留v19','不能只归咎于排序','oracle','GT没有导出','独立新身份数均为0','75项WSL契约','2e478e02','58500206','cbe84d4d','新方案尚无AP','0050永久停止'])assert.ok(text.includes(s),s);
  assert.equal(await p.locator('[data-mml-node="merror"]').count(),0);
  assert.equal(await p.locator('svg [data-mml-node="math"]').count(),244);assert.equal(await p.locator('img[alt*="官方GT编号图册"]').count(),12);
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await p.locator('#section-27-18').scrollIntoViewIfNeeded();await p.screenshot({path:'outputs/coherent_result_qa.png'});
  await p.setViewportSize({width:390,height:844});assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  const r={complete:true,source_sha256:crypto.createHash('sha256').update(fs.readFileSync('outputs/RESEARCH_REPORT.md')).digest('hex'),actual_six_scan_and_two_kitchen_metrics_checked:true,diagnostic_oracle_not_actual_AP:true,next_plan_not_claimed_improvement:true,formulas:244,GT_atlases:12,desktop_mobile_no_overflow:true};
  fs.writeFileSync('outputs/coherent_result_qa.json',JSON.stringify(r,null,2)+'\n');console.log(JSON.stringify(r));
 }finally{await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
