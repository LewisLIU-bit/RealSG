const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const {chromium}=require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1500,height:1050}});
  await page.goto('file:///C:/Users/22174/Documents/Codex/2026-10-03/nin/outputs/RESEARCH_LOG.html');
  const text=await page.locator('#section-27-22').evaluate(h=>{let t=h.textContent;for(let e=h.nextElementSibling;e&&e.tagName!=='H2'&&e.tagName!=='H3';e=e.nextElementSibling)t+=e.textContent;return t;});
  const r=JSON.parse(fs.readFileSync('v20_work/measured_entity_envelope_bundle/previous_result_and_next_declaration.json','utf8'));
  const fmt=(m,k=['all_ap_25%','all_ap_50%','all_ap'])=>k.map(x=>(100*m[x]).toFixed(2)).join('/')+'%';
  for(const row of r.scan_results){assert.ok(text.includes(row.scene));assert.ok(text.includes(fmt(row.candidate)));for(const m of Object.values(row.baselines))assert.ok(text.includes(fmt(m)));}
  assert.ok(text.includes(fmt(r.kitchen_points)));assert.ok(text.includes(fmt(r.kitchen_boxes,['geometry_only_box_AP25','geometry_only_box_AP50','geometry_only_box_AP'])));
  for(const s of ['三项指标都与v19逐项相同','92项契约','尚无AP','方法族完成数仍保守记16','正式v19与历史结果保留','父级冲突字段无效','修正后另存v2'])assert.ok(text.includes(s),s);
  assert.equal(await page.locator('[data-mml-node="merror"]').count(),0);assert.equal(await page.locator('svg [data-mml-node="math"]').count(),244);
  assert.equal(await page.locator('img[alt*="官方GT编号图册"]').count(),12);assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.locator('#section-27-22').scrollIntoViewIfNeeded();await page.screenshot({path:'outputs/measured_envelope_qa.png'});
  await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  const receipt={complete:true,source_sha256:crypto.createHash('sha256').update(fs.readFileSync('outputs/RESEARCH_REPORT.md')).digest('hex'),all_six_scans_and_two_kitchen_metrics_checked:true,formulas:244,GT_atlases:12,desktop_mobile_no_overflow:true,next_plan_not_claimed_accuracy:true,independent_diagnostic_error_disclosed:true,formal_default:'v19'};
  fs.writeFileSync('outputs/measured_envelope_report_qa.json',JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
