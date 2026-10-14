const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const {chromium}=require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1500,height:1050}});
  await page.goto('file:///C:/Users/22174/Documents/Codex/2026-10-03/nin/outputs/RESEARCH_LOG.html');
  const text=await page.locator('#section-27-19').evaluate(h=>{let t=h.textContent;for(let e=h.nextElementSibling;e&&e.tagName!=='H2'&&e.tagName!=='H3';e=e.nextElementSibling)t+=e.textContent;return t;});
  const result=JSON.parse(fs.readFileSync('v20_work/branch_preserving_bundle/previous_result_and_next_declaration.json','utf8'));
  const keys=['all_ap_25%','all_ap_50%','all_ap'];
  const fmt=(m,fields=keys)=>fields.map(k=>(100*m[k]).toFixed(2)).join('/')+'%';
  for(const row of result.scan_results){assert.ok(text.includes(row.scene));assert.ok(text.includes(fmt(row.candidate)));for(const baseline of Object.values(row.baselines))assert.ok(text.includes(fmt(baseline)));}
  assert.ok(text.includes(fmt(result.kitchen_points)));
  assert.ok(text.includes(fmt(result.kitchen_boxes,['geometry_only_box_AP25','geometry_only_box_AP50','geometry_only_box_AP'])));
  for(const word of ['正式默认仍为v19','82项WSL契约','新方案尚无AP结果','0050永久停止','没有改评价规则或用GT选择框','完成方法族仍为16'])assert.ok(text.includes(word),word);
  assert.equal(await page.locator('[data-mml-node="merror"]').count(),0);
  const formulaCount=await page.locator('svg [data-mml-node="math"]').count();assert.equal(formulaCount,244);
  const atlases=await page.locator('img[alt*="官方GT编号图册"]').count();assert.equal(atlases,12);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.locator('#section-27-19').scrollIntoViewIfNeeded();await page.screenshot({path:'outputs/evidence_result_qa.png'});
  await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  const receipt={complete:true,source_sha256:crypto.createHash('sha256').update(fs.readFileSync('outputs/RESEARCH_REPORT.md')).digest('hex'),all_six_scans_and_two_kitchen_metrics_checked:true,formulaCount,atlases,desktop_mobile_no_overflow:true,new_candidate_not_claimed_successful:true,formal_default:'v19'};
  fs.writeFileSync('outputs/evidence_result_qa.json',JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
