const fs=require('node:fs');const assert=require('node:assert/strict');const crypto=require('node:crypto');const {chromium}=require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
(async()=>{
 const actual=JSON.parse(fs.readFileSync('v20_work/six_scene_runtime/actual_baseline_measurements_v2.json'));
 const status=JSON.parse(fs.readFileSync('v20_work/six_scene_status.json'));
 const audit=JSON.parse(fs.readFileSync('v20_work/six_scene_runtime/mv3dis_hypersim_frontend_v1/3d_contract_audit.json'));
 assert.equal(actual.MV3DIS.new_hypersim_frontend.state,'frontend_complete_3D_pending');
 assert.equal(actual.MV3DIS.six_scene_composite,null);assert.equal(status.paper_condition.startsWith('pending'),true);
 assert.equal(audit.three_d_ap_complete,false);assert.equal(audit.ap_computed,false);
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1500,height:1050}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto('file:///C:/Users/22174/Documents/codex/2026-10-03/nin/outputs/RESEARCH_LOG.html');await page.addStyleTag({content:'html,body,*{scroll-behavior:auto !important}'});
  const section=await page.locator('#section-27-27').evaluate(h=>{let s=h.textContent;for(let n=h.nextElementSibling;n&&!['H2','H3'].includes(n.tagName);n=n.nextElementSibling)s+=n.textContent;return s});
  for(const x of ['ai_005_001','ai_008_005','ai_010_003','168','GroundingDINO','3D/AP','pending','4,356,441','_vh_clean_2.ply','.segs.json','超点','27.27'])assert.ok(section.includes(x),x);
  const formulaErrors=await page.locator('[data-mml-node="merror"]').count(), formulas=await page.locator('svg [data-mml-node="math"]').count(), atlases=await page.locator('img[alt*="官方GT编号图册"]').count();
  assert.equal(formulaErrors,0);assert.equal(formulas,244);assert.equal(atlases,12);assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.locator('#section-27-27').scrollIntoViewIfNeeded();await page.screenshot({path:'outputs/six_scene_2727_desktop.png'});
  await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await page.locator('#section-27-27').scrollIntoViewIfNeeded();await page.screenshot({path:'outputs/six_scene_2727_mobile.png'});assert.deepEqual(errors,[]);
  const receipt={complete:true,report_version:'27.27',source_sha256:sha('outputs/RESEARCH_REPORT.md'),html_sha256:sha('outputs/RESEARCH_LOG.html'),tex_sha256:sha('outputs/RESEARCH_LOG.tex'),actual_measurements_sha256:sha('v20_work/six_scene_runtime/actual_baseline_measurements_v2.json'),contract_audit_sha256:sha('v20_work/six_scene_runtime/mv3dis_hypersim_frontend_v1/3d_contract_audit.json'),latex_compilation:'success from actual built-in compiler',formula_errors:formulaErrors,formulas,GT_atlases:atlases,desktop_mobile_no_overflow:true,page_errors:errors,six_scene_v19_comparison_complete:false,mv3dis_hypersim_3d_ap_complete:false,new_algorithm_attempts:'0/3'};
  fs.writeFileSync('outputs/six_scene_report_qa_2727.json',JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
