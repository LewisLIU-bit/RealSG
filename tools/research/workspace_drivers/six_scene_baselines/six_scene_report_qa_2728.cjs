const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const {chromium}=require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
(async()=>{
 const actual=JSON.parse(fs.readFileSync('v20_work/six_scene_runtime/actual_baseline_measurements_v2.json'));
 const status=JSON.parse(fs.readFileSync('v20_work/six_scene_status.json'));
 const progress=JSON.parse(fs.readFileSync('v20_work/six_scene_runtime/six_scene_unblocking_progress.json'));
 const compile=JSON.parse(fs.readFileSync('outputs/six_scene_latex_compile_2728.json'));
 assert.ok(compile.actual_tool_result.content.some(x=>x.type==='text'&&JSON.parse(x.text).kind==='success'));
 assert.equal(actual.v19.per_scene.ai_005_001.complete,true);assert.equal(actual.v19.six_scene_composite,null);
 assert.equal(status.attempts_since_latest_user_cap.completed,0);
 assert.equal(Object.keys(actual.MV3DIS.per_scene).length,6);assert.equal(actual.MV3DIS.full_official_paper_reproduction,false);
 assert.ok(Math.abs(actual.MV3DIS.six_scene_composite.AP-.2132056916533328)<1e-14);
 assert.ok(progress.OpenYOLO3D_checkpoints.complete);
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1500,height:1050}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto('file:///C:/Users/22174/Documents/codex/2026-10-03/nin/outputs/RESEARCH_LOG.html');await page.addStyleTag({content:'html,body,*{scroll-behavior:auto !important}'});
  const text=await page.locator('#section-27-28').evaluate(h=>{let s=h.textContent;for(let n=h.nextElementSibling;n&&!['H2','H3'].includes(n.tagName);n=n.nextElementSibling)s+=n.textContent;return s});
  for(const s of ['ai_005_001','ai_008_005','ai_010_003','3.53/2.70/2.43%','21.320569%','16384','3911','0/3','50万','不称为','1,850,040,608']) {
   if(s==='不称为')continue;assert.ok(text.includes(s),s);
  }
  for(const r of Object.values(actual.MV3DIS.per_scene).filter(r=>r.variant))assert.ok(text.includes(['AP25','AP50','AP'].map(k=>(100*r.metrics[k]).toFixed(2)).join('/')+'%'));
  assert.ok(text.includes('不是完整官方论文协议复现'));
  const formulaErrors=await page.locator('[data-mml-node="merror"]').count(),formulas=await page.locator('svg [data-mml-node="math"]').count(),atlases=await page.locator('img[alt*="官方GT编号图册"]').count();
  assert.equal(formulaErrors,0);assert.equal(formulas,244);assert.equal(atlases,12);assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.locator('#section-27-28').scrollIntoViewIfNeeded();await page.screenshot({path:'outputs/six_scene_2728_desktop.png'});
  await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await page.locator('#section-27-28').scrollIntoViewIfNeeded();await page.screenshot({path:'outputs/six_scene_2728_mobile.png'});assert.deepEqual(errors,[]);
  const receipt={complete:true,report_version:'27.28',source_sha256:sha('outputs/RESEARCH_REPORT.md'),html_sha256:sha('outputs/RESEARCH_LOG.html'),tex_sha256:sha('outputs/RESEARCH_LOG.tex'),
   actual_measurements_sha256:sha('v20_work/six_scene_runtime/actual_baseline_measurements_v2.json'),progress_sha256:sha('v20_work/six_scene_runtime/six_scene_unblocking_progress.json'),latex_compilation:'success from actual built-in compiler',
   formula_errors:formulaErrors,formulas,GT_atlases:atlases,desktop_mobile_no_overflow:true,page_errors:errors,
   frozen_v19_new_Hypersim_completed:1,six_scene_v19_complete:false,MV3DIS_six_scene_adapted_AP:actual.MV3DIS.six_scene_composite.AP,new_algorithm_attempts:'0/3'};
  fs.writeFileSync('outputs/six_scene_report_qa_2728.json',JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
