const fs = require('node:fs');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const { chromium } = require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const sha = path => crypto.createHash('sha256').update(fs.readFileSync(path)).digest('hex');
const triple = m => ['AP25','AP50','AP'].map(k => (m[k]*100).toFixed(2)).join('/')+'%';
(async () => {
  const actual = JSON.parse(fs.readFileSync('v20_work/six_scene_runtime/actual_baseline_measurements_v2.json'));
  const status = JSON.parse(fs.readFileSync('v20_work/six_scene_status.json'));
  const decision = JSON.parse(fs.readFileSync('v20_work/six_scene_decision.json'));
  const registration = JSON.parse(fs.readFileSync('v20_work/hypersim_cross_domain_preregistration.json'));
  const compile = JSON.parse(fs.readFileSync('outputs/six_scene_latex_compile_2726.json'));
  assert.ok(compile.actual_tool_result.content.some(x => x.type==='text' && JSON.parse(x.text).kind==='success'));
  assert.equal(status.v19.six_scene_mean_AP, null);
  assert.equal(status.attempts_since_latest_user_cap.completed, 0);
  assert.deepEqual(decision.scenes, actual.fixed_cohort);
  assert.deepEqual(decision.weights, [1,1,1,1,1,1]);
  assert.equal(sha(registration.original_registration.path), registration.original_registration.sha256);
  assert.equal(actual.MaskClustering.state,'complete');
  assert.equal(actual.MaskClustering.full_official_paper_reproduction,false);
  const browser = await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1500,height:1050}});
    const errors = []; page.on('pageerror',e=>errors.push(e.message));
    await page.goto('file:///C:/Users/22174/Documents/codex/2026-10-03/nin/outputs/RESEARCH_LOG.html');
    await page.addStyleTag({content:'html,body,*{scroll-behavior:auto !important}'});
    const text = await page.locator('#section-27-26').evaluate(heading=>{
      let value=heading.textContent;
      for(let node=heading.nextElementSibling;node&&!['H2','H3'].includes(node.tagName);node=node.nextElementSibling) value+=node.textContent;
      return value;
    });
    for(const s of actual.fixed_cohort) assert.ok(text.includes(s),s);
    for(const name of ['ESAM','MV3DIS','MaskClustering']) {
      for(const row of Object.values(actual[name].per_scene)) if(row.complete) assert.ok(text.includes(triple(row.metrics)),name+triple(row.metrics));
    }
    for(const value of ['40.47%','36.70%','3.77','0/3','pending','17.867636%','10.46%','不是作者旧特定检查点','31/34']) assert.ok(text.includes(value),value);
    const top = await page.locator('body').innerText();
    assert.ok(top.slice(0,5000).includes('每场1/6') || top.slice(0,5000).includes('六场等权'));
    const formulaErrors=await page.locator('[data-mml-node="merror"]').count();
    const formulas=await page.locator('svg [data-mml-node="math"]').count();
    const atlases=await page.locator('img[alt*="官方GT编号图册"]').count();
    assert.equal(formulaErrors,0); assert.equal(formulas,244); assert.equal(atlases,12);
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await page.locator('#section-27-26').scrollIntoViewIfNeeded();
    await page.screenshot({path:'outputs/six_scene_2726_desktop.png'});
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await page.locator('#section-27-26').scrollIntoViewIfNeeded();
    await page.screenshot({path:'outputs/six_scene_2726_mobile.png'});
    assert.deepEqual(errors,[]);
    const receipt={complete:true,report_version:'27.26',source_sha256:sha('outputs/RESEARCH_REPORT.md'),
      html_sha256:sha('outputs/RESEARCH_LOG.html'),tex_sha256:sha('outputs/RESEARCH_LOG.tex'),
      actual_measurements_sha256:sha('v20_work/six_scene_runtime/actual_baseline_measurements_v2.json'),
      latex_compile_receipt_sha256:sha('outputs/six_scene_latex_compile_2726.json'),latex_compilation:'success from actual built-in compiler',
      formula_errors:formulaErrors,formulas,GT_atlases:atlases,desktop_mobile_no_overflow:true,page_errors:errors,
      six_scene_v19_comparison_complete:false,new_algorithm_attempts:'0/3',full_official_MaskClustering_paper_reproduction:false};
    fs.writeFileSync('outputs/six_scene_report_qa_2726.json',JSON.stringify(receipt,null,2)+'\n');
    console.log(JSON.stringify(receipt));
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
