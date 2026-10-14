const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const {chromium}=require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1500,height:1050}});
  await page.goto('file:///C:/Users/22174/Documents/Codex/2026-10-03/nin/outputs/RESEARCH_LOG.html');
  const text=await page.locator('#section-27-20').evaluate(h=>{let t=h.textContent;for(let e=h.nextElementSibling;e&&e.tagName!=='H2'&&e.tagName!=='H3';e=e.nextElementSibling)t+=e.textContent;return t;});
  for(const word of ['七个场景exit均为0','七域均在正式AP调用前失败','expected_algorithm','5项专用回归通过','不据部分成绩宣布升级','正式默认仍v19','16方法族'])assert.ok(text.includes(word),word);
  assert.equal(await page.locator('[data-mml-node="merror"]').count(),0);
  assert.equal(await page.locator('svg [data-mml-node="math"]').count(),244);
  assert.equal(await page.locator('img[alt*="官方GT编号图册"]').count(),12);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.locator('#section-27-20').scrollIntoViewIfNeeded();await page.screenshot({path:'outputs/branch_recovery_qa.png'});
  await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  const r={complete:true,source_sha256:crypto.createHash('sha256').update(fs.readFileSync('outputs/RESEARCH_REPORT.md')).digest('hex'),failure_not_claimed_AP_or_success:true,seven_maps_separate_from_failed_evaluation:true,formulaCount:244,GT_atlases:12,desktop_mobile_no_overflow:true,formal_default:'v19'};
  fs.writeFileSync('outputs/branch_recovery_report_qa.json',JSON.stringify(r,null,2)+'\n');console.log(JSON.stringify(r));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
