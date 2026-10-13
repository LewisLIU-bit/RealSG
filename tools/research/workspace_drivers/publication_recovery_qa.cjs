const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const {chromium}=require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1500,height:1050}});
  await page.goto('file:///C:/Users/22174/Documents/Codex/2026-10-03/nin/outputs/RESEARCH_LOG.html');
  const text=await page.locator('#section-27-17').evaluate(h=>{
   let text=h.textContent;for(let e=h.nextElementSibling;e&&e.tagName!=='H2'&&e.tagName!=='H3';e=e.nextElementSibling)text+=e.textContent;return text;
  });
  for(const s of ['399','plane_boxes','face_boxes','四场均退出1','没有候选完成证明和AP','70项契约','88个原文件',
   '不会再重复上游模型','9bb329cd','b6706ad8','9521a9dd','正式默认仍v19','109GT','104','0050永久停止','0063'])assert.ok(text.includes(s),s);
  assert.equal(await page.locator('[data-mml-node="merror"]').count(),0);
  assert.equal(await page.locator('svg [data-mml-node="math"]').count(),244);
  assert.equal(await page.locator('img[alt*="官方GT编号图册"]').count(),12);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  await page.locator('#section-27-17').scrollIntoViewIfNeeded();await page.screenshot({path:'outputs/publication_recovery_qa.png'});
  await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  const receipt={complete:true,source_sha256:crypto.createHash('sha256').update(fs.readFileSync('outputs/RESEARCH_REPORT.md')).digest('hex'),
   failures_are_not_precision_regression:true,inputs_and_contracts_not_AP:true,actual_upstream_reuse_explicit:true,
   original_closed_source_proof_explicit:true,unavailable_scope_preserved:true,formulas:244,GT_atlases:12,desktop_mobile_no_overflow:true};
  fs.writeFileSync('outputs/publication_recovery_qa.json',JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));
 } finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
