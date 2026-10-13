const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { chromium } = require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async () => {
  const browser = await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
  const page = await browser.newPage({viewport:{width:1400,height:1000}});
  const errors = []; page.on('pageerror', e => errors.push(e.message));
  await page.goto('file:///'+path.resolve('outputs/RESEARCH_LOG.html').replaceAll('\\','/'));
  await page.evaluate(async () => {
    await Promise.all([...document.images].map(async image => {
      image.loading = 'eager';
      try { await image.decode(); } catch (_) {}
    }));
  });
  const scores = JSON.parse(fs.readFileSync('outputs/v19_final_validation.json','utf8')).scenes[1];
  const metricText = [25,50,75].map(t=>(scores['AP'+t]*100).toFixed(2)+'%').join('/');
  const desktop = await page.evaluate(metricText => ({
    version:document.querySelector('meta[name="report-version"]').content,
    updated:document.querySelector('meta[name="report-updated"]').content,
    sourceHash:document.querySelector('meta[name="source-sha256"]').content,
    edition:document.querySelector('.edition').textContent,
    latestSummary:[...document.querySelectorAll('h2')].some(h=>h.textContent==='v19 更新摘要（当前最终版）'),
    latestChapter:document.querySelector('#section-26').textContent,
    latestNavigation:!!document.querySelector('nav a[href="#section-26"]'),
    latestMetrics:document.querySelector('main').textContent.includes(metricText),
    preservedGroundTruth:document.querySelector('#section-6-9').textContent.includes('GT说明'),
    gtAtlasImages:document.querySelectorAll('img[alt*="官方GT编号图册"]').length,
    trees:document.querySelectorAll('.pipeline-tree').length,
    branches:document.querySelectorAll('.pipeline-tree details').length,
    formulas:document.querySelectorAll('svg [data-mml-node="math"]').length,
    formulaErrors:document.querySelectorAll('[data-mml-node="merror"]').length,
    overflow:document.documentElement.scrollWidth>window.innerWidth,
    images:[...document.images].every(i=>i.complete&&i.naturalWidth>0)
  }),metricText);
  const gtTables = await page.evaluate(() => ['6-9-2','6-9-3','6-9-4'].map(section => {
    let element = document.querySelector(`#section-${section}`).nextElementSibling;
    while (element && element.tagName !== 'TABLE') element = element.nextElementSibling;
    return [...element.querySelectorAll('tbody tr')].map(row => [...row.cells].map(cell=>cell.textContent.trim()));
  }));
  const gtIndex = JSON.parse(fs.readFileSync('outputs/v19_gt_report_index.json','utf8'));
  for (let scene = 0; scene < gtTables.length; scene++) {
    const records = gtIndex.guides[scene].instances;
    assert.equal(gtTables[scene].length,records.length);
    gtTables[scene].forEach((row,index)=>{
      const record = records[index];
      assert.equal(row[0],`GT-${String(record.gt_id).padStart(3,'0')}`);
      assert.equal(row[1],record.official_label);
      assert.deepEqual(row[4].split(' / '),Object.values(record.aligned_matches).map(match=>match?`P-${match.prediction_id}`:'未匹配'));
      assert.deepEqual(row[5].split(' / '),Object.values(record.strict_matches).map(match=>match?`P-${match.prediction_id}`:'未匹配'));
      assert.equal(row[6],record.frame_id);
    });
  }
  const kitchen=gtIndex.guides[1].instances;
  for(const id of [28,29]) {
    const record=kitchen.find(r=>r.gt_id===id);
    assert.ok(record.best_prediction.member_prediction_ids.length===2);
    assert.ok(record.aligned_matches['0.5']);
    assert.equal(record.strict_matches['0.5'],null);
  }
  assert.ok(await page.locator('#section-27').textContent().then(t=>t.includes('MATCH-3D')));
  const transfer = JSON.parse(fs.readFileSync('scan200_partial_work/partial_candidate_evaluation.json','utf8'));
  assert.equal(transfer.complete,true);
  assert.equal(transfer.full_point_cloud_and_scene_graph,true);
  assert.deepEqual(transfer.scenes,['scene0025_00','scene0030_00','scene0046_00']);
  const transferText = await page.locator('#section-27-10').evaluate(heading => {
    let value = '';
    for (let element = heading.nextElementSibling; element && element.tagName !== 'H2'; element = element.nextElementSibling)
      value += element.textContent;
    return value;
  });
  for (const row of transfer.results) {
    const triple = metrics => [metrics['all_ap_25%'],metrics['all_ap_50%'],metrics['all_ap']]
      .map(value => (100*value).toFixed(2)).join('/') + '%';
    assert.ok(transferText.includes(row.scene_id));
    assert.ok(transferText.includes(triple(row.metrics)));
    assert.ok(transferText.includes(triple(row.baselines.v19)));
    assert.ok(transferText.includes(triple(row.baselines.ESAM)));
  }
  const diagnostic = JSON.parse(fs.readFileSync('v20_work/native_anchor_candidate/diagnostics/six_scene_geometry_ranking_audit.json','utf8'));
  assert.equal(diagnostic.complete,true);
  assert.equal(diagnostic.new_AP_evaluation,false);
  const diagnosticRows = await page.locator('#section-27-12').evaluate(heading => {
    let element = heading.nextElementSibling;
    while (element && element.tagName !== 'TABLE') element = element.nextElementSibling;
    return [...element.querySelectorAll('tbody tr')].map(row => [...row.cells].map(cell=>cell.textContent.trim()));
  });
  const scenes = [...new Set(diagnostic.rows.map(row=>row.scene_id))];
  assert.equal(diagnosticRows.length,scenes.length);
  scenes.forEach((scene,index) => {
    const rows = ['v19','SAGE-CORE-V','ESAM'].map(method=>diagnostic.rows.find(row=>row.scene_id===scene&&row.method===method));
    assert.deepEqual(diagnosticRows[index],[scene,String(rows[0].eligible_GT_instances),
      rows.map(row=>row.best_IoU_many_to_one_counts_strict['>0.50']).join(' / '),
      rows.map(row=>row.best_IoU_many_to_one_counts_strict['>0.90']).join(' / ')]);
  });
  desktop.six_scan_receipt_diagnostic_rows_verified = diagnosticRows.length;
  const native = JSON.parse(fs.readFileSync('v20_work/native_anchor_candidate/scene0011_00_independent_evaluation.json','utf8'));
  assert.equal(native.complete,true);
  assert.equal(native.single_scan_only,true);
  assert.equal(native.full_three_scan_suite_complete,false);
  const sage = JSON.parse(fs.readFileSync('v20_work/sage_verified_core_evaluation.json','utf8')).results.find(row=>row.scene_id===native.scene);
  const nativeRows = await page.locator('#section-27-13').evaluate(heading => {
    let element = heading.nextElementSibling;
    while (element && element.tagName !== 'TABLE') element = element.nextElementSibling;
    return [...element.querySelectorAll('tbody tr')].map(row=>[...row.cells].map(cell=>cell.textContent.trim()));
  });
  const rowFor = (label,metrics)=>[label,...['all_ap_25%','all_ap_50%','all_ap'].map(key=>(100*metrics[key]).toFixed(2)+'%')];
  assert.deepEqual(nativeRows,[rowFor('冻结v19',native.result.baselines.v19),
    rowFor('冻结SAGE-CORE-V',sage.metrics),rowFor('官方ESAM',native.result.baselines.ESAM),
    rowFor('原生锚点与残余表面候选',native.result.metrics)]);
  desktop.native_anchor_single_scan_actual_metrics_verified = native.scene;
  desktop.gtIndexRows = gtTables.map(rows=>rows.length);
  const tree = page.locator('.pipeline-tree');
  if (desktop.trees) {
    await tree.locator(':scope > li > details > summary').first().click();
    desktop.collapseWorks = await tree.locator(':scope > li > details').first().evaluate(el=>!el.open);
    await tree.locator(':scope > li > details > summary').first().click();
    fs.mkdirSync('outputs/figures',{recursive:true});
    await tree.screenshot({path:'scan200_partial_work/v19_flow_tree_partial_qa.png'});
  }
  await page.setViewportSize({width:390,height:844});
  const mobile = await page.evaluate(() => ({overflow:document.documentElement.scrollWidth>window.innerWidth}));
  const markdown = fs.readFileSync('outputs/RESEARCH_REPORT.md','utf8').replace(/\r\n/g,'\n');
  assert.equal(desktop.sourceHash,createHash('sha256').update(markdown).digest('hex'));
  assert.equal(desktop.version,'v19');
  const sourceDate = markdown.match(/^更新：([0-9]{4}-[0-9]{2}-[0-9]{2})。/m)?.[1];
  assert.ok(sourceDate, 'Source report must explicitly declare its update date');
  assert.equal(desktop.updated,sourceDate);
  assert.ok(desktop.edition.includes('v19')&&desktop.edition.includes(sourceDate));
  assert.ok(desktop.latestSummary&&desktop.latestNavigation&&desktop.latestMetrics&&desktop.preservedGroundTruth);
  assert.equal(desktop.gtAtlasImages,gtIndex.guides.reduce((n,g)=>n+g.figures.length,0));
  assert.ok(await page.title().then(t=>t.startsWith('EviScene')));
  assert.ok(await page.locator('#section-26-6').textContent().then(t=>t.includes('冻结v19')&&t.includes('原始流程')));
  assert.deepEqual(desktop.gtIndexRows,[10,109,10]);
  assert.ok(desktop.latestChapter.startsWith('26. 版本 v19'));
  assert.ok(fs.readFileSync('outputs/RESEARCH_LOG.tex','utf8').includes('\\date{'+sourceDate+'}'));
  assert.equal(desktop.formulaErrors,0);
  assert.equal(desktop.overflow,false);
  assert.equal(mobile.overflow,false);
  assert.equal(desktop.images,true);
  assert.deepEqual(errors,[]);
  fs.writeFileSync('scan200_partial_work/report_qa_partial_transfer.json',JSON.stringify({desktop,mobile,errors},null,2)+'\n');
  console.log(JSON.stringify({desktop,mobile,errors}));
  await browser.close();
})();
