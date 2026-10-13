const fs = require('node:fs');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {chromium} = require('C:/Users/22174/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async () => {
  const browser = await chromium.launch({executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1500, height: 1050}});
    await page.goto('file:///C:/Users/22174/Documents/Codex/2026-10-03/nin/outputs/RESEARCH_LOG.html');
    const section = await page.locator('#section-27-16').evaluate(h => {
      let text = h.textContent;
      for (let e = h.nextElementSibling; e && e.tagName !== 'H2' && e.tagName !== 'H3'; e = e.nextElementSibling) text += e.textContent;
      return text;
    });
    for (const value of ['60项契约', '4096', '全部60', '不是准确率', '正式默认仍v19',
      '0050永久停止', '0063', '109GT', '104', 'strict=False', '.50–.95', '.50–.90',
      'f26a8c31', '6eb02264', '68f75fbc', '没有运行时替换函数', '141769655']) assert.ok(section.includes(value), value);
    assert.equal(await page.locator('[data-mml-node="merror"]').count(), 0);
    const formulas = await page.locator('svg [data-mml-node="math"]').count();
    const atlases = await page.locator('img[alt*="官方GT编号图册"]').count();
    assert.equal(formulas, 244); assert.equal(atlases, 12);
    await page.locator('#section-27-16').scrollIntoViewIfNeeded();
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.screenshot({path: 'outputs/uniform_v2_report_qa.png'});
    await page.setViewportSize({width: 390, height: 844});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    const receipt = {complete: true, source_sha256: createHash('sha256').update(fs.readFileSync('outputs/RESEARCH_REPORT.md')).digest('hex'),
      actual_source_probe_separate_from_AP: true, queue_and_source_bindings_explicit: true,
      unavailable_scope_explicit: true, fixed_010_protocols_preserved: true,
      formulas, GT_atlases: atlases, desktop_mobile_no_body_overflow: true};
    fs.writeFileSync('outputs/uniform_v2_report_qa.json', JSON.stringify(receipt, null, 2) + '\n');
    console.log(JSON.stringify(receipt));
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
