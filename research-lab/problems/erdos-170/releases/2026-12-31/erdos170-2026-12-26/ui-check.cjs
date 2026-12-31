const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright');
const path=require('node:path'), {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
(async()=>{
const browser=await chromium.launch({executablePath:process.env.CHROME||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless:true, args:['--disable-background-networking','--disable-sync','--no-first-run']});
try{
 const errors=[],url=pathToFileURL(path.join(__dirname,process.argv[2]||'map','index.html')).href;
 for(const [width,height] of [[1350,1070],[390,844],[320,800]]) {
 const p=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
 p.on('pageerror',e=>errors.push(e.message));
 await p.route('**/*',route=>route.request().url().startsWith('file:')?route.continue():route.abort());
 await p.goto(url);
 assert.equal(await p.locator('#plot rect[data-n]').count(),182);
 assert.equal(await p.locator('select option').count(),182);
 const checkWidth=async()=>assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
 await checkWidth();
 if(width>1000)await p.screenshot({path:'map/preview.png'});
 if(width===390)await p.screenshot({path:'logs/mobile.png',fullPage:true});
 await p.click('#mask');assert.equal(await p.locator('#plot path').count(),0);
 await p.click('#mask');assert.equal(await p.locator('#plot path').count(),2);
 await p.selectOption('#pick','145');assert.match(await p.innerText('#selected'),/0.44725/);
 await p.click('#zoom');assert.equal(await p.getAttribute('#zoom','aria-pressed'),'true');
 assert.ok(await p.locator('#plot rect[data-n]').count()<182);
 await p.click('#zoom');
 await p.click('[data-filter=cut]');assert.equal(await p.locator('select option').count(),6);assert.equal(await p.inputValue('#pick'),'63');
 await p.click('#prev');assert.equal(await p.inputValue('#pick'),'181');
 await p.click('#next');assert.equal(await p.inputValue('#pick'),'63');
 await p.click('[data-id="175"]');assert.match(await p.innerText('#selected'),/15 \/ 15/);
 await p.click('[data-id="53"]');assert.match(await p.innerText('#selected'),/78 \/ 78/);
 await p.locator('#plot [data-n="172"]').click();assert.equal(await p.inputValue('#pick'),'172');
 await p.click('[data-filter=window]');await checkWidth();
 const nNear=parseInt((await p.innerText('#target')).match(/[0-9]+/)[0]);assert.ok(nNear>0);
 await p.click('#target');assert.equal(await p.locator('select option').count(),nNear);
 assert.equal(await p.inputValue('#pick'),'177');
 await p.click('#target');assert.equal(await p.locator('select option').count(),182);
 if(width>1000){
  await p.click('[data-filter=all]');
  const all=await p.evaluate(()=>Array.from({length:182},(_,j)=>{
    const select=document.getElementById('pick');select.value=String(j);select.dispatchEvent(new Event('change'));
    const t=document.getElementById('selected').textContent, badge=document.querySelector('#selected .eyebrow').textContent;
    return Number(badge.split('/').pop().trim())===j && select.value===String(j) && !/NaN|undefined/.test(t)}));
  assert.equal(all.filter(Boolean).length,182);
 }
 console.log('PASS',width,height,await p.innerText('#intro'));
 await p.close();
 }
 assert.deepEqual(errors,[]);
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
