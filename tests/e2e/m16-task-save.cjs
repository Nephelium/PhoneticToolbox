// Verify task state across an injected persistence failure using the normal recording UI.
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const root = path.resolve(__dirname, '../..');

async function main() {
  const {createServer} = await import(pathToFileURL(path.join(root, 'frontend/node_modules/vite/dist/node/index.js')));
  const {chromium} = require(path.join(process.env.USERPROFILE, '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
  const server = await createServer({root:path.join(root,'frontend'),server:{host:'127.0.0.1',port:0,hmr:false}});
  let browser;
  try {
    await server.listen();
    browser = await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
    const page = await browser.newPage({viewport:{width:1920,height:1080}});
    await page.goto(server.resolvedUrls.local[0]+'tests/m16-workflow.html');
    const scope=page.locator('.recording-page');
    for(const id of ['T001','T002']){
      await scope.getByRole('button',{name:'＋ 新任务',exact:true}).click();
      await scope.getByLabel('任务编号',{exact:true}).fill(id);
      await scope.getByRole('button',{name:'完成编辑',exact:true}).click();
    }
    await scope.locator('.task-order button').last().click();
    await page.waitForFunction(()=>window.__recordingQA.snapshot?.project.tasks.length===2);
    const before=await page.evaluate(()=>JSON.stringify(window.__recordingQA.snapshot.project));
    await page.evaluate(()=>window.__recordingQA.failNextSave());
    await scope.locator('.delete-task').click();
    await scope.getByText('Test save failure').waitFor();
    assert.equal(await scope.locator('.task-row').count(),2);
    assert.match(await scope.locator('.task-row.selected').innerText(),/T002/);
    assert.equal(await page.evaluate(()=>JSON.stringify(window.__recordingQA.snapshot.project)),before);
    await scope.locator('.delete-task').click();
    await page.waitForFunction(()=>window.__recordingQA.snapshot.project.tasks.length===1);
    assert.match(await scope.locator('.task-row.selected').innerText(),/T001/);
    console.log('Recording page retains the task, list and selection on failure; retry commits one deletion.');
  } finally {
    await browser?.close();
    await server.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
