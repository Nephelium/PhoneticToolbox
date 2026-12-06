// Exercise the shipped iframe, preference port, IndexedDB profile and Wasm worker.
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const assert = require('node:assert/strict');
const {chromium} = require(path.join(os.homedir(), '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
const [origin, out, scratch] = process.argv.slice(2);

(async () => {
  const ctx = await chromium.launchPersistentContext(path.join(scratch, 'chrome'), {
    channel:'chrome', headless:true, viewport:{width:1580,height:1020}, acceptDownloads:true,
    args:[...(process.env.PTB_M10_GPU==='system'?[]:['--use-angle=swiftshader','--enable-unsafe-swiftshader']),
      ...(process.env.PTB_M10_INVERSION_CLIP?['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--use-file-for-fake-audio-capture='+process.env.PTB_M10_INVERSION_CLIP]:[])]
  });
  const page = await ctx.newPage();
  page.setDefaultTimeout(45000);
  const errors = [], results = {};
  let frame;
  page.on('console',message=>{if(message.type()==='error')console.error(message.text());});
  page.on('pageerror', error => errors.push(error.message));
  await page.addInitScript(() => {
    window.vocalWebGL = 0;
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function(kind,...args){
      if(/webgl/.test(kind))window.vocalWebGL++;
      return original.call(this,kind,...args);
    };
  });
  const fields=JSON.parse(await fs.readFile(process.env.PTB_VOCAL_QA_FIELDS,'utf8')), saved=new Map();
  await page.route('**/api/v1/preferences**',async route=>{
    const module=new URL(route.request().url()).pathname.split('/')[4];
    if(!module)return route.fulfill({json:{modules:[...saved.values()],allowed_fields:fields}});
    if(route.request().method()==='PATCH'){
      const previous=saved.get(module);
      saved.set(module,{module,revision:(previous?.revision??0)+1,values:{...previous?.values,...route.request().postDataJSON().values}});
    }
    return route.fulfill({json:saved.get(module)??{module,revision:0,values:{}}});
  });
  async function ready(model){
    await frame.waitForFunction(model=>document.body?.dataset.geometryModel===model && document.body.dataset.engineState==='ready' &&
      document.body.dataset.posePending==='false' && document.querySelector('#loadIndicator')?.hidden,model);
  }
  function call(op,body={}){
    return frame.evaluate(async ([op,body])=>(await import('./platform.js')).request(op,body),[op,body]);
  }
  async function chart(){
    await frame.locator('#customPreset').click();
    return frame.locator('#presetChart button[data-ipa]').evaluateAll(items=>({
      unique:new Set(items.map(item=>item.dataset.ipa)).size,buttons:items.length,
      disabled:items.filter(item=>item.disabled).map(item=>item.dataset.ipa)
    }));
  }
  async function model(id){
    const sex=id.split('-')[0],dimension=id.endsWith('-2D')?'JD2-2D':'JD2';
    for(const [selector,value] of [['#speakerSex',sex],['#speakerSelect',dimension]]){
      if(await frame.locator(selector).inputValue()===value)continue;
      const planar=(selector==='#speakerSelect'?value:await frame.locator('#speakerSelect').inputValue())==='JD2-2D';
      const target=sex+(planar?'-2D':'');
      await Promise.all([frame.waitForURL(url=>url.searchParams.get('speaker')===target),frame.locator(selector).selectOption(value)]);
      await ready(planar?'sagittal':'spatial');
    }
  }
  async function jawTest(mode){
    const sample=()=>frame.evaluate(async()=>{
      const s=(await import('./app.js')).viewer.state;
      const c=s.contours,h=s.planar?.handles;
      return {params:s.params,root:s.manual_root,limited:s.limited,lip_shape:s.lip_shape,tongue_shape:s.tongue_shape,angle:s.params[3],tongue:h?h.surface:c.tongue[16],lip:h?h.lower_lip:c.lower_lip[4],
        upper:h?document.querySelector('[data-role=upper-incisor]').getAttribute('d'):c.upper_teeth,
        lower:h?document.querySelector('[data-role=lower-incisor]').getAttribute('d'):c.lower_teeth,
        target:s.params[9],areas:s.tube_areas};
    });
    const before=await sample();
    await frame.locator('#p-JA').evaluate(e=>{
      e.value='-7';e.dispatchEvent(new Event('input',{bubbles:true}));e.dispatchEvent(new Event('change',{bubbles:true}));
    });
    await frame.waitForFunction(async()=>((await import('./app.js')).viewer.state.params[3]===-7));
    await ready(mode);
    const after=await sample(),dy=k=>after[k][1]-before[k][1];
    assert.deepEqual(after.upper,before.upper);assert.notDeepEqual(after.lower,before.lower);
    assert(dy('lip')<-.05&&dy('tongue')<-.04,`${mode} jaw displacements: lip ${dy('lip')}, tongue ${dy('tongue')}`);
    assert(after.target<before.target);assert.notDeepEqual(after.areas,before.areas);
    if(mode==='sagittal')await frame.locator('#viewport').screenshot({path:path.join(out,'planar-jaw-open.png')});
    await frame.locator('#undoButton').evaluate(e=>e.click());
    await frame.waitForFunction(async angle=>((await import('./app.js')).viewer.state.params[3]===angle),before.angle);
    await ready(mode);
    const restored=await sample();await fs.writeFile(path.join(out,mode+'-jaw.json'),JSON.stringify({before,after,restored},null,2));
    assert.deepEqual(restored.areas,before.areas);
    return {from:before.angle,to:after.angle,lip_dy_cm:dy('lip'),tongue_dy_cm:dy('tongue')};
  }
  try {
    await page.goto(origin+'/app/');
    await page.getByLabel('登录名',{exact:true}).fill('vocal-qa');
    await page.getByLabel('密码',{exact:true}).fill('vocal-qa-local-password');
    await page.getByRole('button',{name:'登录',exact:true}).click();
    await page.addLocatorHandler(page.getByRole('dialog',{name:'公告'}), async dialog=>{
      await dialog.getByRole('button',{name:'知道了'}).click();
    });
    await page.locator('#tool-sidebar').getByRole('button',{name:'生理参数合成',exact:true}).click();
    frame=await(await page.locator('iframe[title="生理参数合成"]').elementHandle()).contentFrame();
    await ready('spatial');
    assert.equal((await call('meta')).execution,'browser-wasm');
    if(process.env.PTB_M10_INVERSION_CLIP){
      await require('./vocal-inversion-case.cjs')({page,frame,call,model,out,clip:process.env.PTB_M10_INVERSION_CLIP});
      assert.deepEqual(errors,[]);return;
    }
    if(process.env.PTB_M10_TEST_SPEAKERS==='1'){
      for(const id of ['JD2-2D','W02-2D','W02','JD2']){
        await model(id);
        const meta=await call('meta');
        assert.equal(meta.speaker,id);
        await frame.locator('#customPreset').click();
        results[id]={count:await frame.locator('#presetSet option[value=default]').innerText()};
        if(id.startsWith('W02')){
          await frame.locator('#adaptMalePoses summary').click();
          await frame.locator('#malePresetSet').selectOption('default');
          await frame.locator('#adaptMalePresetSet').click();
          await frame.waitForFunction(()=>document.querySelector('#presetSet').value!=='default');
          results[id].copied=await frame.locator('#presetSet').inputValue();
          if(id==='W02-2D'){
            const sequence=await frame.evaluate(async()=>{
              const {request}=await import('./platform.js'),{builtinCatalog}=await import('./presets.js');
              const meta=await request('meta');
              return request('sequence/ipa',{text:'a p j',presets:builtinCatalog({...meta,presets:{...meta.presets,
                ...Object.fromEntries(Object.entries(meta.starter_poses).map(([key,pose])=>[key,pose.params]))}})});
            });
            const consonant=sequence.frames.find(f=>f.name==='p');
            assert.ok(consonant);
            consonant.context_weights=[25,75];
            sequence.global_controls={coarticulation:{mode:'fixed',value:70}};
            const doc=await call('document/create',sequence);
            assert.equal(doc.version,10);
            const clip=await call('animation/prepare',sequence);
            assert.ok(clip.duration>0 && clip.token);
            results[id].coarticulationSeconds=clip.duration;
          }
        }
        await frame.locator('#presetCancel').click();
      }
      assert.notEqual(results['W02'].copied,results['W02-2D'].copied);
      assert.deepEqual(errors,[]);
      await fs.writeFile(path.join(out,'speakers.json'),JSON.stringify(results,null,2));
      return;
    }
    if(process.env.PTB_M10_TEST_SONG==='1'){
      const lyrics='微风来，荷花开',score='123*|531*';
      await model('JD2-2D');
      const trillPlaces=await frame.evaluate(async()=>{
        const {request}=await import('./platform.js'),{builtinCatalog}=await import('./presets.js');
        const meta=await request('meta');
        const presets=builtinCatalog({...meta,presets:{...meta.presets,...Object.fromEntries(
          Object.entries(meta.starter_poses).map(([id,pose])=>[id,pose.params]))}});
        const seq=await request('sequence/ipa',{text:'ʙ ʙ̥ r̪ r̪̊ r r̥ r̠ r̠̊ ʀ ʀ̥',presets});
        return seq.frames.map(f=>f.trill);
      });
      assert.deepEqual(trillPlaces,['bilabial','bilabial','dental','dental','alveolar','alveolar','postalveolar','postalveolar','uvular','uvular']);
      await frame.evaluate(()=>window.addEventListener('message',event=>{
        if(event.source===parent&&event.data?.type==='m10-response'&&event.data.value?.motion?.lyrics)
          window.sungLyrics=event.data.value.motion.lyrics;
      }));
      await frame.locator('#tab-motion').click();await frame.locator('#openTextSpeech').click();
      await page.locator('#speech-standard').selectOption('UntPhesoca严');
      await page.locator('#speech-source').fill(lyrics);
      await page.locator('#speech-ipa-5').waitFor();
      const words=await page.locator('.speech-word strong').allTextContents();
      assert.deepEqual(words,[...'微风来荷花开']);
      const ipa=await page.locator('.speech-reading input[id^=speech-ipa-]').evaluateAll(inputs=>inputs.map(i=>i.value));
      assert.equal(ipa.at(-1),'kʰa̠ɪ̯˥');
      await page.locator('#speech-sing').check();
      await page.locator('#speech-score').fill('1 2');
      assert(await page.locator('#speech-generate').isDisabled());
      assert.equal((await call('keyframes/load')).frames.length,0);
      await page.locator('#speech-score-file').setInputFiles({name:'melody.txt',mimeType:'text/plain',buffer:Buffer.from(score)});
      await page.waitForFunction(s=>document.querySelector('#speech-score')?.value.trim()===s,score);
      await page.locator('#speech-bpm').fill('96');await page.locator('#speech-vibrato').check();
      await page.locator('dialog[open]').screenshot({path:path.join(out,'singing-preview.png')});
      await page.locator('#speech-generate').click();
      await page.locator('#speech-generate').waitFor({state:'detached'});
      await frame.waitForFunction(()=>document.querySelector('#motionProgress').value>=.999&&document.querySelector('#motionHud').hidden,undefined,{timeout:240000});
      const sequence=await call('keyframes/load'),clip=await call('animation/prepare',sequence);
      const timings=await frame.evaluate(()=>window.sungLyrics);
      assert.equal(timings.length,words.length);
      const kai=sequence.frames.find(f=>f.name==='kʰ');
      assert(kai?.stop_release && kai.stop_timing.vot > .075);
      assert(!sequence.frames.some(f=>f.aspiration));
      assert(sequence.pitch_curve.length>10&&sequence.frames.some(f=>f.silent));
      const doc=await call('document/create',sequence);
      const restored=await call('document/validate',doc);
      assert.deepEqual(restored.frames,sequence.frames);assert.deepEqual(restored.pitch_curve,sequence.pitch_curve);
      await frame.locator('#exportVideo').click();
      const download=Promise.race([
        page.waitForEvent('download',{timeout:240000}),
        frame.locator('#videoStatus').filter({hasText:'导出失败'}).waitFor({timeout:245000})
          .then(async()=>{throw Error(await frame.locator('#videoStatus').innerText());})
      ]);
      await frame.locator('#videoStart').click();
      await(await download).saveAs(process.env.PTB_M10_SONG_MP4||path.join(scratch,'song.mp4'));
      if(process.env.PTB_M10_SONG_PROJECT)await fs.writeFile(process.env.PTB_M10_SONG_PROJECT,JSON.stringify(doc));
      await fs.writeFile(path.join(out,'song.json'),JSON.stringify({lyrics,words,ipa,score,bpm:96,trillPlaces,duration:clip.duration,timings,frames:sequence.frames.map(f=>({name:f.name,duration:f.duration,f0:f.f0})),pitch:sequence.pitch_curve},null,2));
      assert.deepEqual(errors,[]);return;
    }
    if(process.env.PTB_M10_TEST_TEXT==='1'){
      await frame.locator('#tab-motion').click();
      await frame.locator('#captureFrame').click();
      await frame.waitForFunction(()=>document.querySelectorAll('.pose-card').length===1);
      await frame.locator('#openTextSpeech').click();
      let dictRequests=0;
      page.on('request',req=>{if(req.url().endsWith('/cmudict.dict'))dictRequests++;});
      await page.locator('#speech-source').fill('你[a]');
      
      await page.locator('#speech-ipa-1').waitFor();
      assert.equal(await page.locator('#speech-ipa-1').inputValue(),'a');
      assert.equal(dictRequests,0);
      await page.locator('#speech-source').fill('好，read Qatestword');
      await page.locator('#speech-standard').selectOption('UntPhesoca严');
      
      await page.locator('#speech-ipa-0').waitFor();
      assert.equal(await page.locator('#speech-ipa-0').inputValue(),'x̞ɑ̟ʊ̯˨˩˧');
      assert.equal(await page.locator('#speech-ipa-2').inputValue(),'');
      assert.equal(await page.locator('#speech-generate').isDisabled(),true);
      const filename='pronunciations.tsv',buffer=Buffer.from('Qatestword\tla\nread\tli\nread\tlu\n');
      await page.locator('#speech-file').setInputFiles({name:filename,mimeType:'text/plain',buffer});
      await page.getByText(/优先使用个人词典/).waitFor();
      await page.locator('#speech-standard').selectOption('黄伯荣、廖序东《现代汉语》');
      
      await page.locator('#speech-ipa-2').waitFor();
      assert.equal(await page.locator('#speech-ipa-0').inputValue(),'xɑu˨˩˦');
      assert.equal(await page.locator('#speech-ipa-2').inputValue(),'la');
      await page.locator('.speech-word select').last().selectOption('lu');
      await page.locator('#speech-ipa-1').fill('ˈli');
      await page.locator('.speech-row input[type=number]').first().fill('250');
      await page.locator('dialog[open]').screenshot({path:path.join(out,'text-speech-preview.png')});
      const before=await call('keyframes/load');assert.equal(before.frames.length,1);
      await page.locator('#speech-generate').click();
      await page.waitForFunction(()=>!document.querySelector('#speech-generate'),{},{timeout:15000});
      await frame.waitForFunction(()=>document.querySelector('#motionProgress').value>=.999&&document.querySelector('#motionHud').hidden,undefined,{timeout:75000});
      const after=await call('keyframes/load');
      assert.deepEqual(after.frames.map(f=>f.name),['x','ɑ','u','⏸','l','i','l','a']);
      assert.equal(after.frames[3].duration,.25);assert(after.frames[5].f0>120&&after.frames[5].duration>.2);
      assert(after.pitch_curve.length>2);
      const prepared=await call('animation/prepare',after),audio=await call('animation/audio',{id:prepared.id});
      assert(audio.samples>48000&&Buffer.from(audio.base64,'base64').some(n=>n));
      await frame.locator('#undoClearFrames').click();
      await frame.waitForFunction(()=>document.querySelectorAll('.pose-card').length===1);
      assert.deepEqual((await call('keyframes/load')).frames,before.frames);
      await page.reload();await page.locator('#tool-sidebar').getByRole('button',{name:'生理参数合成',exact:true}).click();
      frame=await(await page.locator('iframe[title="生理参数合成"]').elementHandle()).contentFrame();
      await ready('spatial');await frame.locator('#tab-motion').click();await frame.locator('#openTextSpeech').click();
      await page.getByText(/优先使用个人词典/).waitFor();
      await page.locator('.speech-checkbox input').uncheck();
      await page.locator('#speech-source').fill('银行，hello!');
      
      await page.locator('#speech-ipa-2').waitFor();
      const alternatives=page.locator('.speech-row').nth(1).locator('select');
      const hang='xɑŋ˧˥';await alternatives.selectOption(hang);
      await page.locator('dialog[open]').screenshot({path:path.join(out,'mandarin-english.png')});
      await page.getByRole('button',{name:'关闭对话框',exact:true}).click();
      await page.getByRole('button',{name:'设置',exact:true}).click();await page.locator('#settings-tab-appearance').click();
      await page.getByRole('button',{name:'深色',exact:true}).click();
      await page.locator('#tool-sidebar').getByRole('button',{name:'生理参数合成',exact:true}).click();
      await frame.locator('#openTextSpeech').click();
      assert.equal(await page.locator('#speech-ipa-1').inputValue(),hang);
      await page.locator('dialog[open]').screenshot({path:path.join(out,'mandarin-english-dark.png')});
      await page.locator('#speech-source').fill('你好，hello，[ʂ]。');
      
      await page.locator('#speech-ipa-3').waitFor();
      assert.deepEqual(await page.locator('.speech-word strong').allTextContents(),['你','好','hello','[ʂ]']);
      assert.equal(await page.locator('#speech-ipa-3').inputValue(),'ʂ');
      assert.deepEqual(await page.locator('.speech-row input[type=number]').evaluateAll(items=>items.map(i=>i.valueAsNumber)),[0,180,180,350]);
      const candidate=page.locator('#speech-sandhi-0'),ending=page.locator('#speech-ending-2');
      assert(!(await candidate.isChecked()));assert.equal(await ending.inputValue(),'original');
      await candidate.check();await ending.selectOption('fall');
      assert.match(await page.locator('.speech-row').first().innerText(),/3 → 5/);
      assert.match(await page.locator('.speech-row').nth(2).innerText(),/3 → 1/);
      assert.equal(await page.locator('#speech-ipa-0').inputValue(),'ni˨˩˦');
      await candidate.uncheck();await ending.selectOption('original');
      assert.match(await page.locator('.speech-row').first().innerText(),/2 → 1 → 4/);
      await candidate.check();await ending.selectOption('rise');
      await page.locator('dialog[open]').screenshot({path:path.join(out,'mixed-inline-ipa.png')});
      await page.locator('#speech-generate').click();
      await page.locator('#speech-generate').waitFor({state:'detached'});
      await frame.waitForFunction(()=>document.querySelector('#motionProgress').value>=.999&&document.querySelector('#motionHud').hidden,undefined,{timeout:75000});
      const mixed=await call('keyframes/load');
      function contourTargets(frameIndex,finalFrame,levels){
        const span=mixed.frames.slice(frameIndex,finalFrame+1).reduce((sum,f)=>sum+f.duration,0);
        const begin=mixed.frames.slice(0,frameIndex).reduce((sum,f)=>sum+f.duration,0);
        const duration=mixed.frames.reduce((sum,f)=>sum+f.duration,0);
        levels.forEach((level,j)=>{
          const t=(begin+span*(.04+.92*j/(levels.length-1)))/duration;
          const point=mixed.pitch_curve.find(p=>Math.abs(p[0]-t)<1e-6);
          assert(point&&Math.abs(point[1]-mixed.frames[frameIndex].f0*2**((level-3)/6))<.02);
        });
      }
      contourTargets(1,1,[3,5]);contourTargets(9,10,[3,5]);
      assert.deepEqual(mixed.frames.filter(f=>f.silent).map(f=>f.duration),[.18,.18,.35]);
      assert.equal(mixed.frames.at(-2).name,'ʂ');
      const clip=await call('animation/prepare',mixed);
      const packet=await call('animation/audio',{id:clip.id});
      const pcm=Buffer.from(packet.base64,'base64');
      assert.equal(packet.sample_rate,48000);assert.equal(pcm.length,packet.samples*4);
      let elapsed=0;
      const measurements=mixed.frames.map(f=>{
        const start=Math.round(elapsed*packet.sample_rate);
        elapsed+=f.duration;
        const end=Math.round(elapsed*packet.sample_rate);
        let peak=0;
        for(let i=start;i<end;i++)peak=Math.max(peak,Math.abs(pcm.readFloatLE(4*i)));
        if(f.silent)assert.equal(peak,0);
        else assert(peak>0,f.name);
        return {symbol:f.name,samples:end-start,peak};
      });
      assert.equal(Math.round(elapsed*packet.sample_rate),packet.samples);
      assert.deepEqual(errors,[]);
      await fs.writeFile(path.join(out,'text-speech.json'),JSON.stringify({samples:audio.samples,frames:after.frames.map(f=>f.name),pitch:after.pitch_curve,restored:true,mixed:{samples:packet.samples,measurements}},null,2));
      return;
    }
    assert.equal(await frame.locator('#speakerSelect').inputValue(),'JD2');
    results.spatialJaw=await jawTest('spatial');
    results.spatial=await chart();
    assert.equal(results.spatial.unique,218);assert.deepEqual(results.spatial.disabled,[]);
    await frame.locator('#presetChart [data-ipa="z"]').first().click();
    await ready('spatial');
    await model('JD2-2D');
    assert.equal((await call('meta')).geometry_method,'m10/r21');
    const nasal=frame.locator('[data-role=nasal-reference]'),lower=frame.locator('[data-part=lower_teeth]');
    assert(await nasal.isVisible());assert(await lower.isVisible());
    assert.equal(await frame.locator('[data-role=closed-nasal-port]').count(),1);
    await frame.locator('#viewport').screenshot({path:path.join(out,'sagittal-a.png')});
    results.planarJaw=await jawTest('sagittal');
    await frame.locator('#customPreset').click();
    await frame.locator('#presetChart [data-ipa="n"]').first().click();
    await frame.waitForSelector('[data-role=open-nasal-port]');await ready('sagittal');
    const port=()=>frame.evaluate(async()=>((await import('./app.js')).viewer.state.nasal.port_area));
    const area=await port();assert(Math.abs(area-.5)<1e-6);
    await frame.locator('#noseToggle').uncheck();assert(!(await nasal.isVisible()));
    await frame.locator('#teethToggle').uncheck();assert(!(await lower.isVisible()));
    assert.equal(await port(),area);
    await frame.locator('#noseToggle').check();await frame.locator('#teethToggle').check();
    await frame.locator('#viewport').screenshot({path:path.join(out,'sagittal-n.png')});
    results.nasal={open_cm2:area,teethAndNoseToggles:true};
    results.planar=await chart();assert.deepEqual(results.planar,results.spatial);
    await frame.locator('#presetChart [data-ipa="l"]').first().click();
    await ready('sagittal');
    const lateralSection=await frame.evaluate(async()=>{
      const s=(await import('./app.js')).viewer.state;
      const {areaReadout}=await import('./area-view.mjs');
      return s.airway_sections.findIndex((sec,i)=>i>s.section_count*.65 && areaReadout(s,i).midlineClosed && sec.area>.02);
    });
    assert(lateralSection>0);
    await frame.locator('#areaChart').press('Home');
    for(let i=0;i<lateralSection;i++)await frame.locator('#areaChart').press('ArrowRight');
    results.lateral=await frame.evaluate(async()=>{
      const s=(await import('./app.js')).viewer.state;
      return (await import('./area-view.mjs')).areaReadout(s);
    });
    assert(results.lateral.midlineClosed && results.lateral.geometric>.02);
    await frame.locator('#viewport').screenshot({path:path.join(out,'sagittal-l.png')});
    await frame.locator('#customPreset').click();
    await frame.locator('#presetChart [data-ipa="a"]').first().click();await ready('sagittal');
    const fixedWalls=()=>frame.evaluate(async()=>{
      const c=(await import('./app.js')).viewer.state.contours;
      return [c.upper_cover,c.upper_teeth,c.lower_teeth];
    });
    const walls=await fixedWalls(),tip=frame.locator('.sagittal-canvas [data-handle="tip"]');
    const before=await tip.getAttribute('transform');
    await tip.focus();await tip.press('ArrowDown');
    await frame.waitForFunction(before=>document.querySelector('.sagittal-canvas [data-handle="tip"]').getAttribute('transform')!==before,before);
    await ready('sagittal');assert.deepEqual(await fixedWalls(),walls);
    const circle=tip.locator('circle').nth(1),box=await circle.boundingBox();
    const initial=await tip.getAttribute('transform'),x=box.x+box.width/2,y=box.y+box.height/2;
    await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x-12,y+13,{steps:5});await page.mouse.up();
    await frame.waitForFunction(initial=>document.querySelector('.sagittal-canvas [data-handle="tip"]').getAttribute('transform')!==initial,initial);
    await ready('sagittal');assert.deepEqual(await fixedWalls(),walls);
    await frame.locator('#tab-motion').click();
    await frame.locator('#openTextSpeech').click();
    await page.locator('#speech-source').fill('[azla]');
    await page.locator('#speech-generate').click();
    await page.locator('#speech-source').waitFor({state:'hidden'});
    await frame.waitForFunction(()=>document.querySelectorAll('.pose-card').length===4);
    const sequence=await call('keyframes/load');
    assert.deepEqual(sequence.frames.map(f=>f.name),['a','z','l','a']);
    await frame.waitForFunction(()=>!document.querySelector('#playFrames').disabled);
    const clip=await call('animation/prepare',sequence);
    const audio=await call('animation/audio',{id:clip.id});
    assert.equal(audio.samples,Math.round(clip.duration*48000));
    const pcm=Buffer.from(audio.base64,'base64');assert(pcm.some(v=>v));
    results.sequence={samples:audio.samples,duration:clip.duration,pictures:clip.count};
    const picture=await call('animation/picture',{id:clip.id,index:clip.count-1});assert(picture.state.airway_sections.length && picture.state.meshes.length);
    await frame.evaluate(()=>{
      window.motionSamples=[];window.filmPositions=[];window.filmFrameCount=0;
      const progress=document.querySelector('#motionProgress');
      new MutationObserver(()=>window.motionSamples.push(Number(progress.value))).observe(progress,{attributes:true,attributeFilter:['value']});
      const sample=()=>{
        const film=document.querySelector('.motion-film>div');
        if(film){
          window.filmFrameCount=Number(film.parentElement.dataset.frames);
          const matrix=new DOMMatrixReadOnly(getComputedStyle(film).transform);
          window.filmPositions.push(Math.round(-matrix.m41/film.clientWidth)+Number(film.parentElement.dataset.columns)*Math.round(-matrix.m42/film.clientHeight));
        }
        if(progress.value<1)requestAnimationFrame(sample);
      };
      requestAnimationFrame(sample);
    });
    await frame.locator('#playFrames').click();
    await frame.waitForFunction(()=>document.querySelector('#motionProgress').value>=.999 && document.querySelector('#motionHud').hidden,undefined,{timeout:60000});
    const sampled=await frame.evaluate(()=>window.motionSamples);
    assert(new Set(sampled.filter(v=>v>0&&v<1)).size>=2,'audio-synchronized intermediate poses');
    results.playbackProgress=sampled;results.film=await frame.evaluate(()=>({count:window.filmFrameCount,presented:[...new Set(window.filmPositions)],released:!document.querySelector('.motion-film')}));
    assert.equal(results.film.count,clip.count);assert(results.film.presented.length>=4);assert(results.film.released);
    const doc=await call('document/create',sequence);assert.equal(doc.geometry_method,'m10/r21');
    await frame.locator('#exportVideo').click();assert.deepEqual(await frame.locator('#videoViews option').evaluateAll(options=>options.map(o=>o.value)),['current']);
    const download=Promise.race([
      page.waitForEvent('download',{timeout:120000}),
      frame.locator('#videoStatus').filter({hasText:'导出失败'}).waitFor({timeout:125000})
        .then(async()=>{throw Error(await frame.locator('#videoStatus').innerText());})
    ]);
    await frame.locator('#videoStart').click();
    const file=path.join(scratch,'planar.mp4');await(await download).saveAs(file);
    const bytes=await fs.readFile(file);assert.equal(bytes.toString('ascii',4,8),'ftyp');results.mp4_bytes=bytes.length;
    if(process.env.PTB_M10_REVIEW_MP4)await fs.writeFile(process.env.PTB_M10_REVIEW_MP4,bytes);
    await frame.locator('#videoClose').click();
    results.webglContexts=await frame.evaluate(()=>window.vocalWebGL);assert.equal(results.webglContexts,0);
    await model('JD2');assert.equal((await call('keyframes/load')).frames.length,0);
    await model('JD2-2D');assert.deepEqual((await call('keyframes/load')).frames,sequence.frames);
    await model('W02-2D');assert.equal((await call('meta')).speaker,'W02-2D');assert.equal((await call('keyframes/load')).frames.length,0);
    await model('W02');results.femaleDisabled=(await chart()).disabled.length;assert.equal(results.femaleDisabled,0);
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'planar.json'),JSON.stringify({results,errors},null,2));
    console.log(JSON.stringify(results));
  } catch(error) {
    await page.screenshot({path:path.join(out,'planar-failure.png')});
    await fs.writeFile(path.join(out,'failure.json'),JSON.stringify({results,errors,message:String(error),
      body:frame?await frame.locator('body').innerText():null},null,2));
    throw error;
  } finally {await ctx.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
