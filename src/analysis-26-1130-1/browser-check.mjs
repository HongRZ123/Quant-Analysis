import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createServer} from 'node:http';
import {readFile,writeFile,mkdir,stat} from 'node:fs/promises';
import path from 'node:path';

const arg=(name,otherwise)=>{const i=process.argv.indexOf('--'+name);return i<0?otherwise:process.argv[i+1];};
const root=path.resolve(arg('root','.')), out=path.resolve(arg('out','private/browser'));
const url=arg('article',null),webRoot=arg('reference',null);
await mkdir(out,{recursive:true});
const nap=ms=>new Promise(r=>setTimeout(r,ms));
async function wait(fn,seconds=22){let last;const until=Date.now()+seconds*1000;while(Date.now()<until){try{const v=await fn();if(v)return v;}catch(e){last=e;}await nap(90);}throw last||new Error('Browser assertion timed out');}
let server, origin, broken='', slow='', requests=[],externalReport='';
if(!url){
    server=createServer(async(req,res)=>{
        try {
            const name=decodeURIComponent(new URL(req.url,'http://127.0.0.1').pathname);
            if(broken&&name.endsWith('/'+broken)){broken='';res.writeHead(503);res.end();return;}
            if(slow&&name.endsWith('/'+slow))await nap(550);
            const inSite=name.startsWith('/site/');
            const ref=webRoot&&(inSite||name.startsWith('/_astro/')||req.headers.referer?.startsWith(origin+'/site/'));
            const base=ref?path.resolve(webRoot):root;
            let file=path.resolve(base,'.'+(inSite?name.slice(5):name));
            assert(file===base||file.startsWith(base+path.sep));
            if((await stat(file)).isDirectory())file=path.join(file,'index.html');
            const ext=path.extname(file),types={'.html':'text/html; charset=utf-8','.js':'text/javascript','.css':'text/css','.svg':'image/svg+xml','.png':'image/png','.json':'application/json','.csv':'text/csv; charset=utf-8'};
            res.writeHead(200,{'Content-Type':types[ext]||'application/octet-stream','Cache-Control':'no-store'});res.end(await readFile(file));
        }catch{res.writeHead(404);res.end();}
    });
    await new Promise(r=>server.listen(0,'127.0.0.1',r));origin='http://127.0.0.1:'+server.address().port;
}
const chrome=arg('chrome',path.join(process.env.ProgramFiles||'','Google/Chrome/Application/chrome.exe'));
const profile=path.join(out,'profile-'+Date.now());
const proc=spawn(chrome,['--headless=new','--disable-background-networking','--disable-sync','--no-first-run','--disable-gpu',
    '--remote-debugging-port=0','--user-data-dir='+profile,'--window-size=1440,1024','about:blank'],{windowsHide:true,stdio:'ignore'});
let ws;const errs=[],bad=[],receipt={};const pending=new Map();let seq=0;
try{
    const port=await wait(async()=>(await readFile(path.join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0]);
    const list=async()=>await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
    async function attach(tab){
        if(ws)ws.close();
        ws=new WebSocket(tab.webSocketDebuggerUrl);await new Promise((ok,no)=>{ws.onopen=ok;ws.onerror=no;});
        ws.onmessage=msg=>{const v=JSON.parse(msg.data);if(v.id&&pending.has(v.id)){const [ok,no]=pending.get(v.id);pending.delete(v.id);if(v.error)no(new Error(v.error.message));else ok(v.result);}
            if(v.method==='Runtime.exceptionThrown')errs.push(v.params.exceptionDetails.exception?.description||v.params.exceptionDetails.text);
            if(v.method==='Network.requestWillBeSent')requests.push(v.params.request.url);
            if(v.method==='Network.responseReceived'&&v.params.response.status>=400)bad.push([v.params.response.url,v.params.response.status]);
        };
        await cmd('Page.enable');await cmd('Runtime.enable');await cmd('Network.enable');await cmd('Network.setCacheDisabled',{cacheDisabled:true});
    }
    function cmd(method,params={}){return new Promise((ok,no)=>{const id=++seq;pending.set(id,[ok,no]);ws.send(JSON.stringify({id,method,params}));});}
    async function ev(expression){const r=await cmd('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result.value;}
    const ready=()=>wait(()=>ev("document.getElementById('sector')?.options.length===567"));
    async function shot(name){const s=await cmd('Page.captureScreenshot',{format:'png'});await writeFile(path.join(out,name+'.png'),Buffer.from(s.data,'base64'));}
    async function viewport(w,h,mobile=false){await cmd('Emulation.setDeviceMetricsOverride',{width:w,height:h,deviceScaleFactor:1,mobile});}
    await attach((await list()).find(x=>x.type==='page'));await viewport(1440,1024);
    if(webRoot&&!url){
        const ref=arg('reference-page','/');
        await cmd('Page.navigate',{url:origin+'/site'+ref});await wait(()=>ev("document.readyState==='complete' && !!document.querySelector('h1')"));
        receipt.reference=await ev("({title:document.querySelector('h1').innerText,font:getComputedStyle(document.body).fontFamily,h1:getComputedStyle(document.querySelector('h1')).fontSize,styleRules:[...document.styleSheets].reduce((n,s)=>{try{return n+s.cssRules.length}catch{return n}},0)})");
        assert(receipt.reference.styleRules>20);await shot('site-reference');
    }
    requests=[];
    if(url){
        await cmd('Page.navigate',{url});
        const expr="Array.from(document.querySelectorAll('a[href]')).find(a=>a.href.includes('/media/reports/')&&a.href.includes('Report.html'))";
        externalReport=await wait(()=>ev('('+expr+')?.href'),45);
        await ev('('+expr+').click()');
        const dest=await wait(async()=>(await list()).find(t=>t.url.startsWith(externalReport.split('#')[0])),45);
        await attach(dest);receipt.article=url;receipt.report=externalReport;
    } else await cmd('Page.navigate',{url:origin+'/Report.html'});
    await ready();
    const chunks=()=>requests.filter(u=>/\/assets\/s\d{3}\.js(?:\?|$)/.test(u));
    assert.equal(chunks().length,0);
    assert(await ev("performance.getEntriesByType('resource').every(r=>!r.name.match(/\\/assets\\/s\\d{3}\\.js/))"));
    receipt.no_initial_shards=true;
    await shot('overview-desktop');
    const choices=await ev("Array.from(document.querySelectorAll('.samples a')).map(a=>a.hash.slice(6))");
    const get=()=>ev("document.getElementById('caseId').textContent");
    const onCase=id=>wait(async()=>await get()===id&&await ev("document.getElementById('detail').hidden===false && document.querySelectorAll('#plots canvas').length>=2"),45);
    const click=async id=>{await ev("document.querySelector('.samples a[href=\"#case="+id+"\"]').click()");await onCase(id);};
    await click(choices[0]);assert.equal(chunks().length,1);receipt.first_case=choices[0];
    const stroke=await ev("Array.from(document.querySelectorAll('canvas.plot')).slice(0,2).map(c=>{const a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let n=0;for(let i=0;i<a.length;i+=4)if(a[i]<40&&a[i+1]>60&&a[i+2]>110&&a[i+3]>100)n++;return n})");
    assert(stroke.every(n=>n>5));receipt.colored_plot_pixels=stroke;
    const downloads=path.join(profile,'report-downloads');await mkdir(downloads,{recursive:true});
    await cmd('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:downloads});
    const expected=await ev("({count:active.c.right-active.c.left+1,first:active.c.window_start,last:active.c.window_end})");
    await ev("document.getElementById('csv').click()");
    const csv=await wait(()=>readFile(path.join(downloads,choices[0]+'.csv'),'utf8'));
    const lines=csv.trim().split(/\r?\n/),dateCol=lines[0].replace(/^\uFEFF/,'').split(',').indexOf('date');
    assert(dateCol>=0);assert.equal(lines.length-1,expected.count);
    assert.equal(lines[1].split(',')[dateCol],expected.first);assert.equal(lines.at(-1).split(',')[dateCol],expected.last);
    receipt.exported_case_days=expected.count;
    await ev("document.getElementById('plots').scrollIntoView()");await shot('curves-desktop');
    await ev("document.getElementById('pin').click()");await click(choices[1]);assert.equal(chunks().length,2);
    assert(await ev("document.querySelectorAll('#comparison tbody tr').length>5"));receipt.cross_industry_compare=true;
    for(const val of ['operating','trade','expect','curves']){
        await ev("document.getElementById('view').value='"+val+"';document.getElementById('view').dispatchEvent(new Event('change'))");
        assert(await ev("document.querySelector('canvas.plot').width>100"));
    }
    await ev("document.getElementById('day').value=document.getElementById('day').min;document.getElementById('day').dispatchEvent(new Event('input'))");
    await ev("history.back()");await onCase(choices[0]);assert.equal(chunks().length,2);
    await cmd('Page.reload',{ignoreCache:true});await ready();await onCase(choices[0]);receipt.deep_link_reload=true;
    const before=chunks().length;
    await ev("const sel=document.getElementById('candidate');const ix=sel.selectedIndex===0?1:0;sel.selectedIndex=ix;sel.dispatchEvent(new Event('change'))");
    await wait(async()=>await get()!==choices[0]);assert.equal(chunks().length,before);receipt.within_series_cached=true;
    await viewport(390,844,true);
    await ev("document.getElementById('atlas').scrollIntoView()");await nap(180);
    const widths=await ev("[document.documentElement.scrollWidth,innerWidth]");assert(widths[0]<=widths[1]+1);receipt.mobile_width=widths;
    await shot('atlas-mobile');await ev("document.getElementById('plots').scrollIntoView()");await shot('curves-mobile');
    await ev("document.getElementById('caseQuery').value='does-not-exist';document.getElementById('caseQuery').dispatchEvent(new Event('input'))");
    assert(await ev("document.getElementById('detail').hidden"));
    await ev("document.getElementById('caseQuery').value='';document.getElementById('caseQuery').dispatchEvent(new Event('input'))");
    await wait(()=>ev("!document.getElementById('detail').hidden"));
    if(!url){
        const keys=await ev("CAT.filter(g=>g[2]===1).slice(8,12).map(x=>x[0])");
        slow=keys[0]+'.js';
        await ev("open('"+keys[0]+"',null,true)");
        // A fresh key for the actual interrupted request below.
        slow=keys[1]+'.js';
        await ev("void open('"+keys[1]+"',null,true);true");
        assert(await ev("document.getElementById('status').textContent.includes('正在读取')"));
        await ev("void open('"+keys[2]+"',null,true);true");
        await wait(()=>ev("active?.key==='"+keys[2]+"'"));await nap(750);
        assert(await ev("active.key==='"+keys[2]+"'"));receipt.rapid_switch=true;
        broken=keys[3]+'.js';await ev("void open('"+keys[3]+"',null,true);true");
        await wait(()=>ev("!document.getElementById('retry').hidden"));
        await ev("document.getElementById('retry').click()");await wait(()=>ev("active?.key==='"+keys[3]+"'"));receipt.failed_load_retry=true;
    }
    assert.deepEqual(errs,[]);const failed=bad.filter(([u,status])=>u.includes('/assets/s')&&status!==503);assert.deepEqual(failed,[]);
    receipt.page_errors=errs;receipt.case_requests=chunks().length;
    await writeFile(path.join(out,'acceptance.json'),JSON.stringify(receipt,null,2));console.log(JSON.stringify(receipt));
}finally{try{ws?.close();}catch{}proc.kill();server?.close();}

