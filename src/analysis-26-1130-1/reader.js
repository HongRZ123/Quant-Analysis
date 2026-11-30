'use strict';
const $=id=>document.getElementById(id);
const escapeText=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(v,n=3)=>v===null||v===undefined||!Number.isFinite(Number(v))?'缺测':Number(v).toLocaleString('zh-CN',{maximumFractionDigits:n});
const pct=v=>v==null?'缺测':fmt(100*v,2)+'%';
const stageNames=Object.keys(DEFS);
const cache=new Map(),waiting=new Map();
let version=0,active=null,pin=null,group=null,position=0,selection=[],lastAsked=null;
const colors=['#075caa','#08765d','#70429a'];
const usable=v=>typeof v==='number'&&Number.isFinite(v);
function options(list,el){el.replaceChildren(...list.map(([v,t])=>new Option(t,v)));}
function colrec(cols,i){return Object.fromEntries(Object.entries(cols).map(([k,v])=>[k,v[i]]));}
function table(head,rows){return '<div class="scroll"><table><thead><tr>'+head.map(v=>'<th>'+escapeText(v)+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(row=>'<tr>'+row.map(v=>'<td>'+escapeText(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';}
async function unzip(b64) {
    const bytes=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return JSON.parse(await new Response(stream).text());
}
function loadSeries(key) {
    if(cache.has(key))return Promise.resolve(cache.get(key));
    if(waiting.has(key))return waiting.get(key).promise;
    let yes,no;const promise=new Promise((a,b)=>{yes=a;no=b;});
    waiting.set(key,{promise,yes,no});
    const script=document.createElement('script');
    script.setAttribute('src','assets/'+key+'.js');script.async=true;
    script.onload=()=>script.remove();
    script.onerror=()=>{script.remove();waiting.delete(key);no(new Error('数据文件读取失败'));};
    document.head.append(script);return promise;
}
window.receiveSeries=async(key,b64)=>{
    const p=waiting.get(key);if(!p)return;
    try{const z=await unzip(b64);cache.set(key,z);p.yes(z);}catch(err){p.no(err);}
    finally{waiting.delete(key);}
};
function syncGroups(){
    const term=$('sectorQuery').value.trim().toLowerCase(), scope=$('level').value;
    const choices=CAT.filter(g=>(!scope||String(g[2])===scope)&&(!term||g.slice(1,5).join(' ').toLowerCase().includes(term)));
    const old=$('sector').value;
    options(choices.map(g=>[g[0],g[4]+' · '+g[1]+' · '+g[3]+'（'+g[5]+'段）']),$('sector'));
    if(choices.some(g=>g[0]===old))$('sector').value=old;
    $('open').disabled=!choices.length;
    $('groupCount').textContent='找到 '+choices.length+' 条指数序列';
}
function fillCases(target) {
    const f=$('caseQuery').value.trim().toLowerCase(), typ=$('kind').value, flag=$('flag').value;
    const cc=group.cases;
    selection=cc.candidate_id.map((id,i)=>i).filter(i=>(!typ||cc.frequency_group[i]===typ)&&(!flag||cc[flag][i]===1)&&(!f||(cc.candidate_id[i]+' '+cc.start_date[i]+' '+cc.end_date[i]+' '+cc.path_label[i]).toLowerCase().includes(f)));
    options(selection.map(i=>[i,cc.start_date[i]+' → '+cc.end_date[i]+' · '+cc.frequency_group[i]+' · '+pct(cc.total_return[i])]),$('candidate'));
    if(selection.includes(target))$('candidate').value=String(target);
    $('matchCount').textContent='找到 '+selection.length+' 段';
    return selection.length?Number($('candidate').value):null;
}
function address(id){return '#case='+encodeURIComponent(id);}
function goCase(id){
    if(location.hash===address(id)){route();return;}
    location.hash=address(id);
}
function filtered(){
    if(!group)return;
    const chosen=fillCases(active?.i);
    if(chosen==null){active=null;$('detail').hidden=true;$('status').textContent='当前筛选下没有行情。';return;}
    goCase(group.cases.candidate_id[chosen]);
}
async function open(key,id,fromGroup=false){
    const ticket=++version;lastAsked=[key,id,fromGroup];$('retry').hidden=true;
    $('status').textContent='正在读取所选指数的行情和逐日数据…';$('detail').hidden=true;
    try{
        const z=await loadSeries(key);
        if(ticket!==version)return;
        group=z;const entry=CAT.find(g=>g[0]===key);$('caseControls').hidden=false;
        if($('sector').value!==key){$('sectorQuery').value='';$('level').value='';syncGroups();$('sector').value=key;}
        let i=id?z.cases.candidate_id.indexOf(id):-1;
        if(id&&i<0)throw new Error('未找到该行情编号');
        if(!id&&!fromGroup)i=0;
        if(id&&(!selection.includes(i)||active?.key!==key||$('flag').value&&z.cases[$('flag').value][i]!==1)){
            $('caseQuery').value='';$('kind').value='';$('flag').value='';
        }
        if(fromGroup){$('caseQuery').value='';$('kind').value='';$('flag').value='';}
        let idx=fillCases(i);
        if(id&&idx!==i){$('caseQuery').value='';$('kind').value='';$('flag').value='';idx=fillCases(i);}
        if(idx==null){$('status').textContent='当前筛选下没有行情。';return;}
        if(!id){goCase(z.cases.candidate_id[idx]);return;}
        active={key,i:idx,c:colrec(z.cases,idx),d:z.days,z,entry};
        position=active.c.end; $('status').textContent=entry[4]+' · '+entry[1]+' · '+entry[3]+'，逐日数据已载入。';
        $('detail').hidden=false;show();
    }catch(err){if(ticket!==version)return;$('status').textContent='未能打开图册。'+err.message+'。';$('retry').hidden=false;}
}
function route(){
    if(!location.hash.startsWith('#case='))return;
    const id=decodeURIComponent(location.hash.slice(6));
    const g=CAT.find(r=>id.startsWith(r[1]+'-L'+r[2]+'-'+r[3]+'-'));
    if(!g){$('status').textContent='行情编号未收录。';return;}
    open(g[0],id);
}
function panels(){
    const d=active.d,c=active.c;
    const start=c.start;
    const relative=k=>d[k].map(v=>usable(v)&&d[k][start]>0?100*v/d[k][start]:null);
    const gap=d.eps.map((v,i)=>v>.1&&d.eps[start]>.1&&d.price[i]>0?Math.log(d.price[i]/d.price[start])-Math.log(v/d.eps[start]):null);
    const rate=k=>d[k].map(v=>usable(v)?v*100:null);
    const curve=(name,values)=>({name,values});
    const data=(key,title)=>curve(title,d[key]);
    switch($('view').value){
    case 'operating':return [['营收、归母净利同比（%）',[curve('营收同比',rate('revenue_yoy')),curve('归母净利对称增长',rate('profit_yoy'))]],['经营现金净流量、资本开支 / 总资产（%）',[curve('经营现金',rate('cash_assets')),curve('资本开支',rate('capex_assets'))]]];
    case 'trade':return [['上涨与涨跌停成员占比（%）',[curve('上涨',rate('up')),curve('收盘涨停',rate('board')),curve('收盘跌停',rate('downboard'))]],['最近五日多板成员占比（%）',[curve('至少两板',rate('multi5'))]],['最高连续涨停天数',[data('max_streak','连板高度')]],['指数成交额 / 此前60日中位数（倍）',[data('amount_x','成交强度')]]];
    case 'expect':return [['本年EPS最新预测（元/股）',[data('forecast','券商预测')]],['同机构同目标年净利预测修正（对称变化，%）',[curve('预测修正',rate('revision'))]],['事后兑现差额（元/股）',[data('error','券商EPS预测减首次年报')]],['公司业绩预告中点与首次归母净利的事后对称误差（%）',[curve('公司预告',rate('guidance_error'))]]];
    default:return [['行业价格与同期大盘（行情起点＝100）',[curve('指数',relative('price')),curve('申万 A 指',relative('market'))]],['成员基本每股收益（元/股）',[data('eps','近四季近似'),data('annual_eps','最近年报'),data('eps_strict','严格入库时间')]],['价格与EPS的累计对数变动差',[curve('价格对数涨幅减EPS对数涨幅',gap)]]];
    }
}
function draw(canvas,series,c,pos){
    const box=canvas.getBoundingClientRect(), w=Math.max(100,Math.round(box.width)),h=Math.round(box.height)||195;
    const ratio=window.devicePixelRatio||1;canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);
    const l=54,r=w-8,t=14,b=h-24;const X=i=>l+(i-c.left)*(r-l)/Math.max(1,c.right-c.left);
    let lo=Infinity,hi=-Infinity;
    series.forEach(s=>{for(let i=c.left;i<=c.right;i++){const v=s.values[i];if(usable(v)){lo=Math.min(lo,v);hi=Math.max(hi,v);}}});
    ctx.font='12px system-ui,sans-serif';ctx.fillStyle='#575a62';
    if(!Number.isFinite(lo)){ctx.fillText('当前窗口缺少该指标的有效观测',l,t+35);return;}
    const pad=hi===lo?(Math.abs(hi)*.05||.05):(hi-lo)*.07;lo-=pad;hi+=pad;
    const Y=v=>b-(v-lo)/(hi-lo)*(b-t);
    ctx.fillStyle='#e6edf4';ctx.fillRect(X(c.start),t,Math.max(1,X(c.end)-X(c.start)),b-t);
    for(let j=0;j<4;j++){const v=lo+(hi-lo)*j/3,y=Y(v);ctx.strokeStyle='#d4d7d7';ctx.beginPath();ctx.moveTo(l,y);ctx.lineTo(r,y);ctx.stroke();
        ctx.fillStyle='#495158';ctx.textAlign='right';ctx.fillText(fmt(v,2),l-5,y+4);}
    [c.start,c.end].forEach(i=>{ctx.setLineDash([3,3]);ctx.strokeStyle='#96a4b1';ctx.beginPath();ctx.moveTo(X(i),t);ctx.lineTo(X(i),b);ctx.stroke();ctx.setLineDash([]);});
    series.forEach((s,j)=>{ctx.strokeStyle=colors[j];ctx.lineWidth=j?1.65:2.1;ctx.setLineDash(j===2?[5,3]:[]);ctx.beginPath();let pen=false;
        for(let i=c.left;i<=c.right;i++){const v=s.values[i];if(!usable(v)){pen=false;continue;}if(!pen){ctx.moveTo(X(i),Y(v));pen=true;}else ctx.lineTo(X(i),Y(v));}ctx.stroke();ctx.setLineDash([]);});
    ctx.lineWidth=1;ctx.strokeStyle='#333c47';ctx.beginPath();ctx.moveTo(X(pos),t);ctx.lineTo(X(pos),b);ctx.stroke();
    const days=active.d.date;ctx.fillStyle='#4e555b';ctx.textAlign='left';ctx.fillText(days[c.left],l,b+18);ctx.textAlign='right';ctx.fillText(days[c.right],r,b+18);
}
let currentPlots=[];
function updateDay(){
    if(!active)return;
    $('day').value=position;$('dayText').textContent=active.d.date[position];
    $('dayRead').textContent='成员 '+fmt(active.d.members[position],0)+' 家，EPS有效 '+fmt(active.d.n_eps[position],0)+' 家，预测有效 '+fmt(active.d.n_forecast[position],0)+' 家，事后EPS配对 '+fmt(active.d.n_error[position],0)+' 家。';
    currentPlots.forEach(({canvas,series,read})=>{draw(canvas,series,active.c,position);read.textContent=series.map(s=>s.name+' '+fmt(s.values[position],4)).join('　·　');});
}
function renderPlots(){
    if(!active)return;
    $('plots').replaceChildren();currentPlots=[];
    panels().forEach(([label,series])=>{
        const fig=document.createElement('figure');fig.className='figure';
        const title=document.createElement('h4');title.textContent=label;fig.append(title);
        const leg=document.createElement('div');leg.className='legend';leg.innerHTML=series.map((s,j)=>'<span><b style="background:'+colors[j]+'"></b>'+escapeText(s.name)+'</span>').join('');fig.append(leg);
        const canvas=document.createElement('canvas');canvas.className='plot';canvas.setAttribute('aria-label',label);fig.append(canvas);
        const read=document.createElement('p');fig.append(read);$('plots').append(fig);
        canvas.addEventListener('pointerdown',ev=>{const box=canvas.getBoundingClientRect();let f=(ev.clientX-box.left-54)/(box.width-62);f=Math.max(0,Math.min(1,f));position=Math.round(active.c.left+f*(active.c.right-active.c.left));updateDay();});
        currentPlots.push({canvas,series,read});
    });updateDay();
}
function comparison(){
    $('pinned').textContent=pin?'已固定 '+pin.name+' '+pin.c.start_date+' 至 '+pin.c.end_date+'。':'';
    $('unpin').disabled=!pin;
    if(!pin||!active){$('comparison').replaceChildren();return;}
    const a=pin.c,b=active.c;
    const fields=[['上涨段收益','total_return',pct],['同期相对收益','relative_return',pct],['EPS端点变化（元）','eps_change',fmt],['固定成员EPS变化（元）','fixed_eps_change',fmt],['终点后63日收益','post63_return',pct],['段后五日最差收益','worst5',pct],['终点预测减实际EPS（元）','error_end',fmt],['终点最近多板占比','multi5_end',pct],['终点后126日EPS变化（元）','post126_eps',fmt]];
    $('comparison').innerHTML=table(['指标',pin.name+' '+a.start_date,active.entry[4]+' '+b.start_date],fields.map(([n,k,fun])=>[n,fun(a[k]),fun(b[k])]));
}
function show(){
    const {c,z,entry,i}=active; $('caseTitle').textContent=entry[4]+'　'+c.start_date+' — '+c.end_date;$('caseId').textContent=c.candidate_id;
    $('caseDesc').textContent=c.frequency_group+'，'+c.duration+' 个交易日，涨幅 '+pct(c.total_return)+'，相对申万 A 指 '+pct(c.relative_return)+'。可观察段前 '+c.before_days+' 日、段后 '+c.after_days+' 日。';
    $('day').min=c.left;$('day').max=c.right;$('day').value=c.end;
    const pairs=[['段前63日价格变化',pct(c.pre63_return)],['EPS起点 → 终点（元/股）',fmt(c.eps_start)+' → '+fmt(c.eps_end)],['固定两端成员的EPS差（元/股）',fmt(c.fixed_eps_change)+'；'+fmt(c.fixed_eps_n,0)+' 家'],['段内首次财报披露成员日',fmt(c.filing_member_days,0)],['端点价盈对数变动差',fmt(c.gap_log)],['段后21 / 63 / 126 / 252日收益',[21,63,126,252].map(h=>pct(c['post'+h+'_return'])).join(' / ')],['3%回撤后收复次数',fmt(c.tests_3,0)],['段后最差五日收益及窗口末日',pct(c.worst5)+'　'+(c.worst5_date||'缺测')],['126日低点 / 后续波动收缩日',(c.trough_date||'缺测')+' / '+(c.stable_date||'未观测到')],['价格 / EPS 首次向上越阈日期',(c.price_rise_date||'—')+' / '+(c.eps_rise_date||'—')],['价格 / EPS 首次向下越阈日期',(c.price_drop_date||'—')+' / '+(c.eps_drop_date||'—')],['扩窗价格最高日 / EPS最高值首次至末次',(c.price_peak||'—')+' / '+(c.eps_peak_first||'—')+' 至 '+(c.eps_peak_last||'—')],['前项可比下级指数 / 上涨占比',fmt(c.child_count,0)+' / '+pct(c.child_up_share)],['前项中信旁证的前五正贡献份额 / 领涨变更率',pct(c.top5_positive_contribution_share)+' / '+pct(c.daily_leader_change_share)]];
    $('caseValues').innerHTML=table(['观测','数值或日期'],pairs);
    $('caseFlags').innerHTML=table(['原图','数值观测','本段'],stageNames.map(k=>[k,DEFS[k],c[k]===1?'出现':c[k]===0?'未出现':'不可判断']));
    const tr=z.triggers;const inds=tr.candidate_id.map((v,j)=>v===i?j:-1).filter(v=>v>=0);
    $('triggers').innerHTML=table(['前项识别方法','首次越线','确认时间','状态'],inds.map(j=>[tr.method[j],tr.first_cross_date[j]||'—',tr.confirmation_date[j]||'—',tr.confirmation_status[j]]));
    const edges=z.relations.filter(r=>r[0]===i||r[1]===i);
    const relNames={contains:'包含',overlap:'重叠',overlaps:'重叠',near_duplicate:'近重复',crosses:'交叠'};
    $('rel').replaceChildren();
    const parent=c.parent_candidate_id&&c.parent_candidate_id!==c.candidate_id?[c.parent_candidate_id]:[];
    const items=parent.map(id=>[id,'父区间']).concat(edges.map(r=>[z.cases.candidate_id[r[0]===i?r[1]:r[0]],(relNames[r[2]]||r[2])+' · 交集 '+r[3]+'日']));
    if(items.length){const sl=document.createElement('select');sl.setAttribute('aria-label','相关行情');options(items.map(([id,title])=>[id,title+' · '+id.slice(-17)]),sl);const btn=document.createElement('button');btn.textContent='打开相关行情';btn.onclick=()=>goCase(sl.value);$('rel').append(sl,btn);}else $('rel').textContent='前项目录未列出与本段交叠的其他候选。';
    const found=FACTS.filter(f=>z.facts.includes(f.id)&&f.published>=c.window_start&&f.published<=c.window_end);
    $('localFacts').innerHTML=found.length?found.map(f=>'<p><strong>'+escapeText(f.published+' '+f.issuer)+'</strong>　'+escapeText(f.fact)+' <a href="'+escapeText(f.url)+'">原始文件</a></p>').join(''):'该观察窗口没有匹配到本研究已核对的历史文件。';
    renderPlots();comparison();
}
function csv(){
    if(!active)return;const d=active.d,c=active.c,keys=Object.keys(d);
    const rows=[keys.join(',')];for(let i=c.left;i<=c.right;i++)rows.push(keys.map(k=>d[k][i]??'').join(','));
    const blob=new Blob(['\ufeff'+rows.join('\r\n')],{type:'text/csv;charset=utf-8'});const a=document.createElement('a');
    a.href=URL.createObjectURL(blob);a.download=c.candidate_id+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2500);
}
$('sectorQuery').oninput=syncGroups;$('level').onchange=syncGroups;$('open').onclick=()=>{if($('sector').value)open($('sector').value,null,true);};$('retry').onclick=()=>{if(lastAsked)open(...lastAsked);};
$('caseQuery').oninput=filtered;$('kind').onchange=filtered;$('flag').onchange=filtered;
$('candidate').onchange=()=>goCase(group.cases.candidate_id[Number($('candidate').value)]);
$('view').onchange=renderPlots;$('day').oninput=()=>{position=Number($('day').value);updateDay();};
$('pin').onclick=()=>{if(active)pin={c:active.c,name:active.entry[4]};comparison();};
$('unpin').onclick=()=>{pin=null;comparison();};$('csv').onclick=csv;
let repaintTimer;window.addEventListener('resize',()=>{clearTimeout(repaintTimer);repaintTimer=setTimeout(updateDay,100);});
window.addEventListener('hashchange',()=>{if(location.hash.startsWith('#case=')){$('atlas').scrollIntoView();route();}});
syncGroups();route();

