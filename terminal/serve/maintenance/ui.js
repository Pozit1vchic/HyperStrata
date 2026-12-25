'use strict';
// This page runs on a separate loopback port. Its bearer stays in the fragment
// and memory, never in the query, storage, text, logs or a return URL.
(() => {
 const $=id=>document.getElementById(id),token=location.hash.slice(1);
 const phases=['hardware','model','baseline','analysis','search','screen','confirmation','ready','selection'];
 const lang={
 en:{language:'Language',motion:'Motion',local:'Local maintenance',intro:'The inference server yields its GPU during measurement. This page observes the tuner; opening it never starts a benchmark.',stage:'Current phase',observed:'Observed phases',measured:'Measurements',waiting:'Waiting for the local tuner.',unmeasured:'No measurements reported yet.',cancel:'Cancel measurement',back:'Return to Console →',online:'Local monitor connected',offline:'Monitor unavailable. Waiting to reconnect.',denied:'Access denied. Open the monitoring link from your Console.',confirm:'Cancel this measurement? Partial evidence will not be promoted.',requested:'Cancellation requested.',error:'The command was not accepted.',elapsed:'Elapsed',runs:'Measured cases',baseline:'Baseline measurement',hardware:'Hardware detection',model:'Model inspection',analysis:'Bottleneck analysis',search:'Strategy design',screen:'Candidate screening',confirmation:'Independent confirmation',ready:'Results ready','no-strategy':'No validated strategy',stopped:'Stopped',interrupted:'Interrupted',done:'Finished',pending:'Preparing handoff',native_load:'Native load',reconnect:'Waiting for the inference server',tps:'tok/s','Measuring on this machine':'Measuring on this machine','Measurement finished':'Measurement finished','Measurement cancelled':'Measurement cancelled','Measurement failed or was blocked':'Measurement failed or was blocked'},
 ru:{language:'Язык',motion:'Анимация',local:'Локальное обслуживание',intro:'При замере движок освобождает GPU. Эта страница показывает ход подбора. Её открытие само по себе не запускает бенчмарк.',stage:'Текущий этап',observed:'Наблюдавшиеся этапы',measured:'Измерения',waiting:'Ожидание данных локального тюнера.',unmeasured:'Измерения пока не получены.',cancel:'Отменить замер',back:'Вернуться в Console →',online:'Связь с монитором установлена',offline:'Монитор временно недоступен. Переподключение.',denied:'Нет доступа. Открой ссылку на мониторинг из Console.',confirm:'Остановить замер? Неполные результаты не станут рекомендуемой стратегией.',requested:'Отмена запрошена.',error:'Команда не принята.',elapsed:'Прошло',runs:'Измерено вариантов',baseline:'Базовый замер',hardware:'Обнаружение оборудования',model:'Анализ модели',analysis:'Поиск узких мест',search:'Подготовка стратегий',screen:'Измерение вариантов',confirmation:'Независимое подтверждение',ready:'Результаты готовы','no-strategy':'Нет подтверждённых стратегий',stopped:'Остановлено',interrupted:'Прервано',done:'Завершено',pending:'Подготовка',native_load:'Загрузка движка',reconnect:'Ожидание восстановления сервера',tps:'ток/с','Measuring on this machine':'Идут локальные замеры','Measurement finished':'Замер завершён','Measurement cancelled':'Замер отменён','Measurement failed or was blocked':'Замер не завершён'}};
 Object.assign(lang.en,{heading:'Auto-Tune',observed:'Calibration phases',scope:'Only actual measurements from this run. Alternatives require independent confirmation.',strategy:'Strategy',gain:'Gain · Decode / Prefill',status:'Status',footer:'Local measurement monitor',selection:'Configuration selection',decode:'Baseline decode',prefill:'Baseline prefill',ttft:'Baseline TTFT',validated:'Validated alternatives',cases:'Candidate records',ready:'Results comparison','Waiting for the API to stop':'Waiting for the API to stop',screened:'Screened',confirming:'Confirming',confirmed:'Confirmed',planned:'Planned',rejected:'Rejected'});
 Object.assign(lang.ru,{heading:'Автоподбор',observed:'Этапы автоподбора',scope:'Только реальные замеры этого запуска. Варианты требуют независимого подтверждения.',strategy:'Стратегия',gain:'Прирост · Decode / Prefill',status:'Статус',footer:'Монитор локального замера',selection:'Выбор конфигурации',decode:'Базовый Decode',prefill:'Базовый Prefill',ttft:'Базовый TTFT',validated:'Подтверждённые варианты',cases:'Записи вариантов',ready:'Сравнение результатов','Waiting for the API to stop':'Ожидание остановки API',screened:'Измерена',confirming:'Подтверждается',confirmed:'Подтверждена',planned:'Запланирована',rejected:'Отклонена'});
 let locale=navigator.language.startsWith('ru')?'ru':'en',seen=new Set(),latest=null,running=false,timer,locked=false,cancelPending=false,authLost=false,connected=false;
 const t=k=>lang[locale][k]||String(k||'—'),finite=v=>typeof v==='number'&&Number.isFinite(v);
 const f=v=>new Intl.NumberFormat(locale,{maximumFractionDigits:2}).format(v);
 function fix(){document.documentElement.lang=locale;$('lang').value=locale;document.querySelectorAll('[data-i]').forEach(x=>x.textContent=t(x.dataset.i));if(latest)render(latest)}
 const element=(tag,value,cls)=>{const a=document.createElement(tag);a.textContent=String(value??'');if(cls)a.className=cls;return a};
 const numeric=(v,scale=1)=>finite(v)?f(v/scale):'—';
 const gain=v=>finite(v)?(v>0?'+':'')+f(v)+'%':'—';
 function render(d){
  latest=d;
  const phase=String(d.phase||''),current=phase||String(d.stage||'pending'),failed=/fail|error|stopped|cancel|interrupted/i.test(current+' '+String(d.stage||'')),final=phase==='ready'||phase==='no-strategy';
  if(phases.includes(phase))seen.add(phase);
  $('stage').textContent=t(current);
  $('message').textContent=typeof d.message==='string'?d.message:'';
  const base=d.baseline?.metrics||d.baseline||{},candidates=Array.isArray(d.candidates)?d.candidates.filter(x=>x&&typeof x==='object'):[],ranks=Array.isArray(d.strategies)?d.strategies.filter(x=>x&&typeof x==='object'):[];
  let idx=final?(d.selected?8:7):phases.indexOf(phase);
  $('step').textContent=(idx<0?'—':String(idx+1).padStart(2,'0'))+' / 09';
  $('phases').replaceChildren(...phases.map((k,i)=>{
    const completed=i===8?Boolean(d.selected):i===7?final:i<=4?((idx>i&&!failed)||final&&Object.keys(base).length>0):i===5?candidates.some(c=>['screened','confirming','confirmed'].includes(c.status)):ranks.length>0;
    const active=(i===8?final&&ranks.length>0&&!d.selected:phase===k&&!d.finished&&!failed),cls=active?'current':completed?'done':seen.has(k)?'observed':'pending';
    const item=document.createElement('li');item.className=cls;if(active)item.setAttribute('aria-current','step');
    item.append(element('b',cls==='done'?'✓':cls==='observed'?'·':String(i+1).padStart(2,'0')),element('span',t(k)));return item;
  }));
  $('nohistory').hidden=seen.size>0;
  const star=$('star');
  // The maintenance endpoint reports only calibration phases, not native
  // prefill/decode activity. Never synthesize those states from elapsed time.
  star.dataset.state=!connected?'offline':failed?'error':d.finished||final?'ready':phase&&phase!=='idle'?'tuning':'waiting';
  document.querySelectorAll('#star .sector').forEach((el,i)=>el.classList.toggle('phasePair',i%2===Math.max(0,idx)%2));
  $('star-caption').textContent=t(current);
  const known=finite(d.progress)&&connected,pr=known?Math.max(0,Math.min(1,d.progress)):0;
  $('progress').hidden=!known;$('orbit-progress').toggleAttribute('hidden',!known);
  if(known){$('progress').value=pr;$('orbit-progress').setAttribute('stroke-dasharray',pr*100+' 100')}
  $('counts').textContent=[finite(d.completed)&&finite(d.total)&&d.total>0?t('runs')+': '+d.completed+' / '+d.total:'',finite(d.elapsed_s)?t('elapsed')+': '+f(d.elapsed_s)+' s':'',finite(d.eta_s)?'ETA '+f(d.eta_s)+' s':''].filter(Boolean).join(' · ');
  const lines=[];
  for(const [k,l,u] of [['decode_tps','decode',t('tps')],['prefill_tps','prefill',t('tps')],['ttft_ms','ttft','ms']])if(finite(base[k])){const div=document.createElement('div');div.append(element('dt',t(l)),element('dd',f(base[k])+' '+u));lines.push(div)}
  $('readings').replaceChildren(...lines);$('nodata').hidden=lines.length>0;
  const rows=ranks.length?ranks:candidates.filter(c=>c.metrics&&typeof c.metrics==='object'&&Object.values(c.metrics).some(finite));
  $('evidence-count').textContent=rows.length?rows.length+' · '+t(ranks.length?'validated':'cases'):'';
  $('compare-wrap').hidden=!rows.length;
  $('comparison').replaceChildren(...rows.map(r=>{
    const m=r.metrics||{},delta=m.delta_pct||{},tr=document.createElement('tr');
    const mem=(v,div)=>finite(v)?numeric(v,div)+' GiB':'—';
    for(const val of [r.label||r.id||'—',numeric(m.decode_tps),numeric(m.prefill_tps),gain(delta.decode_tps)+' / '+gain(delta.prefill_tps),numeric(m.ttft_ms),mem(m.vram_peak_mib,1024)+' / '+mem(m.rss_peak_bytes,1073741824),t(ranks.length?'confirmed':r.status)])tr.append(element('td',val));return tr;
  }));
  $('cancel').hidden=!connected||d.can_cancel!==true||typeof d.run_id!=='string'||d.finished===true;
  $('cancel').disabled=cancelPending||locked;
  $('connection').textContent=t(!connected?(authLost?'denied':'offline'):cancelPending?'requested':'online');
  $('back').hidden=true;
  if(d.finished&&typeof d.return_url==='string'){try{const u=new URL(d.return_url);if(u.protocol==='http:'&&u.hostname==='127.0.0.1'&&!u.username&&!u.password&&u.port&&u.pathname==='/'&&!u.search&&!u.hash){u.hash='engine';$('back').href=u.href;$('back').hidden=false}}catch{/* no unsafe return link */}}
 }
 function plan(){clearTimeout(timer);if(!document.hidden&&!authLost&&!latest?.finished)timer=setTimeout(poll,1600)}
 async function poll(){if(running||document.hidden||authLost)return;if(!token){$('connection').textContent=t('denied');authLost=true;return}running=true;const c=new AbortController(),timeout=setTimeout(()=>c.abort(),5000);try{const r=await fetch('/status',{headers:{'X-HyperStrata-Session':token},cache:'no-store',redirect:'error',signal:c.signal});if(r.status===401||r.status===403)authLost=true;if(!r.ok)throw Error();const status=await r.json();connected=true;render(status)}catch{connected=false;$('star').dataset.state='offline';$('progress').hidden=true;$('orbit-progress').setAttribute('hidden','');$('connection').textContent=t(authLost?'denied':'offline');$('cancel').hidden=true}finally{clearTimeout(timeout);running=false;plan()}}
 $('cancel').onclick=async()=>{if(!connected||locked||cancelPending||!latest?.can_cancel||!confirm(t('confirm')))return;locked=true;$('cancel').disabled=true;try{const r=await fetch('/cancel',{method:'POST',headers:{'Content-Type':'application/json','X-HyperStrata-Session':token},body:JSON.stringify({id:latest.run_id}),redirect:'error',cache:'no-store'});if(!r.ok)throw Error();cancelPending=true;$('cancel').disabled=true;$('connection').textContent=t('requested')}catch{$('connection').textContent=t('error')}finally{locked=false;$('cancel').disabled=cancelPending}};
 $('lang').onchange=e=>{locale=e.target.value==='ru'?'ru':'en';fix()};$('motion').onclick=e=>{const off=document.documentElement.classList.toggle('still');e.currentTarget.setAttribute('aria-pressed',String(!off))};document.addEventListener('visibilitychange',()=>{document.documentElement.classList.toggle('paused',document.hidden);clearTimeout(timer);if(!document.hidden&&!latest?.finished)void poll()});fix();render({stage:'pending'});$('star').dataset.state='waiting';$('connection').textContent=t('waiting');void poll();
})();
