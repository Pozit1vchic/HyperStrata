<script lang="ts">
 import BrandMark from './BrandMark.svelte';
 import {t,prefs,snapshot,connection} from './state';
 import {tuning,tuneAction,tuneError,refreshTune,type Mark} from './signals';
 import {arr,obj,str,num,fmt,elapsed,errorText} from './types';
 let mode=$state('quick'),budget=$state(600),busy=$state(false),failure=$state(''),done=$state(''),detailId=$state('');
 let x=$derived($tuning),s=$derived(obj($snapshot.status)),cap=$derived(obj($snapshot.capabilities)),hw=$derived(obj($snapshot.hardware)),gpu=$derived(obj(arr(hw.gpus)[0]));
 let online=$derived($connection.state==='online'),supported=$derived(x.supported===true),on=$derived(online&&x.running===true),allowed=$derived(cap.control_allowed===true&&online&&supported);
 let clearForTune=$derived(s.loaded===false&&s.active===0&&s.queued===0),stage=$derived(str(x.phase)),pr=$derived(num(x.progress)),baseline=$derived(obj(x.baseline)),ranks=$derived(online?arr(x.strategies).map(obj):[]),cases=$derived(online?arr(x.candidates).map(obj):[]);
 let ru=$derived($prefs.language==='ru');
 const words=(en:string,ruText:string)=>ru?ruText:en;
 const phaseOrder=['hardware','model','baseline','analysis','search','screen','confirmation','ready','selection'];
 function phaseLabel(raw:string){const alias:Record<string,string>={analysis:'bottlenecks',search:'strategies',screen:'testing',confirmation:'comparison',ready:'results'};const k='tune_phase_'+(alias[raw]||raw);return $t(k)===k?raw:$t(k)}
 function phaseName(raw:string){switch(raw){case 'confirmation':return words('Independent confirmation','Независимое подтверждение');case 'ready':return words('Results comparison','Сравнение результатов');case 'selection':return words('Configuration selection','Выбор конфигурации');default:return phaseLabel(raw)}}
 let final=$derived(stage==='ready'||stage==='no-strategy'),selected=$derived(ranks.find(r=>r.id===x.selected)),shown=$derived(ranks.find(r=>r.id===detailId)??selected??ranks[0]),shownMetrics=$derived(obj(shown?.metrics));
 let phaseIndex=$derived(!online?-1:final?(selected?8:7):phaseOrder.indexOf(stage));
 let sigil=$derived<Mark>(!online?'offline':on?'tuning':stage==='error'||stage==='interrupted'||stage==='stopped'?'error':final?'ready':supported?'idle':'unloaded');
 let heading=$derived(!online?words('Waiting for telemetry','Ожидание телеметрии'):!supported&&!on?words('Calibration unavailable','Подбор недоступен'):stage==='ready'?words('Compare strategies','Сравнение стратегий'):stage==='no-strategy'?phaseLabel(stage):stage&&stage!=='idle'?phaseName(stage):words('Measure this configuration','Замерить конфигурацию'));
 let ringProgress=$derived(online&&pr!==null?Math.max(0,Math.min(1,pr)):null);
 // Earlier phases are marked only when the ordered runtime has reached them,
 // or retained evidence explicitly demonstrates them; no UI timer advances phases.
 function tone(name:string,i:number){
  if(!online)return 'pending';
  if(i===8)return selected?'done':final&&ranks.length?'current':'pending';
  if((on||final)&&name===stage)return 'current';
  if(final&&i===7)return 'done';
  if(i<=4&&(on&&phaseIndex>i||final&&Object.keys(baseline).length))return 'done';
  if(i===5&&(on&&stage==='confirmation'||cases.some(c=>['screened','confirming','confirmed'].includes(str(c.status)))))return 'done';
  if(i===6&&ranks.length)return 'done';
  return 'pending';
 }
 async function action(a:string,id=''){
  if(busy||!allowed||(!on&&a==='cancel')||(on&&a!=='cancel'))return;
  failure='';done='';
  if(a==='start'&&(!clearForTune||!s.model||!Number.isInteger(budget)||budget<30||budget>86400)){failure=$t('invalid_parameter');return}
  if(a==='select'&&!ranks.some(r=>r.id===id))return;
  if(!confirm($t('tune_confirm_'+a)))return;
  busy=true;
  try{await tuneAction(a==='start'?{action:a,mode,budget}:a==='select'?{action:a,id}:a==='cancel'?{action:a,run_id:str(x.run_id)}:{action:a});done=$t('tune_accepted')}
  catch(e){failure=errorText(e)}
  finally{busy=false}
 }
 function reading(v:unknown,scale=1){return num(v)===null?'—':fmt(Number(v)/scale,2)}
 function gain(v:unknown){return num(v)===null?'—':(Number(v)>0?'+':'')+fmt(v,2)+'%'}
 let vramLabel=$derived(num(gpu.mem_total)===null?'':fmt(Number(gpu.mem_total)/1073741824,2)+' GiB VRAM');
 const measures:{k:string;l:string;unit:string;scale?:number}[]=[{k:'decode_tps',l:'decode',unit:'tok/s'},{k:'prefill_tps',l:'prefill',unit:'tok/s'},{k:'ttft_ms',l:'ttft',unit:'ms'},{k:'rss_peak_bytes',l:'ram',unit:'GiB',scale:1073741824},{k:'vram_peak_mib',l:'vram',unit:'MiB'},{k:'context',l:'context',unit:'tok'}];
</script>
<section class="tune" aria-label="Auto-Tune">
 <header class="tune-header">
  <span class="tune-eyebrow"><i></i>{$t('strategy_lab')}</span>
  <div class="tune-identity">{#if str(s.model)}<strong>{str(s.model)}</strong>{/if}{#if str(gpu.name)||vramLabel}<small>{[str(gpu.name),vramLabel].filter(Boolean).join(' · ')}</small>{/if}</div>
 </header>
 <section class="tune-board">
  <div class="phase-copy">
   <p class="step-index">{phaseIndex>=0?String(phaseIndex+1).padStart(2,'0'):'—'} / 09</p>
   <h2>{heading}</h2>
   <p class="phase-description">
    {#if !online}{$t('tune_no_status')}
    {:else if !supported&&!on}{$t($tuneError?'tune_no_status':'tune_not_supported')}
    {:else if str(x.message)}{str(x.message)}
    {:else}{$t('tune_scope')}{/if}
   </p>
   {#if on}
     {#if ringProgress!==null}<progress aria-label={$t('progress')} max="1" value={ringProgress}></progress>{/if}
     <small class="timing">{#if num(x.completed)!==null&&num(x.total)!==null}{fmt(x.completed,0)} / {fmt(x.total,0)} {$t('completed')}{/if}{#if num(x.elapsed_s)!==null} · {elapsed(x.elapsed_s)}{/if}{#if num(x.eta_s)!==null} · ETA {elapsed(x.eta_s)}{/if}</small>
     {#if allowed}<button class="action" disabled={busy||!str(x.run_id)} onclick={()=>action('cancel')}>{$t('cancel')}</button>{/if}
   {:else if allowed}
    <div class="tune-controls">
     <label>{$t('mode')}<select bind:value={mode}><option value="quick">Quick</option><option value="full">Full</option><option value="auto">Auto</option></select></label>
     <label>{$t('tune_budget')}<input type="number" min="30" max="86400" step="1" bind:value={budget}/></label>
    </div>
    <button class="action" disabled={busy||!s.model||!clearForTune} onclick={()=>action('start')}><span aria-hidden="true">↻</span>{$t(ranks.length?'tune_again':'tune_start')}</button>
    <p class="guard">{$t('tune_pause_warning')} {#if !clearForTune}<a href="#models">{$t('open_models')} →</a>{/if}</p>
   {:else if online}<button class="action" disabled={busy} onclick={()=>void refreshTune()}>{$t('refresh')}</button>{/if}
  </div>
  <figure class="object-frame">
   <div class="tune-orbit">
    <svg viewBox="0 0 220 220" aria-hidden="true">
     <circle cx="110" cy="110" r="103" class="orbit-edge"/>
     <circle cx="110" cy="110" r="90" class="orbit-inner"/>
     {#each Array(60) as _,i}
      <line x1="110" y1="8" x2="110" y2={i%5===0?16:12} transform={'rotate('+(i*6)+' 110 110)'} class={['tick',{major:i%5===0}]}/>
     {/each}
     {#if ringProgress!==null}<circle cx="110" cy="110" r="103" pathLength="100" stroke-dasharray={ringProgress*100+' 100'} transform="rotate(-90 110 110)" class="orbit-progress"/>{/if}
    </svg>
    <BrandMark state={sigil} size={250} step={Math.max(0,phaseIndex)}/>
   </div>
   <figcaption class="object-caption"><i class={[{active:on||final}]}></i>{on&&stage?phaseName(stage):$t('mark_'+sigil)}{#if ringProgress!==null} · {fmt(ringProgress*100,1)}%{/if}</figcaption>
  </figure>
  <ol class="stages" aria-label={words('Calibration phases','Этапы автоподбора')}>
   {#each phaseOrder as p,i}
    {const state=$derived(tone(p,i))}
    <li class={state} aria-current={state==='current'?'step':undefined}><span class="stage-index">{state==='done'?'✓':String(i+1).padStart(2,'0')}</span><span>{phaseName(p)}</span>{#if state==='current'}<i aria-hidden="true"></i>{/if}</li>
   {/each}
  </ol>
 </section>
 <section class="compare">
  <header class="compare-head"><div><h2>{words('Measured strategies','Подтверждённые стратегии')}</h2><p>{#if ranks.length}{words('Only validated alternatives from the current configuration. Gain is relative to its baseline.','Только подтверждённые варианты текущей конфигурации. Прирост относительно её базового замера.')}{:else}{words('No validated alternatives are available for this configuration.','Для этой конфигурации пока нет подтверждённых вариантов.')}{/if}</p></div><small class="count">{ranks.length} {words('available','доступно')}</small></header>
  {#if ranks.length}
   <div class="compared">
    <table>
     <thead><tr><th>{words('Strategy','Стратегия')}</th><th>{$t('decode')} · tok/s</th><th>{$t('prefill')} · tok/s</th><th>{words('Decode / prefill gain','Прирост Decode / Prefill')}</th><th>TTFT · ms</th><th>VRAM / RAM</th><th>{words('Repeat spread','Разброс повторов')}</th><th>{words('Default','По умолчанию')}</th></tr></thead>
     <tbody>
      {#each ranks as r}
       {const m=$derived(obj(r.metrics))}{const delta=$derived(obj(m.delta_pct))}
       <tr class={[{inspected:r.id===shown?.id}]}>
        <td><button class="inspect" aria-pressed={r.id===shown?.id} onclick={()=>detailId=str(r.id)}>{str(r.label)||str(r.id)}</button></td>
        <td>{reading(m.decode_tps)}</td><td>{reading(m.prefill_tps)}</td><td class="gain">{gain(delta.decode_tps)} / {gain(delta.prefill_tps)}</td><td>{reading(m.ttft_ms)}</td>
        <td>{num(m.vram_peak_mib)===null?'—':reading(m.vram_peak_mib,1024)+' GiB'} / {num(m.rss_peak_bytes)===null?'—':reading(m.rss_peak_bytes,1073741824)+' GiB'}</td>
        <td>{num(m.repeat_spread)===null?'—':reading(Number(m.repeat_spread)*100)+'%'}</td>
        <td>{#if r.id===x.selected}<span class="chosen">{$t('selected')}</span>{:else if allowed}<button class="use" disabled={busy||on||!str(r.id)} onclick={()=>action('select',str(r.id))}>{$t('tune_select')}</button>{:else}—{/if}</td>
       </tr>
      {/each}
     </tbody>
    </table>
   </div>
   {#if shown}
    <div class="strategy-note">
     <div><strong>{str(shown.label)||str(shown.id)}</strong>{#if str(shown.scenario)}<p>{str(shown.scenario)}</p>{/if}{#if str(shown.scope)}<small>{str(shown.scope)}</small>{/if}</div>
     <details>
      <summary>{$t('details')}</summary>
      {#if str(shown.knob)}<dl><dt>{$t('tune_change')}</dt><dd class="mono">{str(shown.knob)} = {String(shown.value??'—')}</dd></dl>{/if}
      <dl>{#each Object.entries(shownMetrics).filter(([k,v])=>num(v)!==null&&!measures.some(x=>x.k===k)) as [k,v]}<dt>{k.replaceAll('_',' ')}</dt><dd>{fmt(v,2)}</dd>{/each}</dl>
     </details>
    </div>
   {/if}
  {:else}
   <div class="empty-strategies">{words('Calibration does not invent a winner. Alternatives appear here only after independent confirmation.','Автоподбор не придумывает победителя. Варианты появятся здесь только после независимого подтверждения.')}</div>
  {/if}
  {#if online&&Object.keys(baseline).length}
   <details class="evidence"><summary>{$t('tune_base')}</summary><dl>{#each measures as d}{#if num(baseline[d.k])!==null}<dt>{$t(d.l)}</dt><dd>{reading(baseline[d.k],d.scale)} {d.unit}</dd>{/if}{/each}</dl></details>
  {/if}
  {#if cases.length}
   <details class="evidence"><summary>{$t('tune_candidates')} · {cases.length}</summary><div class="table-wrap"><table><tbody>{#each cases as c}<tr><th>{str(c.id)}</th><td>{str(c.status)}</td><td>{str(c.reason)}</td></tr>{/each}</tbody></table></div></details>
  {/if}
  {#if !on&&allowed&&(ranks.length||cases.length)}<button class="reset" disabled={busy} onclick={()=>action('reset')}>{$t('tune_reset')}</button>{/if}
  {#if $tuneError}<details class="evidence"><summary>{$t('details')}</summary><small>{$tuneError}</small></details>{/if}
  {#if failure}<p class="error-text" role="alert">{failure}</p>{/if}{#if done}<p class="success-text" role="status">{done}</p>{/if}
 </section>
</section>
<style>
.tune{min-width:0;--cal-line:#35342f;--cal-fog:#b8b2a5;--cal-dim:#929084;--cal-paper:#f0ede7;--cal-red:#d0000c;--cal-mono:ui-monospace,"Cascadia Mono",monospace;color:var(--text,var(--cal-paper))}
.tune-header{display:flex;align-items:flex-end;justify-content:space-between;gap:1rem;margin:0 0 clamp(16px,1.3vw,40px);flex-wrap:wrap}
.tune-eyebrow{display:flex;align-items:center;gap:.55rem;color:var(--cal-fog);font:600 .68rem var(--cal-mono);text-transform:uppercase;letter-spacing:.14em}.tune-eyebrow i{width:1.75rem;height:1px;background:var(--cal-red)}
.tune-identity{display:grid;text-align:right;font-size:.81rem;overflow-wrap:anywhere;max-width:60%;gap:.25rem;line-height:1.4}.tune-identity strong{font-weight:550}.tune-identity small{font-size:.77rem}
.tune-board{display:grid;grid-template-columns:1fr 1.16fr 1.06fr;gap:clamp(1.3rem,3vw,6.1rem);align-items:center;border-block:1px solid var(--cal-line);padding:clamp(1.1rem,2.1vw,3rem) 0;min-height:clamp(365px,37vh,590px)}
.phase-copy{min-width:0;align-self:center}.step-index{font:500 .72rem var(--cal-mono);color:var(--cal-dim);letter-spacing:.1em;margin:0 0 .45rem}
.tune-board h2{font-size:clamp(1.75rem,2.03vw,4.35rem);font-weight:570;letter-spacing:-.05em;line-height:1.08;overflow-wrap:anywhere;margin:0 0 .6rem}.phase-description{font-size:.84rem;color:var(--cal-fog);line-height:1.55;max-width:50ch;overflow-wrap:anywhere}
.tune-controls{display:flex;align-items:flex-start;gap:.65rem;flex-wrap:wrap;margin-top:.85rem}.tune-controls label{font-size:.72rem;max-width:11.5rem;min-width:7rem;flex:1}
.action{margin-top:1rem;display:inline-flex;align-items:center;gap:.55rem;padding:.68rem 1.15rem;background:var(--cal-paper);color:#171513;font-weight:650;font-size:.82rem;border:1px solid transparent;border-radius:999px;line-height:1.14;min-height:2.4rem}
.action:hover:not(:disabled){background:#fff;color:#161411;transform:none}.action:disabled{opacity:.42;cursor:not-allowed}.action span{font-size:1.02rem;line-height:1}
.guard{color:var(--cal-dim);font-size:.72rem;line-height:1.5;margin-top:.6rem;max-width:48ch}.guard a{color:var(--cal-paper);display:inline-block}
.timing{display:block;color:var(--cal-fog);font-size:.74rem;font-family:var(--cal-mono);margin-top:.65rem}.phase-copy progress{width:min(100%,25rem);height:.38rem;margin-top:.9rem;accent-color:var(--cal-red)}
.object-frame{display:grid;place-items:center;gap:.52rem;margin:0;width:min(100%,clamp(180px,30vh,390px));justify-self:center;align-self:center}
.tune-orbit{position:relative;width:100%;aspect-ratio:1;display:grid;place-items:center;background:radial-gradient(closest-side,#420c1125,transparent 90%)}
.tune-orbit svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;fill:none;stroke-width:.7}.orbit-edge{stroke:#5a3934}.orbit-inner{stroke:#4b332e;stroke-dasharray:.75 4}.tick{stroke:#4a433a}.tick.major{stroke:#85715e}.orbit-progress{stroke:#dd2d31;stroke-width:1.25;transition:stroke-dasharray var(--motion-enter,.24s) ease}
.tune-orbit :global(.sigil){width:81%!important;height:auto!important;max-width:81%!important}.object-caption{font:.67rem var(--cal-mono);color:var(--cal-dim);display:flex;align-items:center;gap:.45rem;text-align:center;line-height:1.35}.object-caption i{background:#61574b;width:.4rem;height:.4rem;border-radius:50%;flex:none}.object-caption i.active{background:var(--cal-red)}
.stages{list-style:none;padding:0;margin:0;display:grid;gap:clamp(.17rem,.3vw,.48rem);align-content:center;min-width:0}
.stages li{display:flex;align-items:center;gap:.7rem;line-height:1.45;color:#aaa699;font-size:.8rem;padding:.12rem 0}.stages li.done{color:#d8d2c4}.stages li.current{color:var(--cal-paper);font-weight:600;animation:stage-arrive var(--motion-enter,.24s) ease-out}.stage-index{width:1.75rem;flex:none;font:.66rem var(--cal-mono);color:#8e877b}.stages li.current .stage-index{color:#ff735d}.stages li.current i{width:.32rem;height:.32rem;background:#d42522;border-radius:50%;flex:none}
.compare{padding:clamp(1.2rem,2vw,2.5rem) 0;min-width:0}.compare-head{display:flex;align-items:flex-start;justify-content:space-between;gap:.8rem;flex-wrap:wrap}.compare-head h2{font-size:clamp(1.2rem,1.18vw,2.1rem);letter-spacing:-.045em;font-weight:520}.compare-head p{font-size:.77rem;margin:.25rem 0;color:var(--cal-fog);max-width:95ch}.compare-head .count{font:.74rem var(--cal-mono);white-space:nowrap;color:var(--cal-dim)}
.compared{overflow-x:auto;margin-top:1.12rem}.compared table{border-collapse:collapse;min-width:910px;text-align:left;width:100%;font-variant-numeric:tabular-nums}.compared th,.compared td{border-bottom:1px solid var(--cal-line);padding:.55rem .65rem .55rem 0;vertical-align:middle;background:transparent}.compared th{font-size:.72rem;font-weight:500;white-space:nowrap;color:var(--cal-fog)}.compared td{font:.86rem var(--cal-mono);white-space:nowrap}.compared td:first-child{font-family:inherit;font-weight:550;min-width:10rem;white-space:normal}.compared .gain{color:#e1b5a2}.compared tr.inspected{background:#29242048}
.inspect{display:flex;align-items:center;justify-content:flex-start;background:none;border:0;text-align:left;font-weight:550;color:var(--cal-paper);white-space:normal;padding:.35rem .3rem .35rem .65rem;position:relative;line-height:1.3;min-height:1.8rem;overflow-wrap:anywhere}.inspect[aria-pressed=true]:before,.chosen:before{content:'';position:absolute;left:0;top:calc(50% - .15rem);width:.3rem;height:.3rem;border-radius:50%;background:#db302c}.inspect:hover:not(:disabled){background:none;color:#fff}
.chosen{display:inline-block;color:var(--cal-paper);position:relative;padding-left:.65rem}.use,.reset{background:none;color:var(--cal-fog);border:1px solid transparent;font-size:.75rem;min-height:1.9rem;text-decoration:underline;text-underline-offset:.18rem;padding:.3rem .5rem}.use:hover:not(:disabled),.reset:hover:not(:disabled){color:var(--cal-paper);background:#292621}.reset{margin-top:1rem}
.strategy-note{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(12rem,.8fr);gap:1.5rem;align-items:start;color:var(--cal-fog);font-size:.78rem;line-height:1.5;margin-top:.9rem;animation:stage-arrive var(--motion-enter,.24s) ease-out}.strategy-note strong{color:var(--cal-paper)}.strategy-note p{overflow-wrap:anywhere}.strategy-note summary,.evidence summary{cursor:pointer;color:var(--cal-paper)}.strategy-note dl,.evidence dl{font-size:.77rem;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:.35rem .6rem;max-width:36rem}.strategy-note dt,.evidence dt{color:var(--cal-fog);overflow-wrap:anywhere}.strategy-note dd,.evidence dd{margin:0;overflow-wrap:anywhere}
.empty-strategies{border-block:1px solid var(--cal-line);margin-top:.9rem;padding:1.15rem 0;font-size:.85rem;color:var(--cal-dim)}.evidence{margin-top:1rem;color:var(--cal-fog);font-size:.8rem;min-width:0}.error-text,.success-text{margin-top:.8rem}
@keyframes stage-arrive{from{opacity:.45}to{opacity:1}}
@media(max-width:1260px){.tune-board{grid-template-columns:1.2fr .85fr 1fr;gap:1rem}.tune-board h2{font-size:clamp(1.55rem,2.7vw,2.4rem)}.object-frame{width:min(100%,250px)}}
@media(max-width:860px){.tune-board{grid-template-columns:minmax(0,1.15fr) minmax(0,.8fr);gap:1.4rem}.tune-board .stages{grid-column:1/-1;grid-template-columns:1fr 1fr;gap:.4rem .8rem}.tune-identity{max-width:100%;text-align:left}.object-frame{width:100%}.strategy-note{grid-template-columns:1fr}}
@media(max-width:480px){.tune-header{gap:.65rem}.tune-board{grid-template-columns:minmax(0,1fr)}.tune-board .object-frame{grid-row:1;width:min(58vw,225px)}.tune-board .stages{grid-template-columns:1fr 1fr}.phase-copy h2{font-size:1.7rem}.compare-head p{font-size:.78rem}.tune-identity{font-size:.77rem}}
</style>
