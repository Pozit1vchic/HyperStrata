<script lang="ts">
import {onMount} from 'svelte';
import {t} from './state';
import {json} from './api';
import {arr,obj,str,errorText,type Obj} from './types';
let rows=$state<Obj[]>([]), name=$state(''), mode=$state('auto'), model=$state(''), active=$state(''), selected=$state(''), allowed=$state(false), error=$state(''), busy=$state(false);
function render(data:unknown) {
    const d=obj(data);
    rows=arr(d.presets).map(obj);active=str(d.default);selected=active;
    allowed=d.can_save===true;model=str(d.model);
}
async function request(action?:string) {
    if(busy)return;
    const body=action==='save'?{action,name,tune_profile:mode,model}:action==='select'?{action,name:selected}:undefined;
    if(action==='select'&&!confirm($t('preset_confirm')))return;
    busy=true;error='';
    try{render(await json('/console/api/v1/presets',body));if(action==='save')name='';}
    catch(e){error=errorText(e)}finally{busy=false}
}
onMount(()=>{void request();});
</script>
<section class="card">
  <div class="card-head"><h2>{$t('presets_head')}</h2><button class="small" onclick={()=>void request()} disabled={busy}>{$t('refresh')}</button></div>
  <p>{$t('presets_note')}</p>
  {#if error}<p class="error-text">{error}</p>{/if}
  {#if rows.length}<div class="row"><label>{$t('preset_next')} <select bind:value={selected}><option value="">—</option>{#each rows as row}<option value={str(row.name)}>{str(row.name)} · {str(row.tune_profile)}</option>{/each}</select></label>
  <button disabled={busy||!selected||selected===active} onclick={()=>void request('select')}>{$t('preset_set')}</button></div>{/if}
  {#if allowed}<div class="row" style="margin-top:.7rem"><label>{$t('preset_name')} <input bind:value={name} maxlength="48" placeholder="my-nemo"/></label>
  <label>{$t('preset_policy')} <select bind:value={mode}>{#each ['auto','balanced','quality','performance','low-memory','custom'] as m}<option value={m}>{m}</option>{/each}</select></label>
  <button disabled={busy||!/^[\p{L}\p{N}_-]{1,48}$/u.test(name)} onclick={()=>void request('save')}>{$t('preset_save')}</button></div>{/if}
</section>
