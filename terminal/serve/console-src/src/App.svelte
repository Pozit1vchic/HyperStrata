<script lang="ts">import BrandMark from './lib/BrandMark.svelte';import {markState,monitorTune,tuning} from './lib/signals';import {onMount} from 'svelte';import type {Component} from 'svelte';import Icon from './lib/Icon.svelte';import {prefs,sections,t,connection,snapshot,initialize,startPolling,updatePrefs,refresh,type Section} from './lib/state';import {apiKey} from './lib/api';import {dbError} from './lib/db';import {obj,txt} from './lib/types';
 const loaders:Record<Section,()=>Promise<{default:Component<any>}>>={overview:()=>import('./sections/Overview.svelte'),chat:()=>import('./sections/Playground.svelte'),models:()=>import('./sections/Models.svelte'),engine:()=>import('./sections/Engine.svelte'),hardware:()=>import('./sections/Hardware.svelte'),api:()=>import('./sections/API.svelte'),logs:()=>import('./sections/Logs.svelte'),settings:()=>import('./sections/Settings.svelte')};
 let section=$state<Section>('overview'),View=$state<Component<any>|null>(null),error=$state(''),mobile=$state(false),serial=0;let pgKey=$state('');let status=$derived(obj($snapshot.status));$effect(()=>{document.documentElement.style.setProperty('--scale',String($prefs.zoom/100));document.documentElement.classList.toggle('no-motion',!$prefs.motion);document.documentElement.lang=$prefs.language;document.documentElement.style.setProperty('--intensity',String($prefs.intensity/100));});
 function select(s:Section){if(location.hash!==`#${s}`)location.hash=s;else void show(s);mobile=false;}
 async function show(s:Section){if(section===s&&View)return;const mine=++serial;section=s;error='';View=null;try{const m=await loaders[s]();if(mine===serial)View=m.default;}catch(e){if(mine===serial)error=String(e);}}
 function navigate(){const s=location.hash.slice(1) as Section;mobile=false;void show(String(s)==='playground'?'chat':String(s)==='tune'?'engine':sections.includes(s)?s:'overview');window.scrollTo(0,0);}
 onMount(()=>{void initialize();const stop=startPolling(),endTune=monitorTune();const visibility=()=>document.documentElement.classList.toggle('paused',document.hidden);visibility();document.addEventListener('visibilitychange',visibility);navigate();window.addEventListener('hashchange',navigate);const esc=(e:KeyboardEvent)=>{if(e.key==='Escape')mobile=false;};window.addEventListener('keydown',esc);return()=>{stop();endTune();document.removeEventListener('visibilitychange',visibility);window.removeEventListener('hashchange',navigate);window.removeEventListener('keydown',esc);}});
 function applyKey(){apiKey.set(pgKey.trim());pgKey='';refresh();}
</script>
<a class="skip" href="#content" onclick={e=>{e.preventDefault();document.getElementById('content')?.focus();}}>{$t('skip')}</a>
<div class="crimson-shell">
 <header class="crimson-header">
  <button class="wordmark ghost" onclick={()=>select('overview')} aria-label="HyperStrata — {$t('overview')}"><BrandMark size={46} state={$markState} step={Number($tuning.completed)||0}/><strong>HyperStrata</strong></button>
  <nav class="crimson-nav" aria-label={$t('navigation')}>
   {#each (['overview','chat','models','engine'] as Section[]) as s,i}
    <button class={['crimson-link', {'current':section===s}]} aria-current={section===s?'page':undefined} onclick={()=>select(s)}><span class="tab-no">0{i+1}</span><span>{s==='engine'?$t('auto_tune_nav'):$t(s)}</span></button>
   {/each}
  </nav>
  <div class="crimson-tools">
   <div class="status-line"><span class={'dot '+$connection.state}></span><span>{$t($connection.state)}</span></div>
   <button class="icon-circle ghost" title={$t('refresh')} aria-label={$t('refresh')} onclick={refresh}><Icon name="refresh" size={19}/></button>
   <button class={['icon-circle',{'active':mobile}]} title={$t('nav_system')} aria-label={$t('nav_system')} aria-expanded={mobile} onclick={()=>mobile=!mobile}><Icon name="menu" size={21}/></button>
  </div>
  {#if mobile}<div class="crimson-menu">
   <small class="overline">{$t('nav_system')}</small>
   {#each (['hardware','api','logs','settings'] as Section[]) as s}<button class={['ghost',{'current':section===s}]} onclick={()=>select(s)} aria-current={section===s?'page':undefined}><Icon name={s}/>{$t(s)}<Icon name="chevron" size={14}/></button>{/each}
  </div>{/if}
 </header>
 <main id="content" tabindex="-1" class={'route-'+section}>
 <div class="page">
 {#if $connection.state==='auth'}<div class="banner"><Icon name="lock"/><span>{$t('auth')}</span><form class="row" onsubmit={(e)=>{e.preventDefault();applyKey()}}><input aria-label={$t('api_key')} type="password" autocomplete="off" bind:value={pgKey}/><button type="submit" class="primary">{$t('save')}</button></form></div>{:else if $connection.state==='offline'}<div class="banner"><Icon name="alert"/><span>{$t('snapshot_error')} <small>{$connection.message}</small></span></div>{/if}
 {#if $dbError}<div class="banner">{$t('local_db_error')}</div>{/if}
 {#if error}<div class="banner">{error}<button onclick={()=>{View=null;void show(section)}}>{$t('retry')}</button></div>{:else if View}{#key section}<div class="view-in"><View/></div>{/key}{:else}<div class="empty">{$t('loading')}</div>{/if}
 </div></main>
 <footer class="crimson-footer"><span><i></i> HyperStrata Console <b>/</b> {txt(status.product_version)}</span><span>{txt(status.backend)}{#if location.host} · {location.host}{/if}</span></footer>
</div>
