<script lang="ts">
 import {onDestroy} from 'svelte';import {fmt,num} from './types';import {prefs,t} from './state';
 let {title,value,suffix='',note=''}:{title:string;value:unknown;suffix?:string;note?:string;target?:number|null}=$props();
 let el:HTMLElement,n=$derived(num(value)),last:number|null=null,frame=0;
 $effect(()=>{const v=n,element=el,animated=$prefs.motion&&$prefs.intensity>0&&!document.hidden&&!matchMedia('(prefers-reduced-motion: reduce)').matches;cancelAnimationFrame(frame);const prev=last;last=v;if(!element)return;element.textContent=v===null?'—':fmt(v,1);if(v===null||prev===null||prev===v||!animated)return;const start=performance.now();const tick=(now:number)=>{const a=Math.min(1,(now-start)/135);element.textContent=fmt(prev+(v-prev)*(1-(1-a)**2),1);if(a<1&&!document.hidden)frame=requestAnimationFrame(tick);else element.textContent=fmt(v,1)};frame=requestAnimationFrame(tick)});onDestroy(()=>cancelAnimationFrame(frame));
</script>
<div class="card"><span class="mini">{$t(title)}</span><div class="metric-value" aria-label={n===null?$t('not_sampled'):fmt(n,1)+' '+suffix}><b bind:this={el} aria-hidden="true">{n===null?'—':fmt(n,1)}</b>{#if n!==null&&suffix}<span>{suffix}</span>{/if}</div><small>{$t(n===null?'not_sampled':note)}</small></div>
<style>b{font-weight:inherit}</style>
