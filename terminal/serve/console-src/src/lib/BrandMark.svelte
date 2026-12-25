<script lang="ts">
 import type {Mark} from './signals';
 import {prefs} from './state';
 let {state='idle',size=48,step=0}:{state?:Mark|'startup';size?:number;step?:number}=$props();
 // The source logo never rotates, scales independently or moves. All four
 // sectors sample its original alpha. Only soft lights/shades move over it.
 const sectors=[
   {x:-1,y:-1,cut:'0 50% 50% 0',fx:'to left',fy:'to top'},
   {x: 1,y:-1,cut:'0 0 50% 50%',fx:'to right',fy:'to top'},
   {x: 1,y: 1,cut:'50% 0 0 50%',fx:'to right',fy:'to bottom'},
   {x:-1,y: 1,cut:'50% 50% 0 0',fx:'to left',fy:'to bottom'}
 ];
 const phasePair=$derived(Number.isFinite(step)?Math.abs(Math.trunc(step))%2:0);
</script>
<span class={['sigil',{compact:size<=88,still:!$prefs.motion}]} data-state={state} style:width={size+'px'} aria-hidden="true">
 <span class="original"></span>
 <span class="light-rig">
 {#each sectors as ray,i}
  <span class={['sector',{opposite:i%2===0,phasePair:i%2===phasePair}]} style:--i={i} style:--x={ray.x} style:--y={ray.y}
    style:--cut={'inset('+ray.cut+')'} style:--fx={ray.fx} style:--fy={ray.fy}>
    <span class="shade"></span>
    <span class="packet pa"></span>
    {#if size>88}<span class="packet pb"></span><span class="packet pc"></span>{/if}
  </span>
 {/each}
 <span class="heart"></span>
 </span>
</span>
<style>
.sigil{position:relative;display:inline-block;flex:none;isolation:isolate;vertical-align:middle;max-width:100%;height:auto;aspect-ratio:1;--power:var(--intensity,.7);--warm:#ffb083;--light:#ff542d;--period:1.55s}
.original,.light-rig,.sector,.shade,.heart{position:absolute;inset:0;pointer-events:none;display:block}
.original{background:url('/logo.png') center/contain no-repeat}
.light-rig{mask:url('/logo.png') center/contain no-repeat;mask-mode:alpha}
.sector{clip-path:var(--cut);mask-image:linear-gradient(var(--fx),transparent 50%,#000 61%),linear-gradient(var(--fy),transparent 50%,#000 61%);mask-composite:intersect}
.shade{background:#0d0b0c;opacity:0}
.packet{position:absolute;inset:24%;border-radius:50%;background:radial-gradient(closest-side,#ffd0a6 0%,var(--warm) 17%,#ff6b45 40%,#dc1721 68%,#db132000 100%);opacity:0;pointer-events:none}
.heart{inset:39%;background:radial-gradient(closest-side,#ffb793 0%,#ff5b43 34%,#f82d2622 70%,transparent 100%);opacity:0}
:where(.sigil[data-state=waiting],.sigil[data-state=startup]) .shade{animation:ignite .76s cubic-bezier(.16,.76,.14,1) calc(var(--i)*115ms) both}
:where(.sigil[data-state=waiting],.sigil[data-state=startup]) .pa{animation:assemble .76s ease-out calc(var(--i)*115ms) both}
:where(.sigil[data-state=waiting],.sigil[data-state=startup]) .heart{animation:core-ready .75s ease-out .41s both}
.sigil[data-state=idle] .shade{opacity:calc(.12 * var(--power))}
.sigil[data-state=idle] .sector:nth-child(2) .pa{animation:core-trace 4.8s ease-in-out infinite alternate}
.sigil[data-state=idle] .heart{opacity:calc(.12*var(--power));animation:core-idle 5.2s ease-in-out infinite alternate}
.sigil[data-state=loading] .shade{opacity:calc(.32*var(--power));animation:load-shade 3.2s ease-in-out calc(var(--i)*-0.8s) infinite}
.sigil[data-state=loading] .pa{animation:load-ray 3.2s linear calc(var(--i)*-0.8s) infinite}
.sigil[data-state=loading] .heart{animation:core-hit .8s ease-out infinite}
.sigil[data-state=prefill] .shade{opacity:calc(.18*var(--power))}
.sigil[data-state=prefill] .packet{inset:33%;animation:inward var(--period) linear infinite}
.sigil[data-state=prefill] .pb{animation-delay:calc(-1*var(--period)/3)}
.sigil[data-state=prefill] .pc{animation-delay:calc(-2*var(--period)/3)}
.sigil[data-state=prefill] .heart{animation:core-hit calc(var(--period)/3) ease-out infinite}
.sigil[data-state=reasoning] .shade{opacity:calc(.27*var(--power))}
.sigil[data-state=reasoning] .pa{inset:17%;animation:reply-ray 3.6s ease-in-out calc(var(--i)*-.9s) infinite}
.sigil[data-state=reasoning] .heart{animation:core-reply .9s ease-in-out infinite}
.sigil[data-state=decode] .packet{inset:33%;animation:outward .84s linear infinite}
.sigil[data-state=decode] .sector:nth-child(even) .pa{animation-delay:-.045s}
.sigil[data-state=decode] .pb{animation-delay:-.15s;opacity:.5}
.sigil[data-state=decode] .heart{animation:core-kick .84s ease-out infinite}
.sigil[data-state=tuning] .shade{opacity:calc(.26*var(--power))}
.sigil[data-state=tuning] .phasePair .shade{opacity:calc(.10*var(--power))}
.sigil[data-state=tuning] .pa{inset:14%;animation:measure-light 2.4s ease-in-out infinite alternate-reverse}
.sigil[data-state=tuning] .phasePair .pa{animation-direction:alternate}
.sigil[data-state=tuning] .heart{animation:core-idle 2.4s ease-in-out infinite alternate}
.sigil[data-state=ready] .pa{inset:28%;animation:complete-ray .57s ease-out both}
.sigil[data-state=ready] .heart{animation:core-ready .57s ease-out both}
.sigil[data-state=error] .shade{animation:extinguish .72s ease-out both}
.sigil[data-state=error] .pa{animation:interrupted-ray .72s ease-out both}
.sigil[data-state=error] .heart{opacity:calc(.17*var(--power));animation:core-fail .72s ease-out both}
.sigil[data-state=offline],.sigil[data-state=unloaded]{opacity:.64}
@keyframes ignite{from{opacity:calc(.86*var(--power))}to{opacity:0}}
@keyframes assemble{0%{transform:translate(calc(var(--x)*96%),calc(var(--y)*96%));opacity:.05}42%{opacity:var(--power)}100%{transform:translate(0,0);opacity:0}}
@keyframes core-trace{from{transform:translate(calc(var(--x)*9%),calc(var(--y)*9%));opacity:calc(.17*var(--power))}to{transform:translate(calc(var(--x)*30%),calc(var(--y)*30%));opacity:calc(.34*var(--power))}}
@keyframes core-idle{from{opacity:calc(.08*var(--power))}to{opacity:calc(.24*var(--power))}}
@keyframes load-shade{0%,100%{opacity:calc(.36*var(--power))}24%{opacity:calc(.1*var(--power))}32%,92%{opacity:calc(.36*var(--power))}}
@keyframes load-ray{0%{transform:translate(calc(var(--x)*96%),calc(var(--y)*96%));opacity:0}4%{opacity:var(--power)}23%{transform:translate(calc(var(--x)*6%),calc(var(--y)*6%));opacity:calc(.55*var(--power))}25%,100%{opacity:0}}
@keyframes inward{0%{transform:translate(calc(var(--x)*150%),calc(var(--y)*150%));opacity:0}10%{opacity:calc(.82*var(--power))}90%{opacity:calc(.7*var(--power))}100%{transform:translate(0,0);opacity:0}}
@keyframes core-hit{0%,100%{opacity:calc(.13*var(--power))}45%{opacity:calc(.55*var(--power))}}
@keyframes reply-ray{0%{transform:translate(calc(var(--x)*8%),calc(var(--y)*8%));opacity:calc(.10*var(--power))}12%{transform:translate(calc(var(--x)*48%),calc(var(--y)*48%));opacity:var(--power)}24%{transform:translate(calc(var(--x)*19%),calc(var(--y)*19%));opacity:0}25%,100%{opacity:0}}
@keyframes core-reply{0%,64%,100%{opacity:calc(.11*var(--power))}81%{opacity:calc(.6*var(--power))}}
@keyframes outward{0%{transform:translate(calc(var(--x)*5%),calc(var(--y)*5%));opacity:0}9%{opacity:var(--power)}74%{opacity:calc(.55*var(--power))}100%{transform:translate(calc(var(--x)*149%),calc(var(--y)*149%));opacity:0}}
@keyframes core-kick{from{opacity:calc(.63*var(--power))}40%,100%{opacity:calc(.12*var(--power))}}
@keyframes measure-light{from{transform:translate(calc(var(--x)*18%),calc(var(--y)*18%));opacity:calc(.24*var(--power))}to{transform:translate(calc(var(--x)*52%),calc(var(--y)*52%));opacity:calc(.75*var(--power))}}
@keyframes complete-ray{0%{transform:translate(0,0);opacity:var(--power)}84%{opacity:calc(.57*var(--power))}100%{transform:translate(calc(var(--x)*123%),calc(var(--y)*123%));opacity:0}}
@keyframes core-ready{0%{opacity:calc(.8*var(--power))}100%{opacity:calc(.10*var(--power))}}
@keyframes extinguish{from{opacity:0}to{opacity:calc(.62*var(--power))}}
@keyframes interrupted-ray{0%{transform:translate(0,0);opacity:var(--power)}36%{transform:translate(calc(var(--x)*42%),calc(var(--y)*42%));opacity:var(--power)}75%,100%{transform:translate(calc(var(--x)*42%),calc(var(--y)*42%));opacity:0}}
@keyframes core-fail{from{opacity:calc(.63*var(--power))}to{opacity:calc(.17*var(--power))}}
/* Compact marks keep the state treatment without rendering all packets. */
.compact .packet{inset:27%}
.compact[data-state=idle] .sector .packet{display:none}
.compact[data-state=idle] .heart{animation:none}
.compact .sector{mask-image:none}
.sigil.still .light-rig *,:global(html.no-motion) .sigil .light-rig *{animation:none!important;transition:none!important}
:global(html.paused) .sigil .light-rig *{animation-play-state:paused!important}
.sigil.still[data-state=tuning] .phasePair .pa,:global(html.no-motion) .sigil[data-state=tuning] .phasePair .pa{opacity:calc(.35*var(--power));transform:translate(calc(var(--x)*35%),calc(var(--y)*35%))}
.sigil.still:is([data-state=loading],[data-state=prefill],[data-state=decode],[data-state=reasoning]) .pa,:global(html.no-motion) .sigil:is([data-state=loading],[data-state=prefill],[data-state=decode],[data-state=reasoning]) .pa{opacity:calc(.3*var(--power))}
.sigil.still[data-state=error] .shade,:global(html.no-motion) .sigil[data-state=error] .shade{opacity:calc(.62*var(--power))}
@media(prefers-reduced-motion:reduce){.sigil .light-rig *{animation:none!important;transition:none!important}.sigil:is([data-state=loading],[data-state=prefill],[data-state=decode],[data-state=reasoning]) .pa{opacity:calc(.3*var(--power))}.sigil[data-state=tuning] .phasePair .pa{opacity:calc(.35*var(--power));transform:translate(calc(var(--x)*35%),calc(var(--y)*35%))}.sigil[data-state=error] .shade{opacity:calc(.62*var(--power))}}
</style>
