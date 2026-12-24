<script lang="ts">import type {Snippet} from 'svelte';import {t} from './state';let {title,desc,tag='HYPERSTRATA / CONSOLE',actions}:{title:string;desc:string;tag?:string;actions?:Snippet}=$props();</script>
<div class="section-head"><div><span class="eyebrow">{tag}</span><h1>{$t(title)}</h1><p>{$t(desc)}</p></div>{#if actions}<div class="row">{@render actions()}</div>{/if}</div>
