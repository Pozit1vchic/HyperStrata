import {defineConfig} from 'vite';
import {svelte} from '@sveltejs/vite-plugin-svelte';
export default defineConfig({base:'/console-assets/',plugins:[svelte()],build:{outDir:'../console-dist',emptyOutDir:true,assetsDir:'assets',assetsInlineLimit:0, target:'es2022', sourcemap:false}});
