import './app.css';
import { mount } from 'svelte';
import App from './App.svelte';
import { applyTheme, THEMES, type ThemeName } from './lib/tokens';

const saved = localStorage.getItem('rushes.theme') as ThemeName | null;
applyTheme(saved && saved in THEMES ? saved : 'signal');

mount(App, { target: document.getElementById('app')! });
