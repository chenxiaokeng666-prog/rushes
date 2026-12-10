import './app.css';
import { mount } from 'svelte';
import App from './App.svelte';
import { applyTheme, savedTheme } from './lib/tokens';

applyTheme(savedTheme());

mount(App, { target: document.getElementById('app')! });
