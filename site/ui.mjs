import {analyze} from './inference.mjs';
const $=id=>document.getElementById(id);
function add(parent,tag,text,cls){const node=document.createElement(tag);node.textContent=text;if(cls)node.className=cls;parent.append(node);return node}
function stat(parent,label,value){const box=add(parent,'div','','stat');add(box,'small',label);add(box,'div',value,'value');return box}
function bar(parent,label,value){add(parent,'small',label);const b=add(parent,'div','','bar');const f=add(b,'div','','fill');f.style.width=Math.max(0,Math.min(100,value))+'%'}
function error(e){$('output').replaceChildren();add($('output'),'p',e.message,'error')}
async function load(){const response=await fetch('./model.json');if(!response.ok)throw Error('Model unavailable. Check the training and deployment workflow.');return response.json()}
const pct=x=>(100*x).toFixed(2)+'%';

let model;
async function init(){try{model=await load();$('source').textContent='NASA C-MAPSS FD001 • browser inference';for(const f of model.features){let l=add($('fields'),'label',f.replaceAll('_',' '));let i=document.createElement('input');i.type='number';i.step='any';i.required=true;i.name=f;i.value=String(model.example[f]);l.append(i)}const m=model.metrics;stat($('stats'),'Test MAE',m.test_mae_cycles.toFixed(2)+' cycles');stat($('stats'),'Median baseline',m.test_baseline_mae_cycles.toFixed(2)+' cycles');stat($('stats'),'Benchmark readings',m.rows.toLocaleString());stat($('stats'),'Held-out engines',m.test_engines);$('algorithm').textContent=m.selected_model.replaceAll('_',' ')+' · RMSE '+m.test_rmse_cycles.toFixed(2)+' cycles';$('submit').disabled=false;$('reset').disabled=false}catch(e){error(e)}}
$('reset').addEventListener('click',()=>{for(const f of model.features)$('form').elements.namedItem(f).value=String(model.example[f])});
$('form').addEventListener('submit',e=>{e.preventDefault();try{const x=model.features.map(f=>{const s=e.target.elements.namedItem(f).value;return s.trim()===''?NaN:Number(s)});const d=analyze(model,x),o=$('output');o.replaceChildren();stat(o,'Estimated remaining life',d.rul.toFixed(1)+' cycles');add(o,'p','Illustrative risk: '+(d.rul<=30?'High':d.rul<=60?'Watch':'Lower'));add(o,'p','Early-life sensor outlier: '+(d.score<0?'Yes':'No')+' · score '+d.score.toFixed(4));add(o,'h3','Baseline sensitivity');for(const f of d.sensitivity)add(o,'p',f.feature+' · '+(f.delta>=0?'+':'')+f.delta.toFixed(2)+' cycles');add(o,'small','Sensitivity is not a causal explanation; risk thresholds are illustrative.')}catch(e){error(e)}});init();
