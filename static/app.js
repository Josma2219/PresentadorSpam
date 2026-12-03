'use strict';
const $=s=>document.querySelector(s);
let runId=null,state=null,view=-1,paused=false,advancing=false,pollTimer=null,nextTimer=null,countdownTimer=null;
const titles=Array.from(document.querySelectorAll('.step-link')).map(b=>b.children[1].textContent);
const colors=['#176d6a','#e3b53d','#849caa'];
function esc(v){return String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function number(v){return typeof v==='number'?v.toLocaleString('es-CR'):esc(v);}
function percent(v){return (v*100).toLocaleString('es-CR',{minimumFractionDigits:2,maximumFractionDigits:2})+' %';}
async function api(url,options={}){const r=await fetch(url,options);let data;try{data=await r.json();}catch{throw Error('El servidor devolvió una respuesta inesperada. Revisá la terminal.');}if(!r.ok)throw Error(data.error||'No se pudo completar la solicitud.');return data;}
function post(url,data={}){return api(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});}
function table(rows,percentage=false){
 if(!rows?.length)return '';
 const keys=Object.keys(rows[0]);
 const highest=percentage?Object.fromEntries(keys.filter(k=>k!=='Modelo').map(k=>[k,Math.max(...rows.map(r=>r[k]))])):{};
 return '<div class="table-wrap"><table class="data-table'+(percentage?' metrics-table':'')+'"><thead><tr>'+keys.map(k=>'<th scope="col">'+esc(k)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+keys.map(k=>{
  const best=percentage&&k!=='Modelo'&&r[k]===highest[k];
  return '<td'+(best?' class="metric-best" title="Mejor resultado de esta métrica"':'')+'>'+((percentage&&k!=='Modelo')?percent(r[k]):esc(r[k]))+'</td>';
 }).join('')+'</tr>').join('')+'</tbody></table></div>';
}
function stats(cards){
 return '<div class="stat-grid">'+cards.map((c,i)=>{
  const count=typeof c.value==='number'&&Number.isInteger(c.value)&&c.value>=0;
  return '<div class="stat'+(!count&&String(c.value).length>8?' stat-text':'')+'"><span class="stat-index" aria-hidden="true">'+String(i+1).padStart(2,'0')+'</span><strong>'+(count?'<span class="counter-visual" aria-hidden="true" data-count="'+c.value+'">'+number(c.value)+'</span><span class="visually-hidden">'+number(c.value)+'</span>':number(c.value))+'</strong><small>'+esc(c.label)+'</small></div>';
 }).join('')+'</div>';
}
function legend(labels,cs=colors){return '<div class="chart-legend">'+labels.map((s,i)=>'<span><i style="background:'+cs[i]+'"></i>'+esc(s)+'</span>').join('')+'</div>';}
function sample(label,text){return '<div class="sample"><span class="label">'+esc(label)+'</span><p>'+esc(text)+'</p></div>';}
function svg(inner,w=540,h=250){return '<svg class="chart" role="img" aria-label="Gráfica de resultados" viewBox="0 0 '+w+' '+h+'">'+inner+'</svg>';}
function distribution(counts){const entries=Object.entries(counts),max=Math.max(...entries.map(e=>e[1]));let s='';entries.forEach(([label,n],i)=>{let y=35+i*60;let width=350*n/max;s+='<text x="0" y="'+(y+17)+'">'+esc(label==='ham'?'Legítimos':'Spam')+'</text><rect class="chart-bar bar-horizontal" x="85" y="'+y+'" width="'+width+'" height="25" rx="4" fill="'+colors[i]+'"/><text x="'+(95+width)+'" y="'+(y+17)+'">'+number(n)+'</text>';});return svg(s,540,155);}
function curve(history,best){const train=history.entrenamiento,val=history.validacion;if(!train.length)return '';const w=540,h=245,left=42,top=18,pw=470,ph=170,n=train.length,max=Math.max(...train,...val,.01)*1.1;let s='';for(let i=0;i<5;i++){let y=top+ph*i/4;s+='<line class="grid" x1="'+left+'" y1="'+y+'" x2="'+(left+pw)+'" y2="'+y+'"/><text x="3" y="'+(y+4)+'">'+(max*(1-i/4)).toFixed(2)+'</text>';}[train,val].forEach((series,j)=>{s+='<polyline class="chart-curve" fill="none" stroke="'+colors[j]+'" stroke-width="2.5" points="'+series.map((v,i)=>(left+i*pw/Math.max(n-1,1))+','+(top+ph-v/max*ph)).join(' ')+'"/>';});if(best){let x=left+(best-1)*pw/Math.max(n-1,1);s+='<line x1="'+x+'" y1="'+top+'" x2="'+x+'" y2="'+(top+ph)+'" stroke="#879594" stroke-dasharray="5 4"/>';}[1,Math.ceil(n/2),n].filter((x,i,a)=>a.indexOf(x)===i).forEach(e=>{let x=left+(e-1)*pw/Math.max(n-1,1);s+='<text text-anchor="middle" x="'+x+'" y="215">'+e+'</text>';});s+='<text x="250" y="239">Época</text>';return svg(s,w,h)+legend(['Entrenamiento','Validación']);}
function metricChart(metrics){let s='';const keys=['Exactitud','Precisión spam','Recall spam'],left=40,ph=160,top=25;for(let v=0;v<=100;v+=25){let y=top+ph*(1-v/100);s+='<line class="grid" x1="35" y1="'+y+'" x2="515" y2="'+y+'"/><text x="0" y="'+(y+4)+'">'+v+'</text>';}metrics.forEach((r,i)=>{keys.forEach((k,j)=>{const x=75+i*250+j*48,height=r[k]*ph;s+='<rect class="chart-bar bar-vertical" x="'+x+'" y="'+(top+ph-height)+'" width="35" height="'+height+'" rx="3" fill="'+colors[j]+'"/><text text-anchor="middle" x="'+(x+17.5)+'" y="'+(top+ph-height-8)+'">'+(r[k]*100).toFixed(1)+'</text>';});s+='<text text-anchor="middle" x="'+(140+i*250)+'" y="210">'+esc(r.Modelo)+'</text>';});return svg(s,550,230)+legend(keys);}
function matrices(ms){return '<div class="matrices">'+Object.entries(ms).map(([name,m])=>'<div><div class="matrix-title">'+esc(name)+'</div><div class="matrix"><div></div><div>Ham</div><div>Spam</div><div>Ham</div><div class="cell correct">'+m[0][0]+'</div><div class="cell wrong">'+m[0][1]+'</div><div>Spam</div><div class="cell wrong">'+m[1][0]+'</div><div class="cell correct">'+m[1][1]+'</div></div><p class="matrix-caption">Filas: clase real · Columnas: predicción</p></div>').join('')+'</div>';}
function predictionForm(){return '<form class="message-form" id="message-form"><p class="eyebrow">DE LA TEORÍA A LA PRÁCTICA</p><h3>Ahora, tu propio mensaje.</h3><p>Los modelos ya están entrenados. Podés escribir en español o inglés. Las métricas globales no demuestran el rendimiento de cada idioma por separado.</p><label for="message" class="visually-hidden">Mensaje para clasificar</label><textarea id="message" maxlength="10000" placeholder="Escribí o pegá un mensaje aquí…" required></textarea><div class="demo-buttons"><button type="button" data-example="spam">Usar ejemplo de premio</button><button type="button" data-example="ham">Usar ejemplo cotidiano</button></div><button type="submit" class="btn btn-gold" id="predict-button">Clasificar mensaje →</button><div id="prediction-error" class="error" role="alert"></div><div id="prediction-results" aria-live="polite"></div></form>';}
function renderResult(panel){const r=panel.result;if(r.closing){renderClosing(r);return;}let html='';if(r.cards)html+=stats(r.cards);if(r.distribution)html+=distribution(r.distribution);if(r.samples)html+='<p class="sample-label">ALGUNOS MENSAJES DEL DATASET</p>'+r.samples.map(s=>sample(s.label,s.message)).join('');if(r.before)html+=sample('TEXTO ORIGINAL',r.before)+sample('TEXTO NORMALIZADO',r.after);if(r.split){const total=r.split.reduce((a,b)=>a+b,0);html+='<div class="bar-track">'+r.split.map((v,i)=>'<div style="width:'+(v/total*100)+'%;background:'+colors[i]+'"></div>').join('')+'</div>'+legend(['Entrenamiento · 68 %','Validación · 12 %','Prueba · 20 %']);}if(r.example)html+=sample('MENSAJE REPRESENTADO',r.example);if(r.table)html+=table(r.table);if(r.history)html+=curve(r.history,r.best);if(r.metrics)html+=table(r.metrics,true)+metricChart(r.metrics)+'<div class="formula"><strong>Referencia: siempre ham</strong> · Exactitud '+percent(r.baseline)+'<br>Exactitud = aciertos / total<br>Precisión spam = spam correcto / alertas de spam<br>Recall spam = spam correcto / spam real</div>'+matrices(r.matrices)+errorChart(r.matrices);if(r.winners)html+='<h3 class="result-section-title">Mejor modelo por métrica</h3>'+winnerCards(r.winners);if(r.observations)html+='<ul class="observations">'+r.observations.map(v=>'<li>'+esc(v)+'</li>').join('')+'</ul><p class="sample-label">QUÉ PODEMOS CONCLUIR Y QUÉ NO</p><ul class="limits">'+r.limits.map(v=>'<li>'+esc(v)+'</li>').join('')+'</ul>';if(r.note)html+='<p class="result-note">'+esc(r.note)+'</p>';if(panel.index===7)html+=predictionForm();$('#stage-results').innerHTML=html;enhanceVisuals($('#stage-results'));if(panel.index===7)bindPredict();}
function cancelSchedule(){clearTimeout(nextTimer);clearInterval(countdownTimer);nextTimer=null;}
function controls(){if(!state)return;const running=state.busy||advancing;$('#back').disabled=view<=0;$('#next').disabled=running||view>=titles.length-1||!!state.error;$('#next').textContent=view<state.completed?'Ver siguiente →':'Continuar →';$('#pause').textContent=paused?'Reanudar avance':'Pausar avance';document.querySelectorAll('.step-link').forEach((b,i)=>{b.disabled=i>state.completed;b.classList.toggle('active',i===view);b.classList.toggle('done',i<=state.completed);if(i===view)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current');b.querySelector('.step-check').textContent=i<=state.completed?'✓':'';});$('#step-count').textContent=String(Math.max(view+1,1)).padStart(2,'0')+' / '+String(titles.length).padStart(2,'0');$('#progress').style.width=((state.completed+1)/titles.length*100)+'%';$('.stage-shell').classList.toggle('is-working',running);decorateStage();}
async function showPanel(i){cancelSchedule();view=i;const p=state.panels[i];if(!p)return;$('#stage-kicker').textContent='ETAPA '+String(i+1).padStart(2,'0')+' · '+(state.mode==='saved'?'RESULTADOS GUARDADOS':'EJECUCIÓN REAL');$('#stage-title').textContent=p.title;$('#stage-description').textContent=p.description;$('#result-status').textContent='Completado';$('#result-status').className='tag';setClosing(i>=8);renderResult(p);try{const code=await api('/api/code/'+i);if(view===i){ $('#code-content').innerHTML=code.code_html;showReference(code); }}catch(e){$('#stage-error').textContent=e.message;}controls();$('#activity').textContent=state.busy?'Otra etapa está ejecutándose…':'Etapa completada';$('#navigation-hint').textContent=i===titles.length-1?'Presentación completa. Podés volver al análisis de mensajes en la etapa 08.':i===8?'Continuá para ver las recomendaciones.':i===7?'Podés analizar mensajes y continuar al cierre del proyecto.':'Podés detenerte a explicar el código y los resultados.';}
function schedule(){cancelSchedule();if(paused||!$('#auto').checked||state.busy||advancing||state.error||view!==state.completed||view>=titles.length-1)return;let seconds=8;$('#navigation-hint').textContent='Siguiente etapa en '+seconds+' s. Podés pausar para explicar.';countdownTimer=setInterval(()=>{seconds--;$('#navigation-hint').textContent='Siguiente etapa en '+seconds+' s. Podés pausar para explicar.';},1000);nextTimer=setTimeout(()=>{cancelSchedule();advance();},8000);}
async function advance(){if(advancing||state?.busy)return;cancelSchedule();if(state&&view<state.completed){await showPanel(view+1);schedule();return;}advancing=true;controls();try{const p=await post('/api/runs/'+runId+'/advance');view=p.index;$('#stage-kicker').textContent='ETAPA '+String(view+1).padStart(2,'0')+' · '+(state.mode==='saved'?'RESULTADOS GUARDADOS':'EJECUCIÓN REAL');$('#stage-title').textContent=p.title;$('#stage-description').textContent=p.description;$('#code-content').innerHTML=p.code_html;showReference(p);setClosing(view>=8);$('#result-status').textContent=state.mode==='saved'?'Recuperando':'En ejecución';$('#result-status').className='tag working';$('#stage-results').innerHTML='<div class="loading-state"><span class="spinner"></span>'+esc(view===5?'Entrenando la red; las épocas aparecerán aquí.':'Ejecutando '+p.title.toLowerCase()+'…')+'</div>';$('#activity').textContent=state.mode==='saved'?'Mostrando una ejecución anterior':'Python está ejecutando la etapa';$('#navigation-hint').textContent='La pausa detiene el avance entre etapas; esta operación terminará normalmente.';state.busy=true;controls();await poll();}catch(e){$('#stage-error').textContent=e.message;paused=true;}finally{advancing=false;controls();}}
let epochCount=-1;
function liveEpochs(es){if(view!==5||!es.length||epochCount===es.length)return;epochCount=es.length;const last=es.at(-1);$('#stage-results').innerHTML='<div class="architecture"><div><strong>5.000</strong>características</div>→<div><strong>32</strong>neuronas</div>→<div><strong>16</strong>neuronas</div>→<div><strong>0 / 1</strong>clase</div></div>'+stats([{label:'Época actual',value:last.epoch},{label:'Mejor época hasta ahora',value:last.best},{label:'Máximo',value:80}])+curve({entrenamiento:es.map(e=>e.train),validacion:es.map(e=>e.validation)},last.best)+'<div class="epoch-live">'+es.slice(-5).map(e=>'Época '+e.epoch+' · entrenamiento '+e.train.toFixed(4)+' · validación '+e.validation.toFixed(4)).join('<br>')+'</div>';}
async function poll(){clearTimeout(pollTimer);try{const next=await api('/api/runs/'+runId);const old=state?.completed??-1;state=next;if(state.error){cancelSchedule();$('#stage-error').textContent=state.error;$('#activity').textContent='La ejecución se detuvo';$('#result-status').textContent='Error';paused=true;controls();return;}if(state.completed>old){await showPanel(state.completed);advancing=false;schedule();}else if(state.busy)liveEpochs(state.epochs);controls();if(state.busy)pollTimer=setTimeout(poll,350);}catch(e){$('#stage-error').textContent=e.message;$('#activity').textContent='No se pudo consultar el progreso';paused=true;state.busy=false;controls();}}
async function start(mode){$('#cover-error').textContent='';$('#start').disabled=true;$('#saved').disabled=true;try{const r=await post('/api/runs',{mode});runId=r.id;state={completed:-1,panels:[],busy:false,error:null,mode};view=-1;decoratedView=-1;paused=false;epochCount=-1;$('#cover').hidden=true;$('#presentation').hidden=false;$('#mode-label').textContent=mode==='saved'?'Ejecución anterior':'Ejecución real';$('#run-date').textContent=new Date(r.date).toLocaleString('es-CR');$('#stage-error').textContent='';await advance();}catch(e){$('#cover-error').textContent=e.message;}finally{$('#start').disabled=false;$('#saved').disabled=false;}}
function bindPredict(){document.querySelectorAll('[data-example]').forEach(b=>b.onclick=()=>{$('#message').value=b.dataset.example==='spam'?'¡Felicidades! Has ganado un premio de $5000. Reclama tu recompensa ahora.':'Hola, mañana tenemos que reunirnos para terminar el proyecto de la universidad.';});$('#message-form').onsubmit=async e=>{e.preventDefault();$('#prediction-error').textContent='';$('#prediction-results').innerHTML='';$('#predict-button').disabled=true;$('#predict-button').textContent='Clasificando…';try{const r=await post('/api/runs/'+runId+'/predict',{message:$('#message').value});$('#prediction-results').innerHTML='<div class="prediction-grid">'+r.predictions.map(p=>'<div class="prediction '+p.Clasificación.toLowerCase()+'"><small>'+esc(p.Modelo)+'</small><strong>'+esc(p.Clasificación==='Ham'?'Legítimo':'Spam')+'</strong></div>').join('')+'</div>'+'<p class="comparison-note" role="status">'+esc(r.comparison)+'</p>'+sample('TEXTO NORMALIZADO',r.normalized);enhanceVisuals($('#prediction-results'));}catch(e){$('#prediction-error').textContent=e.message;}finally{$('#predict-button').disabled=false;$('#predict-button').textContent='Clasificar mensaje →';}};}
$('#start').onclick=()=>start('live');$('#saved').onclick=()=>start('saved');$('#next').onclick=()=>advance();$('#back').onclick=async()=>{paused=true;await showPanel(view-1);controls();};$('#pause').onclick=()=>{paused=!paused;controls();if(paused){cancelSchedule();$('#navigation-hint').textContent='Avance pausado. Podés explicar o continuar manualmente.';}else schedule();};$('#auto').onchange=()=>{if($('#auto').checked)schedule();else{cancelSchedule();$('#navigation-hint').textContent='Modo manual: presioná Continuar cuando estés listo.';}};document.querySelectorAll('.step-link').forEach(b=>b.onclick=async()=>{paused=true;await showPanel(Number(b.dataset.step));controls();});$('#toggle-code').onclick=()=>{const hidden=!$('#code-content').hidden;$('#code-content').hidden=hidden;$('#toggle-code').textContent=hidden?'Mostrar':'Ocultar';$('#toggle-code').setAttribute('aria-expanded',String(!hidden));};$('#fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{}};$('#home').onclick=()=>{if(state?.busy){$('#stage-error').textContent='Esperá a que termine la etapa actual antes de volver a la portada.';return;}cancelSchedule();clearTimeout(pollTimer);$('#presentation').hidden=true;$('#cover').hidden=false;};

function showReference(data){
 const cells=data.cells||[];
 $('#cell-reference').innerHTML=cells.length?'<p class="primary-cell">CELDA '+cells[0].celda+': '+esc(cells[0].titulo)+'</p>'+(cells.length>1?'<details><summary>Otras celdas relacionadas: '+cells.slice(1).map(c=>c.celda).join(', ')+'</summary>'+cells.slice(1).map(c=>'<p class="related-cell">CELDA '+c.celda+': '+esc(c.titulo)+'</p>').join('')+'</details>':'')+'<small>'+esc(data.source_note)+'</small>':'';
}
function setClosing(closing){
 $('.stage-shell').classList.toggle('closing-stage',closing);
 $('.code-panel').hidden=closing;
 $('.stage-heading').hidden=closing;
 $('.results-panel > .panel-heading').hidden=closing;
}
function renderClosing(r){
 const conclusions=r.kind==='conclusions';
 const title=conclusions?'Conclusiones':'Recomendaciones';
 const subtitle=conclusions?'Lo que logramos':'Cómo seguir mejorando';
 $('#stage-results').innerHTML='<section class="closing-slide" aria-label="'+title+'">'+
 '<header class="closing-brand"><img src="/static/img/uia-plantilla.png" alt="Universidad Internacional de las Américas"><span>UNIVERSIDAD INTERNACIONAL DE LAS AMÉRICAS<br>INTELIGENCIA ARTIFICIAL APLICADA · GRUPO 4</span></header>'+
 '<p class="closing-eyebrow">CIERRE DEL PROYECTO</p><h1>'+title+'</h1>'+
 '<div class="closing-columns single-slide"><section><h2>'+subtitle+'</h2><ol>'+r.items.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ol></section></div>'+
 '<footer>Detección de spam mediante PLN y redes neuronales · Resultados de esta ejecución</footer></section>';enhanceVisuals($('#stage-results'));
}


// Presentación visual: solo transforma la representación de los resultados recibidos.
function winnerCards(rows){
 return '<div class="winner-grid">'+rows.map((r,i)=>'<div class="winner-card"><span class="winner-number" aria-hidden="true">0'+(i+1)+'</span><small>'+esc(r['Métrica'])+'</small><strong>'+esc(r['Mejor resultado'])+'</strong><span class="winner-value">'+esc(r.Valor)+'</span></div>').join('')+'</div>';
}
function errorChart(ms){
 if(!ms)return '';
 const rows=Object.entries(ms);
 const max=Math.max(1,...rows.flatMap(([,m])=>[m[0][1],m[1][0]]));
 const ceiling=Math.max(10,Math.ceil(max/10)*10);
 const left=140,width=360,height=rows.length*118+40;
 let inner='';
 rows.forEach(([name,m],i)=>{
  const y=i*118+22;
  inner+='<text class="chart-model" x="0" y="'+y+'">'+esc(name)+'</text>';
  [['Falsas alarmas',m[0][1],'#b88632'],['Spam omitidos',m[1][0],'#b76652']].forEach(([label,value,color],j)=>{
   const top=y+13+j*34,bar=width*value/ceiling;
   inner+='<text x="0" y="'+(top+14)+'">'+label+'</text><rect x="'+left+'" y="'+top+'" width="'+width+'" height="19" rx="4" fill="#eef1ed"/><rect class="chart-bar bar-horizontal" x="'+left+'" y="'+top+'" width="'+bar+'" height="19" rx="4" fill="'+color+'"/><text class="chart-value" x="'+(left+bar+9)+'" y="'+(top+14)+'">'+value+'</text>';
  });
 });
 const bottom=rows.length*118+5;
 [0,1,2,3].forEach(i=>{inner+='<text text-anchor="middle" x="'+(left+width*i/3)+'" y="'+bottom+'">'+(ceiling*i/3).toLocaleString('es-CR',{maximumFractionDigits:1})+'</text>';});
 inner+='<text text-anchor="middle" x="'+(left+width/2)+'" y="'+(bottom+24)+'">Cantidad de mensajes</text>';
 return '<section class="error-comparison"><h3 class="result-section-title">Los errores, frente a frente</h3>'+svg(inner,570,height)+'</section>';
}
let decoratedView=-1;
const reducedMotion=window.matchMedia('(prefers-reduced-motion: reduce)');
function decorateStage(){
 const heading=$('.stage-heading');
 heading.dataset.step=String(Math.max(view+1,1)).padStart(2,'0');
 if(view===decoratedView||view<0)return;
 decoratedView=view;
 if(!reducedMotion.matches&&view<8&&typeof heading.animate==='function'){
  heading.animate([{opacity:0,transform:'translateY(10px)'},{opacity:1,transform:'translateY(0)'}],{duration:380,easing:'cubic-bezier(.2,.7,.2,1)'});
 }
}
function animateCounter(el){
 const value=Number(el.dataset.count),final=number(value),started=performance.now();
 if(!Number.isFinite(value))return;
 function tick(now){
  if(!el.isConnected)return;
  const progress=Math.min(1,(now-started)/720),eased=1-Math.pow(1-progress,3);
  el.textContent=progress===1?final:number(Math.round(value*eased));
  if(progress<1&&!reducedMotion.matches)requestAnimationFrame(tick);else el.textContent=final;
 }
 requestAnimationFrame(tick);
}
function revealVisual(el){
 if(reducedMotion.matches||!el.isConnected)return;
 if(el.matches('[data-count]')){animateCounter(el);return;}
 if(typeof el.animate!=='function')return;
 if(el.matches('.chart-bar')){
  el.animate([{transform:el.classList.contains('bar-horizontal')?'scaleX(0)':'scaleY(0)'},{transform:'scale(1)'}],{duration:650,easing:'cubic-bezier(.16,1,.3,1)'});
 }else if(el.matches('.chart-curve')&&typeof el.getTotalLength==='function'){
  const length=el.getTotalLength();
  if(length>0)el.animate([{strokeDasharray:length+' '+length,strokeDashoffset:length},{strokeDasharray:length+' '+length,strokeDashoffset:0}],{duration:850,easing:'ease-out'});
 }
}
const visualObserver='IntersectionObserver' in window?new IntersectionObserver(entries=>{
 for(const entry of entries)if(entry.isIntersecting){visualObserver.unobserve(entry.target);revealVisual(entry.target);}
},{threshold:.15}):null;
function enhanceVisuals(root){
 if(!root)return;
 if(root.id==='stage-results'&&visualObserver)visualObserver.disconnect();
 if(!reducedMotion.matches&&typeof root.animate==='function'){
  Array.from(root.children).slice(0,12).forEach((el,i)=>el.animate([{opacity:0,transform:'translateY(8px)'},{opacity:1,transform:'translateY(0)'}],{duration:350,delay:Math.min(i*35,210),easing:'cubic-bezier(.2,.7,.2,1)',fill:'backwards'}));
 }
 root.querySelectorAll('[data-count],.chart-bar,.chart-curve').forEach(el=>{
  if(reducedMotion.matches)return;
  if(visualObserver)visualObserver.observe(el);else revealVisual(el);
 });
}
