const tabs=[...document.querySelectorAll('[data-panel]')];
function selectPanel(name){
  for(const tab of tabs){const active=tab.dataset.panel===name;tab.setAttribute('aria-selected',active);tab.tabIndex=active?0:-1;document.getElementById('panel-'+tab.dataset.panel).hidden=!active;}
}
for(const [i,tab] of tabs.entries()){
  tab.onclick=()=>selectPanel(tab.dataset.panel);
  tab.onkeydown=e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;e.preventDefault();const next=e.key==='Home'?0:e.key==='End'?tabs.length-1:(i+(e.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;selectPanel(tabs[next].dataset.panel);tabs[next].focus();};
}
document.addEventListener('inspector-organ',()=>selectPanel('organs'));
selectPanel('organs');

let columns='three';
try{const saved=localStorage.getItem('m10-columns');if(['auto','two','three'].includes(saved))columns=saved;}catch{}
document.documentElement.dataset.columns=columns;
window.dispatchEvent(new Event('resize'));

const charts=document.querySelector('.analysis .charts');
const cards=[...charts.children];
const chartKeys=['area','transfer','section','vowels'];
let collapsed=[];
try {
  const saved=JSON.parse(localStorage.getItem('m10-collapsed-charts')||'[]');
  if(Array.isArray(saved))collapsed=chartKeys.filter(key=>saved.includes(key));
} catch {}
function applyChartLayout(){
  cards.forEach((card,i)=>{
    const closed=collapsed.includes(chartKeys[i]);
    card.classList.toggle('chart-folded',closed);
    card.querySelector('.chart-toggle').setAttribute('aria-expanded',String(!closed));
  });
  charts.style.setProperty('--chart-rows',chartKeys.map(key=>collapsed.includes(key)?'auto':'minmax(0,1fr)').join(' '));
  charts.style.setProperty('--chart-min-height',((4-collapsed.length)*162+collapsed.length*32)+'px');
  charts.toggleAttribute('data-all-folded',collapsed.length===cards.length);
}
cards.forEach((card,i)=>{
  const heading=card.querySelector('.chart-heading'),title=heading.querySelector('h3');
  const toggle=document.createElement('button');
  toggle.className='chart-toggle';toggle.type='button';
  toggle.append(...title.childNodes);title.append(toggle);
  toggle.onclick=()=>{
    const key=chartKeys[i];
    collapsed=collapsed.includes(key)?collapsed.filter(k=>k!==key):[...collapsed,key];
    applyChartLayout();
    try{localStorage.setItem('m10-collapsed-charts',JSON.stringify(collapsed));}catch{}
    window.dispatchEvent(new Event('resize'));
  };
  heading.onclick=event=>{if(!toggle.contains(event.target))toggle.click();};
});
applyChartLayout();
