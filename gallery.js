'use strict';
const $ = id => document.getElementById(id);
const zoom = $('zoom');
const fps=30, frameCount=3*fps+1, interval=1000/(fps*0.5);
const compact = !!$('choices');
const views = [
  ['rgb','Front RGB',15], ['ego','Front OCC',3],
  ['top','Dynamic 4D Gaussian',1],
  ['gt','Ground Truth',15], ['pred','StreamOcc (Ours)',3]
];
const cards = [];
let current = 0, revision = 0, enlarged = null, timer;
const buffer = new Map();

function detail(card, step) {
  const {key,sample,stride} = card;
  const tick = Math.floor(step / stride);
  const src = key === 'rgb' ? `trio/${sample.scene}/${tick}.jpg`
                           : `forecast/${sample.scene}/${key === 'ego' ? 'trio' : key === 'top' ? 'top30' : key}-${tick}.webp`;
  return {src};
}

function chooseCamera(view) {
  $('comparison').dataset.view=view;
  for(const button of $('angles').children) {
    button.setAttribute('aria-pressed',String(button.dataset.view===view));
  }
}
for(const button of $('angles').children) button.onclick=()=>chooseCamera(button.dataset.view);

function updateZoom() {
  if (!enlarged) return;
  const {image,title,sample,bev,key} = enlarged;
  const paired=key==='rgb'||key==='ego';
  $('paired').hidden=!paired;
  $('large').hidden=paired;
  if(paired){
    $('caption').textContent='Front Views';
    for(const id of ['rgb','ego']){
      const card=cards.find(c=>c.sample===sample && c.key===id);
      $(id+'-large').src=card.image.src;
    }
    return;
  }
  $('caption').textContent = title;
  $('large').classList.toggle('bev',bev);
  $('large').alt = image.alt;
  $('large').src = image.src;
}
function createScene(sample, index) {
  const scene = document.createElement('div');
  scene.className = 'scene';
  scene.setAttribute('role','group');
  scene.setAttribute('aria-label','Scene '+(index+1));
  scene.innerHTML = '<div class="frames"></div>';
  $('scenes').append(scene);
  const frames = scene.querySelector('.frames');
  const front = document.createElement('div');
  front.className='front';
  front.setAttribute('role','group');
  front.setAttribute('aria-label','Front views');
  front.innerHTML='<strong>Front Views</strong><div class="front-images"></div>';
  frames.append(front);
  views.forEach(([key,title,stride]) => {
    const button = document.createElement('button');
    const bev = ['gt','pred'].includes(key);
    button.dataset.key=key;
    button.className = 'frame'+(bev?' bev':'')+(key==='pred'?' ours':'');
    if (key==='rgb' || key==='ego') {
      button.className='front-image';
      button.setAttribute('aria-label','Enlarge '+title);
      button.innerHTML='<img alt="">';
      front.querySelector('.front-images').append(button);
    } else {
      button.innerHTML='<strong>'+title+'</strong><img alt="">';
      frames.append(button);
    }
    const image = button.querySelector('img');
    image.alt = title+' in scene '+(index+1);
    const card = {key,title,sample,stride,bev,image};
    button.onclick = () => {
      if (!card.image.hasAttribute('src')) return;
      enlarged=card;
      chooseCamera('all');
      updateZoom();
      zoom.showModal();
    };
    cards.push(card);
  });
}
if (!compact) samples.forEach(createScene);
$('close').onclick = () => zoom.close();
zoom.onclose = () => {
  enlarged=null;
};

function load(src) {
  if (!buffer.has(src)) {
    const img=new Image();
    img.src=src;
    const promise=img.decode().then(()=>img).catch(()=>{
      if(buffer.get(src)===promise) buffer.delete(src);
      return null;
    });
    buffer.set(src,promise);
  }
  return buffer.get(src);
}
// Decode only rows near the viewport in multi-scene galleries.
function visibleCards(all){
  const visible=new Set();
  for(const card of all){
    if(visible.has(card.sample)) continue;
    const row=card.image.closest('.scene');
    if(row.hidden) continue;
    const rect=row.getBoundingClientRect();
    if(rect.bottom>=-160 && rect.top<=innerHeight+160) visible.add(card.sample);
  }
  return all.filter(c=>visible.has(c.sample) || c.sample===enlarged?.sample);
}
async function seek(step, deadline=performance.now()) {
  clearTimeout(timer);
  const request=++revision;
  const active=compact ? cards : visibleCards(cards);
  const frame=active.map(c=>detail(c,step));
  const upcoming = new Set(frame.map(f=>f.src));
  for(let n=1;n<=3;n++) {
    active.forEach(c=>upcoming.add(detail(c,(step+n)%frameCount).src));
  }
  for(const url of buffer.keys()) if(!upcoming.has(url)) buffer.delete(url);
  upcoming.forEach(load);
  const images=await Promise.all(frame.map(f=>load(f.src)));
  if(request!==revision) return;
  if(images.includes(null)) {
    $('status').textContent='Could not load '+frame[images.indexOf(null)].src;
    return;
  }
  $('status').textContent='';
  active.forEach((c,i)=>{
    if(c.image!==images[i]) {
      images[i].alt=c.image.alt;
      c.image.replaceWith(images[i]);
      c.image=images[i];
    }
  });
  current=step;
  updateZoom();
  // Keep the half-speed loop on a running deadline to avoid timer drift.
  const now=performance.now();
  const next=Math.max(now-interval,deadline+interval);
  timer=setTimeout(()=>seek((step+1)%frameCount,next),next-now);
}
if($('bib')) $('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('bib').textContent);$('copy').textContent='Copied'}catch(e){$('copy').textContent='Select and copy the text below'}};
if (compact) setupFocus();
else {
  const rows=document.querySelectorAll('.scene');
  const observer=new IntersectionObserver(entries=>{
    if(entries.some(e=>e.isIntersecting)) seek(current);
  },{rootMargin:'150px 0px'});
  rows.forEach(row=>observer.observe(row));
  seek(0);
}
