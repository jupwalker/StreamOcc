'use strict';
function setupFocus(){
  const choices=$('choices');
  function select(i){
    Array.from(choices.children).forEach((tab,k)=>tab.setAttribute('aria-pressed',String(k===i)));
    cards.length=0;
    $('scenes').replaceChildren();
    createScene(samples[i],i);
    seek(Number(slider.value));
  }
  samples.forEach((_,i)=>{
    const tab=document.createElement('button');
    tab.textContent=i+1;
    tab.setAttribute('aria-label','Scene '+(i+1));
    tab.onclick=()=>select(i);
    choices.append(tab);
  });
  $('sampling').after(document.querySelector('.key'));
  select(0);
}
