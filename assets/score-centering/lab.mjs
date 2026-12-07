const $ = id => document.getElementById(id);
const inputs = ['trainer', 'sampler', 'offset'];
function update() {
  const [p,q,c] = inputs.map(id => Number($(id).value));
  const ra = c+1, rb = c-1;
  const mean = q*ra+(1-q)*rb;
  const values = {naive:q*ra-p*mean, sc:2*q*(1-q), is:2*p*(1-p)};
  $('trainer-value').value=p.toFixed(2);
  $('sampler-value').value=q.toFixed(2);
  $('offset-value').value=c.toFixed(1);
  $('reward-a').textContent=ra.toFixed(1);
  $('reward-b').textContent=rb.toFixed(1);
  for(const [key,value] of Object.entries(values)) {
    $(key+'-value').value=(value>=0?'+':'')+value.toFixed(3);
    const bar=$(key+'-bar');
    bar.style.left=(value>=0?50:50+10*value)+'%';
    bar.style.width=Math.abs(value)*10+'%';
  }
  const drift=mean*(q-p);
  $('finding').textContent=Math.abs(q-p)<1e-10
    ? 'p = q：普通更新、SC、完整 IS 在此例中重合；公共奖励不会产生额外期望推力。'
    : '普通更新 = SC + 漂移 '+(drift>=0?'+':'')+drift.toFixed(3)+'。改变公共奖励只改变普通更新；SC 与 IS 各自保持不变，但两者一般不相等。';
}
inputs.forEach(id=>$(id).addEventListener('input',update));
$('on-policy').addEventListener('click',()=>{$('sampler').value=$('trainer').value;update();});
$('shift').addEventListener('click',()=>{$('offset').value=5;update();});
$('reset').addEventListener('click',()=>{[.5,.7,0].forEach((v,i)=>$(inputs[i]).value=v);update();});
update();
