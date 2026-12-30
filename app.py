import math, os, pickle
from pathlib import Path
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)
with open(Path(__file__).with_name("svm.pkl"), "rb") as f:
    model = pickle.load(f)

# name: (min, max). Category codes assume scikit-learn LabelEncoder (alphabetical).
LIMITS = {
    "Gender": (0, 1), "Married": (0, 1), "Dependents": (0, 3), "Education": (0, 1),
    "Self_Employed": (0, 1), "ApplicantIncome": (0, 100000),
    "CoapplicantIncome": (0, 50000), "LoanAmount": (1, 1000),
    "Loan_Amount_Term": (12, 480), "Credit_History": (0, 1), "Property_Area": (0, 2),
}

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sunset City Loans</title>
<link href="https://fonts.googleapis.com/css2?family=Anton&family=Barlow:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--ink:#000;--pink:#d4af37;--cream:#f6e7b4;--teal:#ffd700}
*{box-sizing:border-box;margin:0}body{background:var(--ink);color:var(--cream);font:16px Barlow,sans-serif}
header{height:260vh}.stage{position:sticky;top:0;height:100vh;overflow:hidden}
canvas{position:absolute;inset:0;width:100%;height:100%}
.title{position:relative;padding:7vh 6vw;animation:in 1s cubic-bezier(.2,.8,.2,1) both}
h1{font:clamp(64px,13vw,180px)/.92 Anton,Impact,sans-serif;text-transform:uppercase;transform:rotate(-3deg);background:linear-gradient(100deg,#8a6a16 20%,#fff3b0 45%,#d4af37 60%,#8a6a16 85%);background-size:250%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 5s linear infinite}
.title p{margin:28px 0;font-size:20px;font-weight:600;text-shadow:0 2px 6px #000}
.btn{display:inline-block;border:0;cursor:pointer;background:var(--cream);color:var(--ink);font:24px Anton,Impact,sans-serif;padding:12px 32px;clip-path:polygon(6% 0,100% 0,94% 100%,0 100%);transition:.2s;text-decoration:none}
.btn:hover,.btn:focus-visible{background:var(--teal);transform:scale(1.05)}
main{max-width:860px;margin:auto;padding:70px 20px}
h2{font:48px Anton,Impact,sans-serif;text-transform:uppercase;margin-bottom:24px}
form{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:18px}
label{display:grid;gap:6px;font-weight:600}
input,select{width:100%;padding:12px;font:inherit;background:#14110a;color:var(--cream);border:0;border-left:4px solid var(--pink)}
input:focus,select:focus{outline:2px solid var(--teal)}
form .btn{grid-column:1/-1}
#out{margin-top:36px;min-height:90px;text-align:center}
#out strong{display:inline-block;font:clamp(40px,8vw,76px) Anton,Impact,sans-serif;text-transform:uppercase;animation:slam .5s both}
@keyframes in{from{opacity:0;transform:translateX(-80px)}}
@keyframes slam{from{opacity:0;transform:scale(3) rotate(-8deg)}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;scroll-behavior:auto!important}}
html{scroll-behavior:smooth}

#intro{height:220vh}#intro header{position:sticky;top:0;height:100vh}#city{transform-origin:60% 60%}
#story{height:400vh}.stage{position:sticky;top:0;height:100vh;overflow:hidden}
.scene{position:absolute;inset:0;display:flex;align-items:flex-end;padding:8vh 6vw;overflow:hidden}
.scene i{position:absolute;inset:0;background:var(--bg) center/cover;filter:var(--f)}
.scene h2{position:relative;font-size:clamp(52px,11vw,150px);line-height:1;text-shadow:5px 5px 0 var(--ink)}
#wipe{position:fixed;inset:0;z-index:9;background:var(--pink);pointer-events:none;animation:wipe 1.2s .2s cubic-bezier(.8,0,.2,1) forwards}
@keyframes wipe{from{clip-path:polygon(0 0,130% 0,100% 100%,-30% 100%)}to{clip-path:polygon(130% 0,130% 0,100% 100%,100% 100%)}}
@media(prefers-reduced-motion:reduce){ #wipe{display:none}#intro{height:auto}#story{display:none}}
@keyframes shine{to{background-position:-250% 0}}
</style></head><body>
<div id="wipe"></div><section id="intro">
<header><div class="stage"><canvas id="city" aria-hidden="true"></canvas>
<div class="title"><h1>Sunset<br>City<br>Loans</h1><p>Big plans need funding. See what the model says.</p><a class="btn" href="#apply">Check my loan</a></div></div></header>
</section>
<section id="story"><div class="stage">
<div class="scene" style="--f:none"><i></i><h2>Tell us<br>about you</h2></div>
<div class="scene" style="--f:brightness(1.2)"><i></i><h2>Show the<br>money</h2></div>
<div class="scene" style="--f:brightness(.8)"><i></i><h2>Get your<br>answer</h2></div>
</div></section>
<main id="apply"><h2>Your application</h2><form id="f"></form><div id="out" role="status"></div></main>
<script>
const f=document.getElementById('f'),out=document.getElementById('out');
const fields=[['Gender','Gender',['Female','Male']],['Married','Married',['No','Yes']],['Dependents','Dependents',['0','1','2','3 or more']],
['Education','Education',['Graduate','Not graduate']],['Self_Employed','Self-employed',['No','Yes']],['ApplicantIncome','Applicant income (monthly)',5000],
['CoapplicantIncome','Co-applicant income (monthly)',1500],['LoanAmount','Loan amount (thousands)',128],['Loan_Amount_Term','Term (months)',360],
['Credit_History','Credit history',['Does not meet guidelines','Meets guidelines']],['Property_Area','Property area',['Rural','Semiurban','Urban']]];
f.innerHTML=fields.map(([n,l,v])=>`<label>${l}${Array.isArray(v)?`<select name="${n}">${v.map((t,i)=>`<option value="${i}">${t}</option>`).join('')}</select>`:`<input name="${n}" type="number" min="0" step="any" value="${v}" required>`}</label>`).join('')+'<button class="btn">Get my result</button>';
f.Credit_History.value=1;
f.onsubmit=async e=>{e.preventDefault();out.textContent='Checking…';
 try{const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.fromEntries(new FormData(f)))});
 const d=await r.json();if(!r.ok){out.textContent=d.error;return}
 out.innerHTML=`<strong style="color:var(--${d.approved?'teal':'pink'})">${d.approved?'Approved':'Not approved'}</strong><p>Model score: ${d.score.toFixed(4)} (above 0 means approved)</p>`}
 catch{out.textContent='Could not reach the server. Try again.'}};

const c=document.getElementById('city'),x=c.getContext('2d');let W,H,mx=0;
const still=matchMedia('(prefers-reduced-motion:reduce)').matches;
const rnd=i=>Math.abs(Math.sin(i*127.1)*43758.5)%1;
function size(){W=c.width=c.clientWidth;H=c.height=c.clientHeight}
onresize=()=>{size();if(still)draw(0)};onmousemove=e=>mx=e.clientX/innerWidth-.5;
function box(a,b,w,h,col){x.fillStyle=col;x.fillRect(a,b,w,h)}
function draw(t){
 const q=0;
 const g=x.createLinearGradient(0,0,0,H);g.addColorStop(0,'#000');g.addColorStop(1,'#3a2b08');box(0,0,W,H,g);
 [[.25,'#5c4612',.25],[.3,'#2a200a',.8],[.25,'#050402',2]].forEach(([tall,col,z],l)=>{x.save();x.translate(W/2-mx*z*40,H*.8);x.scale(1+q*z,1+q*z);x.translate(-W/2,-H*.8);
  for(let i=-2;i<W/70+2;i++){const h=H*(.1+rnd(i+l*99)*tall+(2-l)*.08),a=i*70+Math.sin(t/4000)*z*8;box(a,H*.8-h,58,h+H,col);box(a,H*.8-h,58,2,'#d4af37');
   for(let y=H*.8-h+14;y<H*.8;y+=20)for(let k=8;k<50;k+=15)if(rnd(i*y+k+l)>.83)box(a+k,y,4,8,'rgba(255,215,90,'+(.4+.6*Math.abs(Math.sin(t/900+i+y)))+')')}
  x.restore()});
 for(let i=0;i<24;i++)box(rnd(i)*W,H-(t*(.02+rnd(i+5)*.05)+rnd(i+9)*H)%H,2,2,'#ffd700');
 if(!still)requestAnimationFrame(draw)}
size();draw(0);

if(!still){
 const $=q=>document.querySelector(q),scenes=[...document.querySelectorAll('.scene')],story=$('#story'),title=$('.title');
 document.documentElement.style.setProperty('--bg',`url(${c.toDataURL()})`);
 const clamp=v=>Math.max(0,Math.min(1,v)),ease=v=>1-(1-v)**3;let cur=scrollY;title.style.animation='none';
 (function tick(){cur+=(scrollY-cur)*.09;
  const a=clamp(cur/(innerHeight*1.2));c.style.transform=`scale(${1+a*.7})`;
  title.style.transform=`translate(${-a*60}vw,${-a*10}vh)`;title.style.opacity=1-a;
  const b=clamp((cur-story.offsetTop+innerHeight*.6)/(story.offsetHeight-innerHeight*.4))*3;
  scenes.forEach((el,i)=>{const t=ease(clamp(b-i)),r=b-i,e=t*135;
   el.style.clipPath=`polygon(0 0,${e}% 0,${e-35}% 100%,0 100%)`;
   el.firstElementChild.style.transform=`scale(${1.5-clamp(r/2)*.4}) translateX(${(.5-r)*4}%)`;
   el.lastElementChild.style.transform=`translateX(${(1-t)*-40+(r-1)*3}vw) skewX(${(1-t)*-12}deg)`});
  requestAnimationFrame(tick)})();
}
</script></body></html>
"""

@app.get("/")
def home():
    return PAGE

@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send the form values as JSON."), 400
    row = {"Loan_ID": 307}  # the model was trained with the ID column; use a middle value
    for name, (low, high) in LIMITS.items():
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"Enter a number for {name}."), 400
        if not math.isfinite(value) or not low <= value <= high:
            return jsonify(error=f"{name} must be between {low} and {high}."), 400
        row[name] = value
    X = pd.DataFrame([row], columns=model.feature_names_in_)
    return jsonify(approved=bool(model.predict(X)[0] == 1),
                   score=float(model.decision_function(X)[0]))

if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5001)))