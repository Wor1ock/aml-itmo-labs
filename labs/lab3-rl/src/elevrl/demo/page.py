"""Self-contained canvas page: no CDN, no build step, one HTML string."""

from __future__ import annotations

import json
from typing import Any

PAGE = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Диспетчер лифтов — RL демо</title>
<style>
  :root { --bg:#0f1420; --panel:#171e2e; --line:#273249; --text:#e8edf7; --muted:#93a1bc;
          --accent:#4f8ff7; --good:#3fbf7f; --bad:#ef6b7a; --warn:#f0b429; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.45 "Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
  header { display:flex; align-items:center; justify-content:space-between; gap:18px;
           padding:14px 22px; border-bottom:1px solid var(--line); background:#121826; }
  h1 { font-size:18px; margin:0; letter-spacing:0.2px; }
  h1 span { color:var(--muted); font-weight:400; font-size:13px; margin-left:10px; }
  .tabs { display:flex; gap:6px; }
  .tabs button, .btn { background:#1e2940; color:var(--text); border:1px solid var(--line);
        padding:7px 14px; border-radius:8px; cursor:pointer; font-size:13px; }
  .tabs button.active { background:var(--accent); border-color:var(--accent); color:#fff; }
  .btn:hover, .tabs button:hover { border-color:#3d4f70; }
  .btn.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
  main { display:grid; grid-template-columns:minmax(0,1fr) 330px; gap:18px; padding:18px 22px 28px; max-width:1350px; margin:0 auto; }
  .stage { position:relative; background:#fbfbfd; border-radius:12px; overflow:hidden; border:1px solid #d8dce6; }
  canvas { display:block; width:100%; height:auto; }
  .banner { position:absolute; left:14px; bottom:12px; background:rgba(18,24,38,0.86); color:#fff;
            padding:6px 12px; border-radius:8px; font-size:12.5px; letter-spacing:0.2px; }
  .banner.good { background:rgba(35,120,80,0.92); }
  .banner.bad { background:rgba(150,45,60,0.92); }
  aside { display:flex; flex-direction:column; gap:14px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px; }
  .card h2 { margin:0 0 10px; font-size:12px; text-transform:uppercase; letter-spacing:1.1px; color:var(--muted); font-weight:600; }
  .stats { display:grid; grid-template-columns:1fr 1fr; gap:9px 14px; }
  .stat .k { color:var(--muted); font-size:11.5px; }
  .stat .v { font-size:17px; font-variant-numeric:tabular-nums; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  select { background:#1e2940; color:var(--text); border:1px solid var(--line); padding:7px 9px; border-radius:8px; }
  .decision { border-color:#33507f; background:#1a2740; }
  .decision .who { font-size:13px; color:var(--muted); margin-bottom:8px; }
  .decision .who b { color:var(--text); }
  .cars { display:grid; gap:7px; }
  .cars button { text-align:left; display:flex; justify-content:space-between; }
  .hint { color:var(--muted); font-size:12px; }
  .result table { width:100%; border-collapse:collapse; font-size:12.5px; }
  .result th, .result td { border-bottom:1px solid var(--line); padding:5px 4px; text-align:right; }
  .result th:first-child, .result td:first-child { text-align:left; color:var(--muted); }
  .legend { display:flex; gap:14px; color:var(--muted); font-size:11.5px; flex-wrap:wrap; }
  .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:4px; }
  @media (max-width:980px) { main { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <h1>Диспетчер лифтов <span id="subtitle">RL-демо</span></h1>
  <div class="tabs">
    <button id="tab-watch" class="active">Смотреть агента</button>
    <button id="tab-play">Играть самому</button>
  </div>
</header>
<main>
  <div>
    <div class="stage">
      <canvas id="board" width="900" height="650"></canvas>
      <div class="banner" id="banner">Загрузка…</div>
    </div>
    <div class="legend" style="margin-top:10px">
      <span><i class="dot" style="background:#3fbf7f"></i>очередь вверх</span>
      <span><i class="dot" style="background:#ef6b7a"></i>очередь вниз</span>
      <span><i class="dot" style="background:#4f8ff7"></i>машина</span>
      <span><i class="dot" style="background:#f0b429"></i>выбранный пассажир</span>
    </div>
  </div>
  <aside>
    <div class="card">
      <h2>Ход дня</h2>
      <div class="stats" id="stats"></div>
      <div class="row" style="margin-top:12px">
        <button class="btn" id="restart">Перезапустить</button>
        <button class="btn" id="pause">Пауза</button>
        <select id="speed">
          <option value="0.5">0.5×</option>
          <option value="1" selected>1×</option>
          <option value="2">2×</option>
          <option value="4">4×</option>
        </select>
      </div>
    </div>
    <div class="card">
      <h2 id="mode-title">Режим</h2>
      <div id="mode-body"></div>
    </div>
    <div class="card decision" id="decision-card" style="display:none">
      <h2 style="color:#9db8e8">Ваше решение</h2>
      <div class="who" id="who"></div>
      <div class="cars" id="cars"></div>
      <p class="hint" style="margin:9px 0 0">Ближе не всегда лучше: машина может быть загружена или ехать в другую сторону.</p>
    </div>
    <div class="card result" id="result-card" style="display:none"></div>
  </aside>
</main>
<script>
const META = __META__;
document.getElementById('subtitle').textContent =
  'RL-демо · ' + META.floors + ' этажей · ' + META.cars + ' машины';
const canvas = document.getElementById('board');
const ctx = canvas.getContext('2d');
const W = canvas.width, H = canvas.height;
const padTop = 58, padBottom = 46, padLeft = 96, padRight = 28;
const floorH = (H - padTop - padBottom) / META.floors;
let mode = 'watch';
let frames = [], index = 0, playing = false, speed = 1, timer = null;
let currentView = null, prevView = null, tweenStart = 0, tweening = false;
let session = null, decisionTime = 0;

function yFloor(floor) { return padTop + (META.floors - floor) * floorH + floorH / 2; }
function fmtClock(t) {
  const minutes = 8 * 60 + t / 60;
  const hh = Math.floor(minutes / 60), mm = Math.floor(minutes % 60);
  return String(hh).padStart(2, '0') + ':' + String(mm).padStart(2, '0');
}
function fmt(n, d = 1) { return Number(n).toFixed(d); }
async function api(path, body) {
  const options = body ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)}
                       : {method:'GET'};
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(await response.text());
  return await response.json();
}
function setBanner(text, kind = '') {
  const banner = document.getElementById('banner');
  banner.textContent = text;
  banner.className = 'banner ' + kind;
}
function setView(view, animate = true) {
  prevView = currentView;
  currentView = view;
  tweenStart = performance.now();
  tweening = animate && prevView !== null && Math.abs((prevView.t || 0) - (view.t || 0)) > 0.01;
  updateStats(view);
  updateDecision(view);
  if (view.finished) { tweening = false; }
}
function ease(x) { return x < 0.5 ? 2*x*x : 1 - Math.pow(-2*x+2, 2)/2; }

function carPosition(view, car, alpha) {
  if (!prevView) return car.floor;
  const before = prevView.cars[car.index];
  if (!before) return car.floor;
  return before.floor + (car.floor - before.floor) * alpha;
}

function draw(view, alpha) {
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#fbfbfd'; ctx.fillRect(0, 0, W, H);
  // floors
  for (let f = 1; f <= META.floors; f++) {
    const y = yFloor(f);
    ctx.strokeStyle = '#e3e6ee'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padLeft - 34, y + floorH/2); ctx.lineTo(W - padRight, y + floorH/2); ctx.stroke();
    ctx.fillStyle = '#8a93a6'; ctx.font = '12px Segoe UI';
    ctx.textAlign = 'right'; ctx.fillText(String(f), padLeft - 46, y + 4);
  }
  ctx.strokeStyle = '#cdd3e0'; ctx.lineWidth = 2;
  ctx.strokeRect(padLeft - 34, padTop, W - padLeft - padRight + 34, H - padTop - padBottom);
  // highlighted decision floor
  if (view.decision) {
    const y = yFloor(view.decision.origin);
    ctx.fillStyle = 'rgba(240,180,41,0.14)';
    ctx.fillRect(padLeft - 34, y - floorH/2, W - padLeft - padRight + 34, floorH);
    ctx.fillStyle = '#b98200'; ctx.font = '11px Segoe UI'; ctx.textAlign = 'left';
    ctx.fillText('цель', padLeft - 28, y - floorH/2 + 13);
  }
  // queues
  for (const floor of view.floors) {
    const y = yFloor(floor.floor);
    const up = Math.min(12, floor.up), down = Math.min(12, floor.down);
    for (let i = 0; i < up; i++) {
      ctx.fillStyle = '#3fbf7f';
      ctx.beginPath(); ctx.arc(padLeft - 22 + (i % 4) * 9, y - 9 + Math.floor(i/4) * 8, 3.2, 0, 7); ctx.fill();
    }
    for (let i = 0; i < down; i++) {
      ctx.fillStyle = '#ef6b7a';
      ctx.beginPath(); ctx.arc(padLeft - 22 + (i % 4) * 9, y + 6 + Math.floor(i/4) * 8, 3.2, 0, 7); ctx.fill();
    }
  }
  // cars
  const area = W - padLeft - padRight;
  const carW = Math.min(110, (area - (META.cars - 1) * 18) / META.cars);
  view.cars.forEach((car, i) => {
    const x = padLeft + 24 + i * (carW + 18);
    const pos = carPosition(view, car, alpha);
    const y = yFloor(pos);
    const h = Math.min(floorH * 0.62, 46);
    ctx.save();
    ctx.shadowColor = 'rgba(20,30,60,0.18)'; ctx.shadowBlur = 8; ctx.shadowOffsetY = 2;
    ctx.fillStyle = car.load ? '#c27c3a' : '#4f8ff7';
    roundRect(x, y - h/2, carW, h, 7); ctx.fill();
    ctx.restore();
    ctx.fillStyle = '#fff'; ctx.font = 'bold 13px Segoe UI'; ctx.textAlign = 'left';
    ctx.fillText(car.load + '/' + car.capacity, x + 10, y + 5);
    if (car.doors) {
      ctx.fillStyle = '#fbfbfd'; ctx.fillRect(x + carW - 13, y - 12, 7, 24);
    }
    ctx.textAlign = 'right'; ctx.font = '11px Segoe UI';
    ctx.fillStyle = '#dbe6ff';
    if (car.direction > 0) ctx.fillText('▲', x + carW - 20, y + 5);
    else if (car.direction < 0) ctx.fillText('▼', x + carW - 20, y + 5);
    ctx.fillStyle = '#8a93a6'; ctx.font = '10.5px Segoe UI'; ctx.textAlign = 'center';
    ctx.fillText('машина ' + (i + 1), x + carW/2, y + h/2 + 14);
  });
  // header
  ctx.fillStyle = '#4a5265'; ctx.font = 'bold 18px Segoe UI'; ctx.textAlign = 'left';
  ctx.fillText(fmtClock(view.t), 18, 28);
  ctx.fillStyle = '#7c8698'; ctx.font = '12px Segoe UI';
  ctx.fillText('ждут ' + view.waiting + ' · обслужено ' + view.served + ' · ушли ' + view.abandoned,
               90, 27);
  ctx.textAlign = 'right'; ctx.fillStyle = '#7c8698';
  ctx.fillText('return ' + fmt(view.return), W - 20, 27);
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

function loop(now) {
  let alpha = 1;
  if (tweening) {
    alpha = Math.min(1, (now - tweenStart) / 300);
    if (alpha >= 1) tweening = false;
    alpha = ease(alpha);
  }
  if (currentView) draw(currentView, alpha);
  requestAnimationFrame(loop);
}

function updateStats(view) {
  const stats = document.getElementById('stats');
  const items = [
    ['время', fmtClock(view.t)],
    ['ждут', view.waiting],
    ['обслужено', view.served],
    ['ушли', view.abandoned],
    ['остановок', view.stops],
    ['return', fmt(view.return)],
  ];
  stats.innerHTML = items.map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
}

function updateDecision(view) {
  const card = document.getElementById('decision-card');
  if (mode !== 'play' || !view.decision || view.finished) { card.style.display = 'none'; return; }
  card.style.display = 'block';
  const target = view.decision;
  document.getElementById('who').innerHTML =
    `Пассажир: этаж <b>${target.origin}</b> → <b>${target.dest}</b>, ` +
    `направление <b>${target.direction > 0 ? 'вверх' : 'вниз'}</b>, ждёт <b>${fmt(target.wait, 0)} с</b>.`;
  const cars = document.getElementById('cars');
  cars.innerHTML = '';
  view.cars.forEach((car, i) => {
    const button = document.createElement('button');
    button.className = 'btn';
    const distance = Math.abs(car.floor - target.origin);
    button.innerHTML = `<span>Машина ${i + 1}</span><span>${fmt(car.floor, 1)} эт · ${car.load}/${car.capacity}${car.direction ? (car.direction > 0 ? ' ▲' : ' ▼') : ' · стоит'}</span>`;
    button.onclick = () => playAction(i);
    cars.appendChild(button);
  });
  if (META.allow_wait) {
    const wait = document.createElement('button');
    wait.className = 'btn';
    wait.textContent = 'Подождать';
    wait.onclick = () => playAction(META.cars);
    cars.appendChild(wait);
  }
}

async function startWatch() {
  mode = 'watch';
  setBanner('Считаем rollout…');
  document.getElementById('result-card').style.display = 'none';
  document.getElementById('decision-card').style.display = 'none';
  const policy = document.getElementById('policy') ? document.getElementById('policy').value : 'agent';
  const data = await api('/api/rollout?policy=' + encodeURIComponent(policy) + '&seed=' + META.seed);
  frames = data.frames; index = 0; currentView = null; prevView = null;
  document.getElementById('mode-title').textContent = 'Смотреть агента';
  document.getElementById('mode-body').innerHTML =
    `<div class="row"><select id="policy">
       <option value="agent">обученный агент</option>
       <option value="collective">collective control</option>
       <option value="nearest">nearest car</option>
       <option value="random">random</option>
     </select></div>
     <p class="hint" style="margin-top:8px">${data.meta.note || ''} Счёт внизу — return эпизода; меньше по модулю лучше.</p>`;
  document.getElementById('policy').value = policy;
  document.getElementById('policy').onchange = startWatch;
  setView(frames[0], false);
  index = 1; playing = true; tick();
}
function tick() {
  if (timer) clearTimeout(timer);
  if (!playing) return;
  if (index >= frames.length) { playing = false; setBanner('Эпизод завершён', 'good'); updatePause(); return; }
  setView(frames[index], true);
  const last = index === frames.length - 1;
  setBanner(last ? 'Эпизод завершён' : 'Смотрим агента', last ? 'good' : '');
  index += 1;
  timer = setTimeout(tick, 850 / speed);
}
function updatePause() {
  document.getElementById('pause').textContent = playing ? 'Пауза' : 'Продолжить';
}

async function startPlay() {
  mode = 'play';
  setBanner('Готовим партию…');
  document.getElementById('result-card').style.display = 'none';
  const data = await api('/api/play/start', {seed: META.seed});
  session = data;
  document.getElementById('mode-title').textContent = 'Играть самому';
  document.getElementById('mode-body').innerHTML =
    `<p class="hint">Тот же seed, что у агента. Выберите машину для подсвеченного пассажира; в конце сравним ваш return со счётом агента.</p>
     <div class="row" style="margin-top:8px"><button class="btn primary" id="new-game">Новая партия</button></div>`;
  document.getElementById('new-game').onclick = startPlay;
  playing = false; updatePause();
  setView(data.view, false);
  setBanner('Ваш ход', '');
}
async function playAction(action) {
  if (!session || session.view.finished) return;
  document.getElementById('decision-card').style.display = 'none';
  try {
    const data = await api('/api/play/act', {token: session.token, action});
    session = data;
    setView(data.view, true);
    if (data.view.finished) {
      showResult(data);
    }
  } catch (error) {
    setBanner('Ошибка: ' + error.message, 'bad');
  }
}
function showResult(data) {
  playing = false; updatePause();
  setBanner('Эпизод завершён: сравните счёт', 'good');
  const you = data.view, ref = data.reference;
  const card = document.getElementById('result-card');
  card.style.display = 'block';
  card.innerHTML = `<h2>Итог партии</h2>
    <table>
      <thead><tr><th></th><th>вы</th><th>агент</th></tr></thead>
      <tbody>
        <tr><td>return</td><td>${fmt(you.return)}</td><td>${fmt(ref.return)}</td></tr>
        <tr><td>среднее ожидание, с</td><td>${fmt(you.mean_wait)}</td><td>${fmt(ref.mean_wait)}</td></tr>
        <tr><td>ушли</td><td>${you.abandoned}</td><td>${ref.abandoned}</td></tr>
        <tr><td>остановок</td><td>${you.stops}</td><td>${ref.stops}</td></tr>
      </tbody>
    </table>
    <p class="hint" style="margin-top:8px">${you.return >= ref.return ? 'Вы не хуже агента на этом seed.' : 'Агент справился лучше на этом seed.'}</p>`;
}

function setMode(next) {
  if (next === mode && (next === 'watch' ? frames.length : session)) return;
  document.getElementById('tab-watch').classList.toggle('active', next === 'watch');
  document.getElementById('tab-play').classList.toggle('active', next === 'play');
  document.getElementById('pause').disabled = next !== 'watch';
  document.getElementById('speed').disabled = next !== 'watch';
  if (next === 'watch') { playing = false; startWatch(); }
  else { playing = false; startPlay(); }
}

document.getElementById('tab-watch').onclick = () => setMode('watch');
document.getElementById('tab-play').onclick = () => setMode('play');
document.getElementById('restart').onclick = () => { if (mode === 'watch') startWatch(); else startPlay(); };
document.getElementById('pause').onclick = () => {
  if (mode !== 'watch') return;
  playing = !playing; updatePause();
  if (playing) tick(); else if (timer) clearTimeout(timer);
  setBanner(playing ? 'Смотрим агента' : 'Пауза', '');
};
document.getElementById('speed').onchange = (event) => { speed = Number(event.target.value); };

requestAnimationFrame(loop);
setMode('watch');
</script>
</body>
</html>
"""


def render_page(meta: dict[str, Any]) -> str:
    return PAGE.replace("__META__", json.dumps(meta, ensure_ascii=False))
