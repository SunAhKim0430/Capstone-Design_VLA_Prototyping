"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const SLOTS = ["left", "middle", "right"];
const COLOR_HEX = { red: "#d64541", green: "#2e9e5b", blue: "#2f5fd0" };
const COLOR_KO = { red: "빨강", green: "초록", blue: "파랑" };
const PHASES = ["command", "approach", "grasp", "lift", "transport", "release", "done"];

const S = {
  config: null,
  manifest: null,
  robot: {},          // slot -> 녹화 데이터
  mode: "replay",     // replay | live
  running: false,
  slot: null,
  scene: null,        // 현재 장면 정보 (slots, tray, ...)
  frames: [],         // 텔레메트리
  shown: -1,          // 이벤트를 처리한 마지막 프레임
  lastTickT: -9,
  raf: 0,
  sse: null,
  duration: 8,
  input: "buttons",   // buttons | text
  custom: false,      // 직접 입력으로 실행 중인지
  probe: null,        // 지시문 변형별 성공률 (media/instr_probe.json)
  norm: false,        // 문장 입력을 학습 문장으로 바꿔서 넣을지 (기본: 그대로, ?norm=1 이면 변환)
};

/* 문장 입력 탭의 예시 문장은 media/instr_probe.json (demo/build_probe_json.py)에서 만든다.
   여기에는 측정하지 않은, 학습해도 안 될 것으로 보는 문장만 둔다. */
const IMPOSSIBLE = [
  ["약 좀 줘", "어느 약인지 없음", "문장에 어느 병인지가 없어 정답이 정해지지 않음"],
];

const vF = $("#v-front"), vW = $("#v-wrist"), iF = $("#i-front"), iW = $("#i-wrist");

/* ------------------------------------------------------------------ init */
async function init() {
  const [config, manifest] = await Promise.all([
    fetch("config.json").then(r => r.json()),
    fetch("media/manifest.json").then(r => r.json()),
  ]);
  S.config = config;
  S.manifest = manifest;
  await Promise.all(SLOTS.map(async s => { S.robot[s] = await fetch(manifest.robot[s]).then(r => r.json()); }));
  S.scene = S.robot.left;  // 세 녹화본은 같은 약장 배치
  buildMeds();
  drawLabels(null);
  drawTraj();
  drawSpark();
  // 사람 시연 탭(영상 2개 + 추출 데이터 + 보정 사진)은 탭을 처음 열 때 불러온다
  bindTabs();
  bindModes();
  S.probe = await fetch("media/instr_probe.json").then(r => (r.ok ? r.json() : null)).catch(() => null);
  buildExamples();
  bindInput();
  await checkLive();
  // ?play=left 처럼 주면 바로 재생 (발표용 링크, 자동 점검용). ?mode=live 와 함께 쓸 수 있다.
  const q = new URLSearchParams(location.search);
  // 서버가 --live로 켜져 있으면 실시간 모드로 시작 (?mode=replay 로 녹화본 시작)
  if (q.get("mode") !== "replay" && !$('.mode-btn[data-mode="live"]').disabled) await setMode("live");
  if (q.get("tab") === "human") $('.tab[data-tab="human"]').click();
  if (SLOTS.includes(q.get("play"))) request(q.get("play"));
  if (q.get("say") && S.mode === "live") { await setInput("text"); requestText(q.get("say")); }
}

function medFor(slot) { return S.config.medicines[slot]; }
function slotKo(slot) { return S.config.slot_label[slot]; }

function buildMeds() {
  const list = $("#med-list");
  list.innerHTML = "";
  for (const slot of SLOTS) {
    const m = medFor(slot);
    const color = S.scene.slots[slot].color;
    const b = document.createElement("button");
    b.className = "med";
    b.dataset.slot = slot;
    b.innerHTML = `
      <span class="bottle"><i style="--bc:${COLOR_HEX[color]}"></i></span>
      <span class="med-text"><span class="name">${m.name}</span><span class="detail">${m.detail}</span><span class="detail">${m.schedule}</span></span>
      <span class="slot">${slotKo(slot)}</span>`;
    b.addEventListener("click", () => request(slot));
    list.appendChild(b);
  }
}

/* ------------------------------------------------------------------ tabs / modes */
function bindTabs() {
  $$(".tab").forEach(t => t.addEventListener("click", () => {
    $$(".tab").forEach(x => { x.classList.toggle("active", x === t); x.setAttribute("aria-selected", x === t); });
    $$(".panel").forEach(p => { const on = p.id === `tab-${t.dataset.tab}`; p.hidden = !on; p.classList.toggle("active", on); });
    if (t.dataset.tab !== "robot") { vF.pause(); vW.pause(); } else { $("#v-human").pause(); $("#v-hrobot").pause(); }
    if (t.dataset.tab === "human" && !S.humanReady) { S.humanReady = true; buildHuman(); buildCalib(); }
  }));
}

function bindModes() {
  $$(".cabinet .mode-btn").forEach(b => b.addEventListener("click", () => {
    if (b.disabled || S.running || b.dataset.mode === S.mode) return;
    setMode(b.dataset.mode);
  }));
}

async function checkLive() {
  try {
    const st = await fetch("api/status").then(r => r.json());
    const btn = $('.mode-btn[data-mode="live"]');
    btn.disabled = !st.live;
    btn.title = st.live ? "서버에서 정책을 바로 실행합니다" : "server.py --live 로 실행하면 켜집니다";
  } catch { /* 정적 서버로 열었을 때 */ }
}

async function setMode(mode) {
  S.mode = mode;
  $$(".cabinet .mode-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
  const live = mode === "live";
  vF.hidden = vW.hidden = live;
  iF.hidden = iW.hidden = !live;
  $("#src-badge").textContent = live ? "실시간 · 시뮬레이션" : "녹화본 · MuJoCo 시뮬레이션";
  $("#src-badge").classList.toggle("live", live);
  $("#live-bar").hidden = !live;
  if (live) {
    vF.pause(); vW.pause();
    iF.src = "api/stream/front"; iW.src = "api/stream/wrist";
    openSSE();
    await refreshLive();
  } else {
    iF.removeAttribute("src"); iW.removeAttribute("src");
    if (S.sse) { S.sse.close(); S.sse = null; }
    applyScene(S.robot.left);
    if (S.input === "text") setInput("buttons");  // 녹화본은 정해진 세 문장뿐
  }
  resetRun();
  $("#idle").hidden = false;
  $("#idle").textContent = live ? "약을 고르면 서버에서 VLA가 바로 실행됩니다" : "왼쪽에서 약을 선택하세요";
}

/* 실시간 모드: 현재 장면과 누적 성공 횟수 */
async function refreshLive(scene = true) {
  const st = await fetch("api/status").then(r => r.json()).catch(() => null);
  if (!st || !st.live) return;
  if (scene && st.scene && !S.running) applyScene(st.scene);
  const [n, ok] = st.stats || [0, 0];
  $("#live-stats").textContent = n ? `실시간 ${n}회 중 ${ok}회 성공` : "";
}

/* 장면이 바뀌면 약 버튼의 병 색, 영상 위 이름표, 궤적 지도를 다시 그린다 */
function applyScene(scene) {
  S.scene = scene;
  const active = S.slot;
  buildMeds();
  if (active) $$(".med").forEach(b => b.classList.toggle("active", b.dataset.slot === active));
  drawLabels(null);
  drawTraj();
}

$("#shuffle").addEventListener("click", async () => {
  if (S.running) return;
  const btn = $("#shuffle");
  btn.disabled = true;
  try {
    const r = await fetch("api/shuffle", { method: "POST" });
    if (r.ok) {
      S.slot = null;
      resetRun();
      applyScene(await r.json());
      $("#idle").hidden = true;
      $("#command-text").textContent = "—";
      $("#command-map").textContent = "새 배치: " + SLOTS.map(s => `${medFor(s).name}=${COLOR_KO[S.scene.slots[s].color]}`).join(", ");
    }
  } finally { btn.disabled = false; }
});

/* ------------------------------------------------------------------ run */
function resetRun() {
  cancelAnimationFrame(S.raf);
  S.frames = [];
  S.shown = -1;
  S.lastTickT = -9;
  $("#ticker").innerHTML = "";
  $("#result").hidden = true;
  setPhase(null);
  readout(null);
  drawLabels(null);
  drawTraj();
  drawSpark();
}

function lockButtons(on) {
  S.running = on;
  $$(".med").forEach(b => (b.disabled = on));
  $("#shuffle").disabled = on;
  $("#text-input").disabled = $("#text-send").disabled = on;
  $$(".example").forEach(b => (b.disabled = on));
  $$(".view").forEach(v => v.classList.toggle("playing", on));
}

async function request(slot) {
  if (S.running) return;
  S.slot = slot;
  S.custom = false;
  $$(".med").forEach(b => b.classList.toggle("active", b.dataset.slot === slot));
  resetRun();
  lockButtons(true);
  $("#idle").hidden = true;

  const rec = S.robot[slot];
  const m = medFor(slot);
  const color = S.scene.slots[slot].color;
  await typeCommand(rec.instruction);
  $("#command-map").innerHTML = `<b>${m.name}</b> → ${slotKo(slot)} 칸 (${COLOR_KO[color]} 병)`;
  setPhase("command");
  pushTick(0, "command", `지시 전달 · “${m.name}” → ${rec.instruction}`, true);

  if (S.mode === "live") return startLive(slot);

  S.scene = rec;
  S.frames = rec.frames;
  S.duration = rec.frames.length / rec.fps;
  drawLabels(slot);
  vF.src = rec.video.front;
  vW.src = rec.video.wrist;
  await Promise.all([vF, vW].map(v => new Promise(res => {
    if (v.readyState >= 3) return res();
    v.addEventListener("canplay", res, { once: true });
  })));
  vF.currentTime = vW.currentTime = 0;
  await Promise.all([vF.play(), vW.play()]).catch(() => {});
  vF.onended = () => finish(rec.success);
  loop();
}

function loop() {
  const t = vF.currentTime;
  if (Math.abs(vW.currentTime - t) > 0.08) vW.currentTime = t;
  const i = Math.min(S.frames.length - 1, Math.floor(t * 30));
  if (i >= 0) render(i);
  if (!vF.ended) S.raf = requestAnimationFrame(loop);
}

function finish(success) {
  cancelAnimationFrame(S.raf);
  if (S.frames.length) render(S.frames.length - 1);
  const r = $("#result");
  if (S.custom) r.textContent = success ? "✓ 지시 수행 완료" : "지시 수행 실패";
  else r.textContent = success ? `✓ ${medFor(S.slot).name} 전달 완료` : "전달 실패";
  r.classList.toggle("fail", !success);
  r.hidden = false;
  setPhase(success ? "done" : null);
  lockButtons(false);
}

/* ------------------------------------------------------------------ live */
function openSSE() {
  if (S.sse) return;
  S.sse = new EventSource("api/events");
  S.sse.onmessage = ev => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "scene" && msg.idle) {
      if (!S.running) applyScene(msg);  // 다른 창에서 배치를 바꾼 경우도 반영
    } else if (msg.type === "scene") {
      S.scene = msg;
      S.slot = msg.target_slot;  // 직접 입력에서 목표를 못 찾았으면 null
      S.frames = [];
      S.duration = 10;
      drawLabels(S.slot);
    } else if (msg.type === "frame") {
      S.frames.push(msg);
      S.duration = Math.max(S.duration, msg.t + 1);
      render(S.frames.length - 1);
    } else if (msg.type === "end") {
      finish(msg.success);
      refreshLive(false);  // 끝난 궤적은 그대로 두고 성공 횟수만 갱신
    } else if (msg.type === "error") {
      pushTick(0, "result", `오류: ${msg.message}`, true, true);
      lockButtons(false);
    }
  };
}

async function startLive(slot) {
  const r = await fetch(`api/run?slot=${slot}`, { method: "POST" });
  if (!r.ok) {
    const e = await r.json().catch(() => ({}));
    pushTick(0, "result", `실행 못 함: ${e.error || r.status}`, true, true);
    lockButtons(false);
  }
}

/* ------------------------------------------------------------------ 문장 입력 */
function bindInput() {
  $$(".input-tab").forEach(t => t.addEventListener("click", () => setInput(t.dataset.input)));
  setNorm(new URLSearchParams(location.search).get("norm") === "1");
  $("#text-form").addEventListener("submit", e => {
    e.preventDefault();
    const text = $("#text-input").value.trim();
    if (text) requestText(text);
  });
}

async function setInput(kind) {
  if (kind === "text" && S.mode !== "live") {
    if ($('.mode-btn[data-mode="live"]').disabled) {
      pushTick(0, "result", "문장 입력은 실시간 모드가 필요합니다 (server.py --live)", true, true);
      return;
    }
    if (S.running) return;
    await setMode("live");
  }
  S.input = kind;
  $$(".input-tab").forEach(t => { const on = t.dataset.input === kind; t.classList.toggle("active", on); t.setAttribute("aria-selected", on); });
  $("#pane-buttons").hidden = kind !== "buttons";
  $("#pane-text").hidden = kind !== "text";
  if (kind === "text") $("#text-input").focus();
}

function setNorm(on) {
  S.norm = on;   // 화면 토글은 없고, ?norm=1 로만 켤 수 있다
  $("#text-hint").innerHTML = on
    ? "문장을 입력하면 로봇이 바로 가져옵니다. <b>위치·색·약 이름</b> 중 하나를 넣어 주세요. 한국어도 됩니다."
    : "입력한 문장을 <b>그대로</b> VLA에 넣습니다. 아래 예시 옆 숫자는 문장별 성공률입니다.";
  $("#text-input").placeholder = on ? "예: 혈압약 가져다 줘 / bring me the painkiller" : "예: put the leftmost bottle in the box";
  buildExamples();
}

function buildExamples() {
  const P = S.probe && S.probe.rows ? S.probe : null;
  $("#probe-note").textContent = P
    ? `· ${P.model ? P.model + " · " : ""}문장별 성공률 (${P.rows[0].n}회씩, 작은 글씨: 이전 모델)` : "";
  const list = $("#example-list");
  list.innerHTML = "";
  const add = (text, desc, pct, sub, status, title) => {
    const cls = status !== "ok" ? "dim" : pct == null ? "na" : "hi";
    const b = document.createElement("button");
    b.type = "button";
    b.className = `example ${status}`;
    b.title = title;
    const badge = status === "training" ? `<span class="ex-badge training">학습 중</span>`
      : status === "impossible" ? `<span class="ex-badge impossible">불가능 예상</span>` : "";
    b.innerHTML = `<span><span class="ex-text"></span><span class="ex-desc">${desc}</span></span>`
      + `<span class="ex-rate ${cls}">${pct == null ? "—" : pct + "%"}${sub ? `<small>${sub}</small>` : ""}${badge}</span>`;
    b.querySelector(".ex-text").textContent = text;
    b.addEventListener("click", () => { $("#text-input").value = text; $("#text-input").focus(); });
    list.appendChild(b);
  };
  const group = label => {
    const h = document.createElement("div");
    h.className = "ex-group";
    h.textContent = label;
    list.appendChild(h);
  };
  if (P) {
    for (const [label, trained] of [["학습에 쓴 표현", true], ["학습에 없던 표현", false]]) {
      const rows = P.rows.filter(r => r.trained === trained).sort((a, b) => b.success - a.success);
      if (!rows.length) continue;
      group(label);
      for (const r of rows) {
        const pct = Math.round(r.success * 100);
        // 80% 미만: 아직 부족 (더 학습할 예정)
        const status = pct < 80 ? "training" : "ok";
        const base = r.base_success == null ? null : Math.round(r.base_success * 100);
        add(r.text, r.desc, pct, base == null ? "" : `이전 ${base}%`, status, [
          `95% 신뢰구간 ${Math.round(r.ci[0] * 100)}–${Math.round(r.ci[1] * 100)}%, 엉뚱한 병 집기 ${Math.round(r.wrong_pick * 100)}%`,
          r.variant === "color" ? "색 지시는 학습 데이터에 병 색 정보가 없어 학습하지 않았음" : "",
          status === "training" ? "학습 중: 아직 80% 미만" : "",
        ].filter(Boolean).join("\n"));
      }
    }
  }
  group("정답이 없는 문장");
  for (const [text, desc, why] of IMPOSSIBLE) add(text, desc, null, "", "impossible", `불가능 예상: ${why}`);
}

async function requestText(text) {
  if (S.running || S.mode !== "live") return;
  S.slot = null;
  S.custom = true;
  $$(".med").forEach(b => b.classList.remove("active"));
  resetRun();
  lockButtons(true);
  $("#idle").hidden = true;
  const post = (path, body) => fetch(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  }).then(async r => ({ ok: r.ok, status: r.status, info: await r.json().catch(() => ({})) }));

  const orig = text;
  let mapHtml = "";
  if (S.norm) {
    // 1) 먼저 변환만 해 보고, 2) 학습 문장을 보여 준 다음, 3) 실행
    const p = await post("api/parse", { instruction: text });
    if (!p.ok || !p.info.ok) {
      $("#command-text").textContent = "—";
      $("#command-map").innerHTML = `<span class="err"></span>`;
      $("#command-map .err").textContent = `변환 못 함: ${p.info.error || p.status}`;
      pushTick(0, "result", "변환 못 함 · 실행하지 않았습니다", true, true);
      lockButtons(false);
      return;
    }
    const words = [...new Set(p.info.words.map(w => `'${w.word}'`))].join(", ");
    mapHtml = `입력 <span class="orig"></span> → ${words} (${p.info.why}) → <b>${slotKo(p.info.slot)} 병</b> (${p.info.color})`;
    text = p.info.sent;
  }
  await typeCommand(text);
  if (mapHtml) {
    $("#command-map").innerHTML = mapHtml;
    $("#command-map .orig").textContent = `“${orig}”`;
  }
  setPhase("command");
  pushTick(0, "command", `지시 전달 · ${text}`, true);
  const { ok, status, info } = await post("api/run", { instruction: text });
  if (!ok) {
    pushTick(0, "result", `실행 못 함: ${info.error || status}`, true, true);
    lockButtons(false);
    return;
  }
  if (!S.norm) {
    $("#command-map").innerHTML = info.slot
      ? `판정 기준: <b>${slotKo(info.slot)} 병</b> (${info.color}) · 문장의 ${info.why}에서 추정`
      : "문장에서 목표 병을 찾지 못함 → 로봇이 트레이에 놓은 병으로 판정";
  }
}

/* ------------------------------------------------------------------ render */
function render(i) {
  const f = S.frames[i];
  // 이벤트: 지나간 프레임의 이벤트를 차례로 흘려보낸다
  for (let k = S.shown + 1; k <= i; k++) {
    for (const e of S.frames[k].events || []) {
      if (e.kind === "infer" && e.t - S.lastTickT < 0.9) continue;  // 추론 로그는 너무 잦아서 솎는다
      pushTick(e.t, e.kind, e.text, false, e.kind === "result" && !e.success);
    }
  }
  S.shown = i;
  if (f.target_slot && f.target_slot !== S.slot) { S.slot = f.target_slot; drawLabels(S.slot); }
  readout(f, i);
  if (f.phase) setPhase(f.phase === "approach" && f.t < 0.2 ? "command" : f.phase);
  const tgt = $(".tag.target");
  if (tgt) tgt.classList.toggle("gone", ["lift", "transport", "release"].includes(f.phase));
  drawTraj(i);
  drawSpark(i);
}

function readout(f, i) {
  $("#r-t").textContent = f ? `${f.t.toFixed(1)} s` : "0.0 s";
  $("#r-grip").textContent = f ? `${f.grip.toFixed(0)} %` : "—";
  $("#r-z").textContent = f ? `${(f.ee[2] * 100).toFixed(1)} cm` : "—";
  if (!f) { $("#r-infer").textContent = "—"; return; }
  let n = 0, ms = null;
  for (let k = 0; k <= i; k++) if (S.frames[k].infer_ms != null) { n++; ms = S.frames[k].infer_ms; }
  $("#r-infer").textContent = n ? `${n}회 · ${Math.round(ms)} ms` : "—";
}

function setPhase(p) {
  const idx = p ? PHASES.indexOf(p) : -1;
  $$("#phases li").forEach((li, k) => {
    li.classList.toggle("now", k === idx);
    li.classList.toggle("past", idx >= 0 && k < idx);
  });
}

/* 지나가는 로그: 아래에서 들어와 위로 밀려 올라가고, 잠시 뒤 사라진다 */
function pushTick(t, kind, text, force = false, fail = false) {
  const box = $("#ticker");
  const el = document.createElement("div");
  el.className = `tick k-${kind}${fail ? " fail" : ""}`;
  el.innerHTML = `<time>${t.toFixed(1)}s</time><span></span>`;
  el.lastChild.textContent = text;
  box.appendChild(el);
  S.lastTickT = t;
  const items = [...box.children];
  let y = 0;
  for (let k = items.length - 1; k >= 0; k--) {
    items[k].style.transform = `translateY(${-y}px)`;
    y += items[k].offsetHeight + 8;
    if (y > box.clientHeight + 60) items[k].remove();
  }
  if (kind !== "result") {
    setTimeout(() => el.classList.add("fading"), 3600);
    setTimeout(() => el.remove(), 4300);
  }
}

async function typeCommand(text) {
  const el = $("#command-text");
  el.classList.add("typing");
  el.textContent = "";
  $("#command-map").textContent = "";
  for (let k = 1; k <= text.length; k++) {
    el.textContent = text.slice(0, k);
    await new Promise(r => setTimeout(r, 18));
  }
  el.classList.remove("typing");
}

/* 영상 위 약 이름표 */
function drawLabels(slot) {
  const box = $("#labels");
  box.innerHTML = "";
  if (!S.scene) return;
  for (const s of SLOTS) {
    const info = S.scene.slots[s];
    const el = document.createElement("div");
    el.className = "tag" + (s === slot ? " target" : "");
    el.style.left = `${info.px[0] * 100}%`;
    el.style.top = `${info.px[1] * 100}%`;
    el.textContent = medFor(s).name;
    box.appendChild(el);
  }
  const tr = document.createElement("div");
  tr.className = "tag tray";
  tr.style.left = `${S.scene.tray.px[0] * 100}%`;
  tr.style.top = `${S.scene.tray.px[1] * 100 - 9}%`;
  tr.textContent = "전달 트레이";
  box.appendChild(tr);
}

/* ------------------------------------------------------------------ canvases */
function fitCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = Math.round(w * (c.height / c.width));
  if (c._w !== w || c._dpr !== dpr) {
    c._w = w; c._dpr = dpr; c._h = h;
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, c._w, c._h);
  return [ctx, c._w, c._h];
}

/* 위에서 본 작업대. 고정 카메라와 같은 방향: 화면 오른쪽 = 로봇 기준 오른쪽(-y), 위 = 앞(+x) */
function drawTraj(i = -1) {
  const c = $("#traj");
  const [ctx, W, H] = fitCanvas(c);
  const Y0 = 0.30, Y1 = -0.16, X0 = 0.29, X1 = 0.04;
  const sx = W / (Y0 - Y1), sy = H / (X0 - X1), s = Math.min(sx, sy);
  const ox = (W - s * (Y0 - Y1)) / 2, oy = (H - s * (X0 - X1)) / 2;
  const P = (x, y) => [ox + (Y0 - y) * s, oy + (X0 - x) * s];

  // 바닥 격자
  ctx.strokeStyle = "#edf0ee"; ctx.lineWidth = 1;
  for (let g = -0.15; g <= 0.30; g += 0.05) { const [a] = P(0, g); ctx.beginPath(); ctx.moveTo(a, 0); ctx.lineTo(a, H); ctx.stroke(); }
  for (let g = 0.05; g <= 0.32; g += 0.05) { const [, b] = P(g, 0); ctx.beginPath(); ctx.moveTo(0, b); ctx.lineTo(W, b); ctx.stroke(); }
  ctx.fillStyle = "#a3ada9"; ctx.font = "11px " + getComputedStyle(document.body).fontFamily;
  ctx.fillText("5 cm 격자", 8, H - 8);

  if (!S.scene) return;
  // 트레이
  const { center, half } = S.scene.tray;
  const [tx, ty] = P(center[0] + half, center[1] + half);
  ctx.fillStyle = "#f1f4f2"; ctx.strokeStyle = "#9aa6a1"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.roundRect(tx, ty, half * 2 * s, half * 2 * s, 4); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#6f7c77"; ctx.textAlign = "center";
  ctx.fillText("트레이", tx + half * s, ty + half * s + 4);

  // 병 (시작 위치)
  const f = i >= 0 ? S.frames[i] : null;
  for (const sl of SLOTS) {
    const b = S.scene.slots[sl];
    const isT = f && sl === S.slot;
    const [bx, by] = P(b.pos[0], b.pos[1]);
    ctx.globalAlpha = isT ? 0.25 : 1;
    ctx.fillStyle = COLOR_HEX[b.color];
    ctx.beginPath(); ctx.arc(bx, by, 0.016 * s, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#4d5a55";
    ctx.fillText(medFor(sl).name, bx, by + 0.016 * s + 14);
  }
  ctx.textAlign = "start";
  if (!f) return;

  // 목표 병 현재 위치 (직접 입력에서 아직 목표를 모르면 생략)
  if (S.slot) {
    const [cx, cy] = P(f.bottle[0], f.bottle[1]);
    ctx.fillStyle = COLOR_HEX[S.scene.slots[S.slot].color];
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, 0.016 * s, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }

  // 실행 경로: 높이가 높을수록 진하게
  ctx.lineWidth = 2.5; ctx.lineCap = "round";
  for (let k = 1; k <= i; k++) {
    const a = S.frames[k - 1].ee, b = S.frames[k].ee;
    const [x0, y0] = P(a[0], a[1]), [x1, y1] = P(b[0], b[1]);
    const z = Math.max(0, Math.min(1, (b[2] - 0.02) / 0.12));
    ctx.strokeStyle = `rgba(15,123,108,${0.35 + 0.65 * z})`;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  }

  // 예측 경로 (가장 최근 추론): 실행 경로 위에 겹쳐 그린다
  let chunk = null;
  for (let k = i; k >= 0; k--) if (S.frames[k].chunk) { chunk = S.frames[k].chunk; break; }
  if (chunk) {
    ctx.strokeStyle = "#d9822b"; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
    ctx.beginPath();
    chunk.forEach((p, k) => { const [a, b] = P(p[0], p[1]); k ? ctx.lineTo(a, b) : ctx.moveTo(a, b); });
    ctx.stroke(); ctx.setLineDash([]);
    const [ex, ey] = P(chunk[chunk.length - 1][0], chunk[chunk.length - 1][1]);
    ctx.fillStyle = "#d9822b"; ctx.beginPath(); ctx.arc(ex, ey, 3.5, 0, Math.PI * 2); ctx.fill();
  }

  const [hx, hy] = P(f.ee[0], f.ee[1]);
  ctx.fillStyle = "#0f7b6c"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(hx, hy, 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#17201d"; ctx.font = "600 11px " + getComputedStyle(document.body).fontFamily;
  ctx.fillText(`높이 ${(f.ee[2] * 100).toFixed(1)} cm`, hx + 10, hy - 8);
}

/* 그리퍼 개폐와 병 높이 */
function drawSpark(i = -1) {
  const c = $("#spark");
  const [ctx, W, H] = fitCanvas(c);
  const pad = 6, T = S.duration || 8;
  const X = t => pad + (t / T) * (W - pad * 2);
  ctx.strokeStyle = "#edf0ee"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, H - pad); ctx.lineTo(W - pad, H - pad); ctx.stroke();
  if (i < 0) return;
  const fr = S.frames;
  const z0 = fr[0].bottle[2];
  const line = (val, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    for (let k = 0; k <= i; k++) {
      const y = H - pad - val(fr[k]) * (H - pad * 2);
      k ? ctx.lineTo(X(fr[k].t), y) : ctx.moveTo(X(fr[k].t), y);
    }
    ctx.stroke();
  };
  line(f => Math.min(1, f.grip / 100), "#6b5bd2");
  line(f => Math.max(0, Math.min(1, (f.bottle[2] - z0) / 0.1)), "#0f7b6c");
  // 추론 시점 눈금
  ctx.fillStyle = "rgba(217,130,43,.55)";
  for (let k = 0; k <= i; k++) if (fr[k].infer_ms != null) ctx.fillRect(X(fr[k].t) - 0.5, H - pad - 5, 1.5, 5);
  ctx.fillStyle = "#17201d";
  ctx.fillRect(X(fr[i].t) - 0.5, pad, 1, H - pad * 2);
}

/* ------------------------------------------------------------------ 보정 사진 (media/calib.json: demo/extract_human.py와 같은 보드 계산) */
async function buildCalib() {
  const C = await fetch("media/calib.json").then(r => (r.ok ? r.json() : null)).catch(() => null);
  if (!C) { $(".calib-fig").hidden = true; return; }
  $("#calib-img").src = C.image;
  const svg = $("#calib-svg");
  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, text) => {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text) e.textContent = text;
    svg.appendChild(e);
    return e;
  };
  const defs = el("defs", {});
  for (const [id, color] of [["ar-f", "#ff5a4f"], ["ar-l", "#3d8bff"]]) {
    const m = document.createElementNS(ns, "marker");
    Object.entries({ id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" })
      .forEach(([k, v]) => m.setAttribute(k, v));
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", "M0,0 L10,5 L0,10 z"); p.setAttribute("fill", color);
    m.appendChild(p); defs.appendChild(m);
  }
  for (const [x, y] of C.corners) el("circle", { cx: x, cy: y, r: 4.5, fill: "#3ccf6e", stroke: "#fff", "stroke-width": 1.5 });
  const [ox, oy] = C.board_origin;
  el("line", { x1: ox, y1: oy, x2: C.fwd[0], y2: C.fwd[1], stroke: "#ff5a4f", "stroke-width": 4, "marker-end": "url(#ar-f)" });
  el("line", { x1: ox, y1: oy, x2: C.left[0], y2: C.left[1], stroke: "#3d8bff", "stroke-width": 4, "marker-end": "url(#ar-l)" });
  el("circle", { cx: ox, cy: oy, r: 6, fill: "#fff", stroke: "#17201d", "stroke-width": 2 });
  el("text", { x: C.fwd[0] - 12, y: C.fwd[1] + 8, "text-anchor": "end" }, "로봇 앞 (x)");
  el("text", { x: C.left[0] - 4, y: C.left[1] - 10, "text-anchor": "middle" }, "로봇 왼쪽 (y)");
  el("text", { x: ox + 10, y: oy + 22 }, "보드 원점");
  $("#calib-cap").innerHTML =
    `촬영 전 보정 사진 · <b>초록 점</b>: 찾은 보드 코너 ${C.n_corners}개 (재투영 오차 ${C.reproj_px} px), `
    + `카메라–보드 ${C.cam_dist_cm} cm. 화살표는 로봇 좌표축 방향이고, 로봇 기준점은 보드 원점에서 `
    + `뒤로 ${C.offset_cm[0]} cm, 오른쪽으로 ${C.offset_cm[1]} cm (화면 아래, 사진 밖)입니다.`;
}

/* ------------------------------------------------------------------ human tab */
/* MediaPipe 손 관절 연결 (21점) */
const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const JOINT_KO = ["어깨 회전", "어깨 들기", "팔꿈치", "손목 굽힘", "손목 회전", "그리퍼"];

function buildHuman() {
  const h = S.manifest.human;
  const list = $("#h-list");
  const v = $("#v-human"), vr = $("#v-hrobot");
  const ov = $("#h-overlay"), tl = $("#hx-timeline");
  let src = "real", auto = false, X = null, raf = 0, lastK = -1;

  const show = () => {
    list.innerHTML = "";
    const items = src === "real" ? h.real : h.sim;
    items.forEach((it, k) => {
      const b = document.createElement("button");
      b.className = "h-item" + (k === 0 ? " active" : "");
      if (src === "real") {
        const n = h.real.filter((x, j) => x.slot === it.slot && j < k).length + 1;
        b.innerHTML = `<span>${slotKo(it.slot)} 병 옮기기 #${n}</span>`
          + (it.used === false ? `<span class="h-flag">학습 제외</span>` : `<small>${it.duration} s</small>`);
      } else {
        b.innerHTML = `<span>시뮬레이션 손 시연 #${k + 1}</span><small>MuJoCo</small>`;
      }
      b.addEventListener("click", () => play(it, b));
      list.appendChild(b);
    });
    if (items[0]) play(items[0], list.firstChild, auto);
    auto = true;
  };

  const play = async (it, btn, autoplay = true) => {
    $$(".h-item").forEach(x => x.classList.toggle("active", x === btn));
    X = null; lastK = -1;
    const real = src === "real" && it.extract;
    $("#h-robot-view").hidden = !real;
    $(".h-screens").classList.toggle("single", !real);
    $("#h-extract").hidden = !real;
    ov.hidden = !real;
    v.src = it.file;
    if (real) {
      vr.src = it.robot;
      X = await fetch(it.extract).then(r => r.json());
      const used = $("#hx-used");
      used.className = "hx-used " + (X.used ? "ok" : "no");
      used.textContent = X.used ? "학습에 사용" : "학습에서 제외 · 잡기/놓기 근처에서 IK 실패";
      $("#h-cap-human").textContent = `사람 영상 · 손에서 뽑아낸 점 (손 검출 ${Math.round(X.hand_found * 100)}%, 튀는 값 ${X.glitch}프레임)`;
    } else {
      vr.removeAttribute("src");
    }
    if (autoplay) v.play().catch(() => {});
    if (src === "real") {
      $("#h-title").textContent = "실제 사람 시연";
      $("#h-caption").innerHTML = `지시: <code>${it.instruction}</code> · RGB-D 카메라(Intel RealSense D435i) 영상입니다. `
        + `왼쪽 영상 위의 점과 아래 5단계가 학습 데이터를 만들 때(<code>scripts/build_human_dataset.py</code>)와 같은 계산입니다. `
        + `오른쪽은 그 결과로 나온 관절 각도를 시뮬레이션 로봇에 그대로 넣어 재생한 것입니다 (병 하나만 두고, 트레이는 손을 놓은 자리로 옮김).`;
    } else {
      $("#h-title").textContent = "시뮬레이션 손 시연";
      $("#h-caption").textContent = "실제 수집 전에 전체 파이프라인을 검증하려고 시뮬레이터 안의 손 모델로 만든 시연입니다. 로봇은 대기 자세로 두고 손이 병을 옮기며, 손 자세에 실제와 비슷한 추정 오차를 섞은 뒤 로봇 동작으로 바꿉니다.";
    }
    loop();
  };

  /* 로봇 영상은 사람 영상 시간을 따라간다 */
  v.addEventListener("play", () => { if (X) vr.play().catch(() => {}); loop(); });
  v.addEventListener("pause", () => vr.pause());
  v.addEventListener("seeking", () => { if (X) vr.currentTime = v.currentTime; });
  v.addEventListener("ratechange", () => (vr.playbackRate = v.playbackRate));
  $("#hx-overlay-on").addEventListener("change", () => { lastK = -1; draw(); });
  window.addEventListener("resize", () => { lastK = -1; draw(); });

  function loop() {
    cancelAnimationFrame(raf);
    const tick = () => {
      draw();
      if (X && !v.paused && Math.abs(vr.currentTime - v.currentTime) > 0.15) vr.currentTime = v.currentTime;
      if (!v.paused) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }
  v.addEventListener("seeked", () => { lastK = -1; draw(); });
  v.addEventListener("loadeddata", () => { lastK = -1; draw(); });

  function phaseAt(k) {
    if (k < X.s0) return ["대기 (손이 아직 안 움직임)", ""];
    if (k < X.ig - 25) return ["손 이동 중", ""];
    if (k < X.ig) return [`잡기 직전 → 그리퍼 엶 (잡기 ${(X.ig / X.fps).toFixed(1)}s)`, "hot"];
    if (k < X.ig + 6) return ["잡는 순간 감지 → 그리퍼 닫음", "hot"];
    if (k < X.idr) return [`옮기는 중 (놓기 ${(X.idr / X.fps).toFixed(1)}s)`, ""];
    if (k < X.idr + 8) return ["트레이 위 → 그리퍼 엶", "hot"];
    return ["놓음 → 대기 자세로", ""];
  }

  function draw() {
    if (!X) { const c = ov.getContext("2d"); c.clearRect(0, 0, ov.width, ov.height); return; }
    const k = Math.min(X.T - 1, Math.max(0, Math.floor(v.currentTime * X.fps)));
    if (k === lastK) return;
    lastK = k;
    const f = X.frames[k];
    drawOverlay(k, f);
    drawTimeline(k);
    // 단계별 값
    const set = (step, text, cls = "") => {
      const li = $(`.hx-steps li[data-step="${step}"]`);
      li.className = cls;
      li.querySelector("code").textContent = text;
    };
    set("hand", f.kp ? "관절 21개 찾음" : "손 못 찾음", f.kp ? "" : "bad");
    set("depth", f.z == null ? "깊이 없음" : `카메라에서 ${(f.z * 100).toFixed(0)} cm`
      + (f.flag === "glitch" ? "\n튀는 값 → 버리고 보간" : ""), f.flag ? "bad" : "");
    const p = f.p;
    set("robot", p[0] == null ? "—" : `앞 ${p[0].toFixed(1)} · 왼 ${p[1].toFixed(1)}\n높이 ${p[2].toFixed(1)} cm`
      + (f.clamp ? "\n(팔 닿는 범위로 당김)" : ""), f.clamp ? "warn" : "");
    const [ph, cls] = phaseAt(k);
    set("phase", ph, cls);
    const q = f.q;
    set("ik", (f.ik ? "" : "IK 실패 → 직전 자세 유지\n")
      + `${JOINT_KO[0]} ${q[0].toFixed(0)}° · ${JOINT_KO[1]} ${q[1].toFixed(0)}°\n${JOINT_KO[2]} ${q[2].toFixed(0)}° · ${JOINT_KO[3]} ${q[3].toFixed(0)}°\n그리퍼 ${q[5].toFixed(0)}%`,
      f.ik ? "" : "warn");
  }

  function fitCanvas(c) {
    const r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(r.width * dpr) || c.height !== Math.round(r.height * dpr)) {
      c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr);
    }
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [ctx, r.width, r.height];
  }

  function drawOverlay(k, f) {
    const [c, W, H] = fitCanvas(ov);
    c.clearRect(0, 0, W, H);
    if (!$("#hx-overlay-on").checked) return;
    const s = Math.min(W / 640, H / 480), ox = (W - 640 * s) / 2, oy = (H - 480 * s) / 2;
    const P = ([x, y]) => [ox + x * s, oy + y * s];
    const pinch = fr => fr.kp && [(fr.kp[4][0] + fr.kp[8][0]) / 2, (fr.kp[4][1] + fr.kp[8][1]) / 2];
    // 쥐는 점 자취 (최근 1.5초)
    c.lineWidth = 2.5; c.lineCap = "round";
    let prev = null;
    for (let j = Math.max(0, k - 45); j <= k; j++) {
      const q = pinch(X.frames[j]);
      if (!q || X.frames[j].flag) { prev = null; continue; }
      const pt = P(q);
      if (prev) {
        c.strokeStyle = `rgba(255, 196, 0, ${0.15 + 0.85 * (j - k + 45) / 45})`;
        c.beginPath(); c.moveTo(...prev); c.lineTo(...pt); c.stroke();
      }
      prev = pt;
    }
    if (!f.kp) return;
    const bad = f.flag === "glitch";
    const pts = f.kp.map(P);
    c.strokeStyle = bad ? "rgba(231, 76, 60, .9)" : "rgba(255,255,255,.85)";
    c.lineWidth = 1.6;
    for (const [a, b] of HAND_EDGES) { c.beginPath(); c.moveTo(...pts[a]); c.lineTo(...pts[b]); c.stroke(); }
    for (let i = 0; i < 21; i++) {
      c.fillStyle = bad ? "#e74c3c" : i === 4 || i === 8 ? "#ffc400" : "rgba(255,255,255,.95)";
      c.beginPath(); c.arc(...pts[i], i === 4 || i === 8 ? 4 : 2.4, 0, Math.PI * 2); c.fill();
    }
    // 엄지 끝 - 검지 끝, 그 중간 = 쥐는 점
    const g = P(pinch(f));
    c.strokeStyle = "#ffc400"; c.lineWidth = 1.5; c.setLineDash([3, 3]);
    c.beginPath(); c.moveTo(...pts[4]); c.lineTo(...pts[8]); c.stroke(); c.setLineDash([]);
    const grab = k >= X.ig && k < X.idr;
    c.fillStyle = grab ? "#0f7b6c" : "#ffc400"; c.strokeStyle = "#fff"; c.lineWidth = 2;
    c.beginPath(); c.arc(...g, 7, 0, Math.PI * 2); c.fill(); c.stroke();
    // 라벨
    const label = bad ? "튀는 값 → 버림" : `쥐는 점 · ${f.z != null ? (f.z * 100).toFixed(0) + " cm" : "깊이 없음"}${grab ? " · 잡는 중" : ""}`;
    c.font = "600 12px system-ui, sans-serif";
    const tw = c.measureText(label).width;
    const lx = Math.min(W - tw - 14, g[0] + 12), ly = Math.max(18, g[1] - 14);
    c.fillStyle = "rgba(20,26,24,.78)";
    c.beginPath(); c.roundRect(lx - 6, ly - 13, tw + 12, 19, 5); c.fill();
    c.fillStyle = bad ? "#ff8a80" : "#fff"; c.fillText(label, lx, ly + 1);
  }

  function drawTimeline(k) {
    const [c, W, H] = fitCanvas(tl);
    c.clearRect(0, 0, W, H);
    const pad = 4, top = 14, bot = H - 16;
    const x = j => pad + (W - 2 * pad) * j / (X.T - 1);
    const y = g => bot - (bot - top) * g / 40;
    c.fillStyle = "#f4f6f5"; c.fillRect(pad, top, W - 2 * pad, bot - top);
    // 잡고 있는 구간
    c.fillStyle = "rgba(15,123,108,.12)"; c.fillRect(x(X.ig), top, x(X.idr) - x(X.ig), bot - top);
    X.frames.forEach((f, j) => {
      if (f.flag) { c.fillStyle = "#c0392b"; c.fillRect(x(j) - 1, bot - 9, 2, 9); }
      if (!f.ik) { c.fillStyle = "#d9822b"; c.fillRect(x(j) - 1, top, 2, 9); }
    });
    c.strokeStyle = "#6b5bd2"; c.lineWidth = 1.8; c.beginPath();
    X.frames.forEach((f, j) => (j ? c.lineTo(x(j), y(f.q[5])) : c.moveTo(x(j), y(f.q[5]))));
    c.stroke();
    c.font = "600 11px system-ui, sans-serif"; c.fillStyle = "#4d5a55"; c.textAlign = "center";
    for (const [j, t] of [[X.s0, "움직임 시작"], [X.ig, "잡기"], [X.idr, "놓기"]]) {
      c.strokeStyle = "#85918c"; c.setLineDash([2, 3]); c.beginPath(); c.moveTo(x(j), top); c.lineTo(x(j), bot); c.stroke(); c.setLineDash([]);
      c.fillText(t, Math.min(W - 30, Math.max(30, x(j))), H - 3);
    }
    c.textAlign = "left";
    c.strokeStyle = "#17201d"; c.lineWidth = 2; c.beginPath(); c.moveTo(x(k), top - 4); c.lineTo(x(k), bot + 2); c.stroke();
    c.fillStyle = "#17201d"; c.fillText(`${(k / X.fps).toFixed(1)}s`, Math.min(W - 34, x(k) + 4), 10);
  }

  $$("#h-source .mode-btn").forEach(b => b.addEventListener("click", () => {
    src = b.dataset.src;
    $$("#h-source .mode-btn").forEach(x => x.classList.toggle("active", x === b));
    show();
  }));
  show();
}

window.addEventListener("resize", () => { const i = S.shown; drawTraj(i); drawSpark(i); });
init().catch(err => {
  document.body.insertAdjacentHTML("afterbegin",
    `<p style="background:#fbeae8;padding:12px 20px;margin:0">데이터를 불러오지 못했습니다. <code>python demo/server.py</code>로 열었는지 확인하세요. (${err})</p>`);
});
