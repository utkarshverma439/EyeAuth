// Copyright 2026 Utkarsh Verma
// Licensed under the Apache License, Version 2.0 (see LICENSE). SPDX-License-Identifier: Apache-2.0
//
// Auvora EyeAuth web client: sign in / sign up, profile, and hands-free face capture.
// Capture: each camera frame is checked by the server (quality + liveness only); good frames are collected
// automatically and submitted when there are enough. The server re-checks everything; nothing here is trusted.
"use strict";

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const RING = 653.5;

const state = { config: null, profile: null, capture: null };

// ---------------- API ----------------
async function api(path, body) {
  const opts = body === undefined ? { credentials: "same-origin" }
    : { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  let data;
  try { data = await res.json(); } catch { data = { ok: false, message: "Unexpected server response." }; }
  data.status = res.status;
  return data;
}

function toast(msg) {
  const t = $("toast");
  t.textContent = msg; t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 3200);
}

function formError(id, msg) {
  const el = $(id);
  el.textContent = msg || ""; el.hidden = !msg;
}

// ---------------- screens ----------------
function showAuth(which = "signin") {
  if (which === "signin") prewarmIfAllowed();
  $("appScreen").hidden = true;
  $("authScreen").hidden = false;
  $("signinCard").hidden = which !== "signin";
  $("signupCard").hidden = which !== "signup";
  formError("siError"); formError("suError");
  setTimeout(() => (which === "signin" ? $("siUser") : $("suUser")).focus(), 30);
}

async function showApp(welcome) {
  const me = await api("/api/me");
  if (!me.ok) return showAuth("signin");
  state.profile = me;
  $("authScreen").hidden = true;
  $("appScreen").hidden = false;
  renderProfile();
  const banner = $("welcomeBanner");
  if (welcome) {
    banner.textContent = "";
    banner.append(welcome.prefix, Object.assign(document.createElement("b"), { textContent: me.user_id }), welcome.suffix || "");
    banner.hidden = false;
  } else banner.hidden = true;
}

// ---------------- sign in / sign up ----------------
$("toSignup").onclick = () => showAuth("signup");
$("toSignin").onclick = () => showAuth("signin");

$("signinForm").onsubmit = async (e) => {
  e.preventDefault();
  const user = $("siUser").value.trim(), password = $("siPass").value;
  if (!user || !password) return formError("siError", "Enter your user name and password.");
  $("siBtn").disabled = true;
  try {
    const d = await api("/api/login", { user, password });
    if (!d.ok) return formError("siError", d.message);
    $("siPass").value = "";
    await showApp({ prefix: "Welcome back, ", suffix: "." });
  } finally { $("siBtn").disabled = false; }
};

$("signupForm").onsubmit = async (e) => {
  e.preventDefault();
  const user = $("suUser").value.trim(), password = $("suPass").value, again = $("suPass2").value;
  if (!user) return formError("suError", "Choose a user name.");
  if (password !== again) return formError("suError", "The passwords do not match.");
  $("suBtn").disabled = true;
  try {
    const d = await api("/api/signup", { user, password });
    if (!d.ok) return formError("suError", d.message);
    $("suPass").value = $("suPass2").value = "";
    await showApp({ prefix: "Account created. Welcome, ", suffix: ". Set up Face ID below to sign in with a glance." });
  } finally { $("suBtn").disabled = false; }
};

$("faceIdBtn").onclick = () => startCapture({
  purpose: "login",
  title: "Face ID",
  subtitle: "Look at the camera. You may cover your mouth and nose.",
  onSuccess: () => showApp({ prefix: "Welcome back, ", suffix: ". Signed in with Face ID." }),
  alt: { label: "Use password instead", run: () => { closeCapture(); showAuth("signin"); } },
});
$("faceIdBtn").addEventListener("pointerenter", prewarm);
$("faceIdBtn").addEventListener("focus", prewarm);

$("signOutBtn").onclick = async () => {
  await api("/api/logout", {});
  state.profile = null;
  showAuth("signin");
  toast("Signed out.");
};

// ---------------- profile ----------------
function renderProfile() {
  const p = state.profile;
  const initial = p.user_id.slice(0, 1);
  $("navAvatar").textContent = $("pAvatar").textContent = initial;
  $("navName").textContent = $("pName").textContent = p.user_id;
  $("pSince").textContent = p.created_at ? `Member since ${new Date(p.created_at * 1000).toLocaleDateString(undefined, { dateStyle: "long" })}` : "";
  $("maxV").textContent = p.max_variants;

  const badges = $("pBadges");
  badges.innerHTML = "";
  const n = p.variants.length;
  badges.append(badge(n ? "ok" : "warn", n ? `Face ID · ${n} of ${p.max_variants} looks` : "Face ID not set up", "i-faceid"),
                badge(p.has_password ? "ok" : "warn", p.has_password ? "Password set" : "No password", "i-lock"));

  const slots = $("slots");
  slots.innerHTML = "";
  p.variants.forEach((name, i) => {
    const el = document.createElement("div");
    el.className = "slot";
    el.innerHTML = `<span class="slot-icon"><svg><use href="#i-check"/></svg></span><h3></h3><p class="muted"></p>
      <div class="slot-actions"><button class="btn ghost small" type="button">Remove</button></div>`;
    el.querySelector("h3").textContent = name;
    el.querySelector("p").textContent = i === 0 ? "Primary look" : "Additional look";
    el.querySelector("button").onclick = () => removeVariant(name);
    slots.appendChild(el);
  });
  for (let i = n; i < p.max_variants; i++) {
    const el = document.createElement("button");
    el.type = "button";
    el.className = "slot empty";
    el.innerHTML = `<span class="slot-icon"><svg><use href="#i-plus"/></svg></span><h3></h3><p class="muted"></p>`;
    el.querySelector("h3").textContent = n === 0 && i === 0 ? "Set up Face ID" : "Add a look";
    el.querySelector("p").textContent = n === 0 && i === 0 ? "Register your usual look" : "Glasses, mask, low light…";
    el.onclick = openPicker;
    slots.appendChild(el);
  }

  $("pwNote").textContent = p.has_password ? "Change the password you use to sign in." : "Set a password as a backup to Face ID.";
  $("pwCurrentWrap").hidden = !p.has_password;
  $("pwBtn").textContent = p.has_password ? "Update password" : "Set password";

}

function badge(kind, text, icon) {
  const b = document.createElement("span");
  b.className = `badge ${kind}`;
  b.innerHTML = `<svg><use href="#${icon}"/></svg><span></span>`;
  b.querySelector("span").textContent = text;
  return b;
}

function openPicker() {
  const p = state.profile;
  const chips = $("pickerChips");
  chips.innerHTML = "";
  for (const name of p.variant_names) {
    if (p.variants.includes(name) && name !== "Other") continue;
    const c = document.createElement("button");
    c.type = "button"; c.className = "chip"; c.textContent = name === "Other" ? "Something else…" : name;
    c.onclick = () => {
      if (name === "Other") { $("pickerCustomWrap").hidden = false; $("pickerCustom").focus(); return; }
      registerLook(name);
    };
    chips.appendChild(c);
  }
  $("pickerCustomWrap").hidden = true;
  $("picker").hidden = false;
  prewarm();
  $("picker").scrollIntoView({ behavior: "smooth", block: "nearest" });
}
$("pickerCancel").onclick = () => ($("picker").hidden = true);
$("pickerCustomGo").onclick = () => {
  const name = $("pickerCustom").value.trim();
  if (name) registerLook(name);
};

function registerLook(name) {
  $("picker").hidden = true;
  const first = state.profile.variants.length === 0;
  startCapture({
    purpose: "enroll",
    variant: name,
    title: first ? "Set up Face ID" : `Add look: ${name}`,
    subtitle: name === "Mask / covered" ? "Wear your mask and look at the camera."
      : name === "Glasses" ? "Wear your glasses and look at the camera." : "Look at the camera. It captures automatically.",
    onSuccess: async () => { await showApp(); toast(first ? "Face ID is ready. Next time, sign in with a glance." : `Look "${name}" added.`); },
  });
}

async function removeVariant(name) {
  const last = state.profile.variants.length === 1;
  if (!confirm(`Remove the look "${name}"?` + (last ? " Face ID sign-in will be turned off until you register again." : ""))) return;
  const d = await api("/api/face/remove", { variant: name });
  if (d.status === 401) return showAuth("signin");
  toast(d.message || "Done.");
  await showApp();
}

$("pwForm").onsubmit = async (e) => {
  e.preventDefault();
  const d = await api("/api/password", { current: $("pwCurrent").value, new: $("pwNew").value });
  if (d.status === 401) return showAuth("signin");
  if (!d.ok) return formError("pwError", d.message);
  formError("pwError");
  $("pwCurrent").value = $("pwNew").value = "";
  toast(d.message);
  await showApp();
};

$("deleteBtn").onclick = async () => {
  const p = state.profile;
  const password = p.has_password ? prompt("Enter your password to delete the account:") : null;
  if (p.has_password && password === null) return;
  if (!p.has_password && !confirm("Delete your account and all face data? This cannot be undone.")) return;
  const d = await api("/api/account/delete", { password });
  if (!d.ok) return toast(d.message);
  showAuth("signup");
  toast("Account deleted.");
};

// ---------------- Face ID capture (streaming, automatic) ----------------
// Frames are streamed to a server-side capture session that analyses each frame once and decides as soon as
// enough good frames have arrived. Two requests are kept in flight so encoding/upload overlaps analysis.
const TICKS = 72;
const IN_FLIGHT = 3;

(function buildTicks() {
  const svg = $("ticks");
  const NS = "http://www.w3.org/2000/svg";
  for (let i = 0; i < TICKS; i++) {
    const a = (i / TICKS) * Math.PI * 2 - Math.PI / 2;
    const l = document.createElementNS(NS, "line");
    l.setAttribute("x1", 160 + Math.cos(a) * 140); l.setAttribute("y1", 160 + Math.sin(a) * 140);
    l.setAttribute("x2", 160 + Math.cos(a) * 154); l.setAttribute("y2", 160 + Math.sin(a) * 154);
    svg.appendChild(l);
  }
})();

let litTicks = 0;
function setTicks(fraction, kind) {
  // ticks light up in a quick clockwise wave from the last lit tick, which reads as continuous motion
  const svg = $("ticks");
  const lit = Math.round(Math.max(0, Math.min(1, fraction)) * TICKS);
  const step = kind === "ok" ? 2 : 6;
  [...svg.children].forEach((l, i) => {
    l.style.setProperty("--d", `${Math.max(0, i - litTicks) * step}ms`);
    l.classList.toggle("on", i < lit);
  });
  litTicks = lit;
  svg.classList.toggle("ok", kind === "ok");
  svg.classList.toggle("warn", kind === "warn");
  svg.classList.toggle("bad", kind === "bad");
}

function ticksIn() {                               // sweep the ring in as the window opens
  const svg = $("ticks");
  svg.classList.remove("in");
  [...svg.children].forEach((l, i) => l.style.setProperty("--d", `${i * 3}ms`));
  void svg.getBoundingClientRect();
  svg.classList.add("in");
}

function status(text, kind) {
  const s = $("capStatus");
  s.textContent = text;
  s.className = "fid-status" + (kind ? " " + kind : "");
}

function modalState(name) {
  const m = $("capture");
  for (const c of ["idle", "capturing", "success", "failed"]) m.classList.toggle(c, c === name);
}

// Only send each camera frame once: frames are counted as the video presents them, and every request takes the
// newest frame nobody has sent yet. (Sending the same frame twice would look like a frozen, injected feed.)
let frameSeq = 0, sentSeq = 0, frameWatch = false;
function watchFrames() {
  if (frameWatch) return;
  frameWatch = true;
  const v = $("video");
  if (v.requestVideoFrameCallback) {
    const tick = () => { frameSeq++; if (v.srcObject) v.requestVideoFrameCallback(tick); else frameWatch = false; };
    v.requestVideoFrameCallback(tick);
  } else {
    let last = -1;
    const poll = () => {
      if (!v.srcObject) { frameWatch = false; return; }
      if (v.currentTime !== last) { last = v.currentTime; frameSeq++; }
      setTimeout(poll, 8);
    };
    poll();
  }
}
async function freshFrame() {
  watchFrames();
  const t0 = performance.now();
  while (frameSeq <= sentSeq && performance.now() - t0 < 250) await sleep(5);
  sentSeq = frameSeq;
  return grab();
}

function cameraLabel() {
  const s = $("video").srcObject;
  const t = s && s.getVideoTracks && s.getVideoTracks()[0];
  return t ? t.label : "";
}

function showArrow(direction) {
  const a = $("fidArrow");
  if (!direction) { a.hidden = true; return; }
  a.hidden = false;
  a.className = "fid-arrow " + direction;        // the preview is mirrored, so the person's left is screen left
}

function grab() {
  const v = $("video");
  const scale = Math.min(1, 640 / v.videoWidth);
  const c = grab.canvas || (grab.canvas = document.createElement("canvas"));
  c.width = Math.round(v.videoWidth * scale); c.height = Math.round(v.videoHeight * scale);
  c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.82);
}

let camStop = null;
async function openCamera() {
  clearTimeout(camStop);
  const v = $("video");
  if (!v.srcObject) {
    v.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
  }
  if (v.readyState < 2) await new Promise((r) => (v.onloadeddata = r));
}

function releaseCamera(afterMs = 20000) {          // keep it warm briefly so a retry starts instantly
  clearTimeout(camStop);
  camStop = setTimeout(() => {
    const v = $("video");
    if (v.srcObject) v.srcObject.getTracks().forEach((t) => t.stop());
    v.srcObject = null;
  }, afterMs);
}

function prewarm() {                               // start the camera as the pointer reaches a Face ID control
  if (!$("video").srcObject) openCamera().then(() => releaseCamera(15000)).catch(() => {});
}

async function prewarmIfAllowed() {               // already allowed: have the camera ready before the click
  try {
    const p = await navigator.permissions.query({ name: "camera" });
    if (p.state === "granted") prewarm();
  } catch { /* permissions API not available: warm on hover instead */ }
}

function closeCapture() {
  if (state.capture) state.capture.cancelled = true;
  state.capture = null;
  releaseCamera();
  $("capture").hidden = true;
}

$("capCancel").onclick = closeCapture;
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("capture").hidden) closeCapture(); });

async function startCapture(opts) {
  const run = { cancelled: false };
  state.capture = run;
  state.lastCapture = opts;
  $("capTitle").textContent = opts.title;
  $("capSub").textContent = opts.subtitle;
  $("capRetry").hidden = $("capAlt").hidden = $("camDone").hidden = true;
  $("fidCard").classList.remove("shake");
  litTicks = 0; setTicks(0); ticksIn(); modalState("idle");
  status($("video").srcObject ? "Looking for you…" : "Starting camera…");
  $("capture").hidden = false;

  showArrow(null);
  try { await openCamera(); } catch (e) {
    return fail(e && e.name === "NotAllowedError" ? "Camera access is blocked. Allow it in the browser's site settings."
      : "Camera not available. Close other apps using it and try again.");
  }
  const st = await api("/api/capture/start", { purpose: opts.purpose, variant: opts.variant, camera_label: cameraLabel() });
  if (run.cancelled) return;
  if (st.status === 401) { closeCapture(); return showAuth("signin"); }
  if (!st.ok) return fail(st.message || "Couldn't start. Try again.");

  modalState("capturing");
  status("Looking for you…");
  const t0 = performance.now();
  let finished = null, finalizing = false, badStreak = 0, sawFace = false;

  async function pump() {
    while (!run.cancelled && !finished && !finalizing) {
      if (performance.now() - t0 > 40000) {
        finished = { ok: false, done: true, message: "Couldn't get a clear view. Check the light and try again." };
        break;
      }
      const r = await api("/api/capture/frame", { capture_id: st.capture_id, frame: await freshFrame() }).catch(() => null);
      if (run.cancelled || finished) return;
      if (!r) continue;
      if (r.status === 401) { finished = { ok: false, signedOut: true }; break; }
      if (r.done) { finished = r; break; }
      if (r.finalizing) {                       // another in-flight frame is making the decision: stop sending
        finalizing = true;
        setTicks(1); status(opts.purpose === "login" ? "Verifying…" : "Saving…");
        break;
      }
      if (r.face || r.challenge) sawFace = true;
      if (r.challenge) {                         // active anti-spoofing: follow the arrow
        showArrow(r.challenge.phase === "turn" ? r.challenge.direction : null);
        setTicks(r.progress);
        status(r.hint);
        continue;
      }
      showArrow(null);
      if (r.live) badStreak = 0; else badStreak++;
      setTicks(r.progress, r.live || r.progress === 0 ? "" : "warn");
      if (r.live) status("Hold still…");
      else if (badStreak >= 2 || !sawFace) status(r.hint || "Adjust your position");
    }
  }
  await Promise.all(Array.from({ length: IN_FLIGHT }, pump));
  if (run.cancelled) return;
  if (!finished) finished = { ok: false, message: "That didn't work. Try again." };
  if (finished.signedOut) { closeCapture(); return showAuth("signin"); }
  showArrow(null);
  if (finished.ok) {
    setTicks(1, "ok"); modalState("success");
    $("camDone").hidden = false;
    status(opts.purpose === "login" ? `Welcome back, ${finished.user_id}` : "Face ID saved", "ok");
    await sleep(380);
    closeCapture();
    return opts.onSuccess(finished);
  }
  return fail(finished.message || "That didn't work. Try again.");

  function fail(msg) {
    modalState("failed");
    setTicks(1, "bad");
    status(msg, "bad");
    const card = $("fidCard");
    card.classList.remove("shake"); void card.offsetWidth; card.classList.add("shake");
    $("capRetry").hidden = false;
    if (opts.alt) { $("capAlt").textContent = opts.alt.label; $("capAlt").hidden = false; }
  }
}

$("capRetry").onclick = () => state.lastCapture && startCapture(state.lastCapture);
$("capAlt").onclick = () => state.lastCapture && state.lastCapture.alt && state.lastCapture.alt.run();

// ---------------- 3D brand stage: tilt toward the pointer ----------------
(function tilt() {
  const hero = $("hero"), el = $("tilt");
  if (!hero || !el || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  let frame = 0;
  hero.addEventListener("pointermove", (e) => {
    const r = hero.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width - 0.5, y = (e.clientY - r.top) / r.height - 0.5;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      el.style.setProperty("--ry", `${(x * 26).toFixed(2)}deg`);
      el.style.setProperty("--rx", `${(-y * 18).toFixed(2)}deg`);
    });
  });
  hero.addEventListener("pointerleave", () => {
    el.style.setProperty("--ry", "-8deg");
    el.style.setProperty("--rx", "6deg");
  });
})();

// ---------------- start ----------------
(async function init() {
  state.config = await api("/api/config");
  const c = state.config;
  $("levelNote").textContent = `${c.level.charAt(0).toUpperCase() + c.level.slice(1)} security level`;
  const me = await api("/api/me");
  if (me.ok) { state.profile = me; await showApp(); } else showAuth("signin");
})().catch(() => { document.body.textContent = "Cannot reach the Auvora EyeAuth server."; });
