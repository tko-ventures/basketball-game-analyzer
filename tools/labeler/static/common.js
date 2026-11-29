/* Shared client helpers for standalone labeller pages. */
"use strict";

const $ = (id) => document.getElementById(id);

function teamColor(t) {
  return t === "home" ? "#e55353" : t === "away" ? "#4a90e2" : "#9c9b92";
}

function setStatus(text, cls = "") {
  const s = $("status");
  if (!s) return;
  s.textContent = text;
  s.className = cls || "";
}

function sameBox(a, b, tol = 0.6) {
  return Boolean(a && b && a.every((v, i) => Math.abs(v - b[i]) < tol));
}

function toast(msg, errOrMs = false) {
  const t = $("toast");
  if (!t) return;
  const isErr = errOrMs === true;
  const ms = typeof errOrMs === "number" ? errOrMs : (isErr ? 4000 : 1600);
  t.textContent = msg;
  t.className = isErr ? "err" : "";
  t.style.opacity = 1;
  clearTimeout(toast.h);
  toast.h = setTimeout(() => { t.style.opacity = 0; }, ms);
}

function touchActive(state) {
  const now = Date.now();
  if (state.lastInput && now - state.lastInput < 60000) state.active += (now - state.lastInput) / 1000;
  state.lastInput = now;
}

async function apiJson(path, body, checkOk = true) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  const j = await r.json();
  if (checkOk && !r.ok) throw new Error(j.error || r.status);
  return j;
}
