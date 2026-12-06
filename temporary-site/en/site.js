(() => {
'use strict';
const D = document, W = window;
const q = (s, r = D) => r?.querySelector(s);
const qa = (s, r = D) => [...r.querySelectorAll(s)];
const gid = id => D.getElementById(id);
const on = (t, ev, fn, opt) => t?.addEventListener(ev, fn, opt), sa = (e, k, v) => e.setAttribute(k, String(v)), ga = (e, k) => e?.getAttribute(k), rc = e => e.getBoundingClientRect(), foc = e => e?.focus({preventScroll: true}), sp = (e, k, v) => e?.style.setProperty(k, v), cl = e => e.classList, tx = (e, v) => { if (e) e.textContent = v; };
const mk = (tag, cls, txt) => { const e = D.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; };
const fmt = (tpl, ...a) => { let i = 0; return tpl.replace(/%s/g, () => String(a[i++] ?? '')); };
const sounds = qa('.sound-option audio');
const videos = qa('.vocal-tract-demo video, .release-video video');
const media = [...sounds, ...videos];
const pauseAll = (keep = null) => { for (const m of media) if (m !== keep && !m.paused) m.pause(); };
// 1. Spectrogram preview
(() => {
let active = null, anchor = null, pinned = false, timer = 0, sup = 0;
const pos = () => {
 if (!active || !anchor) return;
 if (innerWidth <= 767 || pinned) {
  active.style.left = active.style.top = active.style.maxHeight = '';
  active.classList.add('is-sheet');
  return;
 }
 active.classList.remove('is-sheet');
 active.style.maxHeight = 'calc(100dvh - 24px)';
 const r = rc(anchor), w = active.offsetWidth, g = 14, m = 12;
 let x = r.right + g, y;
 if (x + w > innerWidth - m) x = r.left - w - g;
 if (x < m) {
  x = Math.min(innerWidth - w - m, Math.max(m, r.left));
  const bl = innerHeight - r.bottom - m - g, ab = r.top - m - g, useBl = bl >= ab;
  active.style.maxHeight = Math.max(220, useBl ? bl : ab) + 'px';
  y = useBl ? r.bottom + g : Math.max(m, r.top - active.offsetHeight - g);
 } else y = Math.max(m, Math.min(r.top - 30, innerHeight - active.offsetHeight - m));
 active.style.left = x + 'px'; active.style.top = y + 'px';
};
const close = (refocus = false) => {
 clearTimeout(timer);
 const back = anchor;
 if (active) { active.hidden = true; active.classList.remove('is-sheet'); }
 if (anchor) sa(anchor, 'aria-expanded', false);
 active = anchor = null; pinned = false;
 if (refocus && back) { sup = 1; foc(back); setTimeout(() => { sup = 0; }, 160); }
};
const deferClose = () => {
 if (pinned) return;
 clearTimeout(timer);
 timer = setTimeout(() => { if (!active?.contains(D.activeElement) && D.activeElement !== anchor) close(); }, 160);
};
qa('.next-example').forEach(card => {
 const pv = q('.next-spectrum-preview', card);
 if (!pv) return;
 const closeB = q('.next-spectrum-close', pv);
 const show = (trg, route, pin) => {
  clearTimeout(timer);
  if (active && active !== pv) close();
  if (anchor && anchor !== trg) sa(anchor, 'aria-expanded', false);
  active = pv; anchor = trg; pinned = pin;
  pv.hidden = false; sa(trg, 'aria-expanded', true);
  qa('[data-spectrum-kind]', pv).forEach(r => r.classList.toggle('is-active', Boolean(route) && r.dataset.spectrumKind === route));
  qa('img', pv).forEach(i => { i.loading = 'eager'; });
  pos();
  if (pin) foc(closeB);
 };
 qa('[data-spectrum-route]', card).forEach(b => {
  on(b, 'pointerenter', e => { if (e.pointerType !== 'touch' && !pinned && !sup) show(b, b.dataset.spectrumRoute, 0); });
  on(b, 'focus', () => { if (!sup && !pinned && matchMedia('(hover: hover) and (pointer: fine)').matches) show(b, b.dataset.spectrumRoute, 0); });
  on(b, 'pointerleave', e => { if (e.pointerType !== 'touch') deferClose(); });
  on(b, 'blur', deferClose);
 });
 on(pv, 'pointerenter', () => clearTimeout(timer)); on(pv, 'pointerleave', deferClose);
 on(pv, 'focusin', () => clearTimeout(timer)); on(pv, 'focusout', deferClose);
 on(closeB, 'click', () => close(1));
});
on(W, 'keydown', e => { if (e.key === 'Escape' && active) { e.preventDefault(); close(1); } });
on(W, 'pointerdown', e => { if (active && !active.contains(e.target) && e.target !== anchor && !anchor?.contains(e.target)) close(); });
on(W, 'scroll', () => { if (active && !pinned) pos(); }, {passive: true});
on(W, 'resize', pos, {passive: true});
})();
// 2. Hero & UI
(() => {
const red = matchMedia('(prefers-reduced-motion: reduce)'), hero = q('.hero');
let pf = 0;
on(hero, 'pointermove', e => {
 if (red.matches || e.pointerType === 'touch') return;
 cancelAnimationFrame(pf);
 pf = requestAnimationFrame(() => {
  const r = rc(hero);
  sp(hero, '--pointer-x', String(((e.clientX - r.left) / r.width - 0.5) * 2));
  sp(hero, '--pointer-y', String(((e.clientY - r.top) / r.height - 0.5) * 2));
 });
}, {passive: true});
const resetPtr = () => { cancelAnimationFrame(pf); sp(hero, '--pointer-x', '0'); sp(hero, '--pointer-y', '0'); };
on(hero, 'pointerleave', resetPtr); on(red, 'change', resetPtr);
qa('.screen-stack').forEach(st => {
 const cards = qa('.stack-card', st);
 if (cards.length < 2) return;
 const front = cards.length - 1, strip = mk('div', 'stack-thumbs');
 sa(strip, 'role', 'group'); sa(strip, 'aria-label', "Switch preview screenshot");
 const act = idx => {
  cards.forEach((c, i) => c.classList.toggle('is-front', i === idx));
  qa('button', strip).forEach(b => sa(b, 'aria-pressed', Number(b.dataset.cardIndex) === idx));
 };
 cards.map((_, i) => i).reverse().forEach((ci, p) => {
  const c = cards[ci], sImg = q('img', c), b = mk('button', 'stack-thumb');
  b.type = 'button'; b.dataset.cardIndex = String(ci);
  sa(b, 'aria-pressed', ci === front); sa(b, 'aria-label', c.dataset.caption || sImg?.alt || '');
  const th = mk('img'); th.src = ga(sImg, 'src'); th.alt = ''; th.loading = 'lazy'; th.width = 160; th.height = 90;
  b.append(th); on(b, 'click', () => act(ci)); strip.append(b);
  if (p === 0) c.classList.add('is-front');
 });
 q('.stack-deck', st)?.after(strip);
});
const stages = qa('.screen-stage');
let fr = 0;
const posSc = () => {
 fr = 0;
 if (red.matches) return;
 const h = innerHeight;
 for (const s of stages) {
  const r = rc(s);
  if (r.bottom < 0 || r.top > h) continue;
  sp(s, '--angle', Math.min(1.25, 0.16 + Math.abs((r.top + r.height / 2 - h / 2) / h) * 1.35).toFixed(3));
 }
};
const qPos = () => { if (!fr) fr = requestAnimationFrame(posSc); };
qa('.chapter-divider, .faq-list details, .site-stats').forEach(e => e.classList.add('reveal'));
for (const s of ['.reference-grid', '.lab-grid', '.faq-list', '.contact-cards', '.upcoming-pipeline']) {
 const g = q(s);
 if (g) [...g.children].forEach((e, i) => { e.classList.add('reveal'); sp(e, '--reveal-delay', Math.min(i, 3) * 65 + 'ms'); });
}
let hv = true;
const syncA = () => {
 const p = D.hidden || !hv || red.matches, vt = q('.hero-tract-svg', hero);
 hero?.classList.toggle('motion-paused', p);
 if (vt?.pauseAnimations) p ? vt.pauseAnimations() : vt.unpauseAnimations();
};
if (hero && 'IntersectionObserver' in W) new IntersectionObserver(es => { hv = es[0].isIntersecting; syncA(); }).observe(hero);
on(D, 'visibilitychange', syncA); on(red, 'change', syncA); syncA();
if ('IntersectionObserver' in W && !red.matches) {
 const obs = new IntersectionObserver(es => {
  for (const e of es) if (e.isIntersecting) { e.target.classList.add('is-visible'); obs.unobserve(e.target); }
 }, {threshold: 0.07, rootMargin: '0px 0px -20px 0px'});
 D.documentElement.classList.add('motion-ready');
 qa('.reveal').forEach(e => obs.observe(e));
 on(red, 'change', e => { if (e.matches) { D.documentElement.classList.remove('motion-ready'); obs.disconnect(); } qPos(); });
}
on(W, 'scroll', qPos, {passive: true}); on(W, 'resize', qPos, {passive: true}); qPos();
D.documentElement.classList.add('tour-ready');
const pMap = new Map(), rv = n => { n.querySelectorAll('.reveal').forEach(r => r.classList.add('is-visible')); qPos(); };
qa('.tour-chapter').forEach(c => {
 const ts = [...c.querySelectorAll('.tour-tab[role="tab"]')], sel = (t, mv) => {
  ts.forEach(b => {
   const onT = b === t, p = gid(ga(b, 'aria-controls') || '');
   sa(b, 'aria-selected', onT); b.tabIndex = onT ? 0 : -1;
   if (p) { p.hidden = !onT; if (onT) rv(p); }
  });
  if (mv) t.focus(); else qPos();
 };
 ts.forEach((b, i) => {
  const p = gid(ga(b, 'aria-controls') || '');
  if (p) pMap.set(p, () => sel(b));
  on(b, 'click', () => sel(b));
  on(b, 'keydown', e => {
   const k = {ArrowRight: (i + 1) % ts.length, ArrowLeft: (i + ts.length - 1) % ts.length, Home: 0, End: ts.length - 1}[e.key];
   if (k != null) { e.preventDefault(); sel(ts[k], 1); }
  });
 });
 sel(ts.find(b => ga(b, 'aria-selected') === 'true') || ts[0]);
});
qa('.upcoming-item, .faq-drawer').forEach(d => on(d, 'toggle', () => {
 if (d.open) rv(d);
 const a = q('.faq-drawer-action', d);
 if (a) a.textContent = d.open ? "Collapse Q&A" : "Expand Q&A";
}));
const openT = h => { try {
 const el = h && gid(decodeURIComponent(h.replace(/^#/, ''))), up = el?.closest('.upcoming-item,.faq-drawer') || (el?.id === 'faq' && q('.faq-drawer', el));
 if (!el) return;
 pMap.get(el.closest('.tour-panel'))?.();
 if (up) { up.open = true; rv(up); }
} catch {} };
on(D, 'click', e => openT(ga(e.target.closest('a[href^="#"]'), 'href')));
on(W, 'hashchange', () => openT(location.hash)); openT(location.hash);
const dlg = gid('screen-viewer'), vw = gid('viewer-image'), cap = gid('viewer-caption');
let op = null;
qa('[data-screen]').forEach(l => on(l, 'click', e => {
 if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || typeof dlg?.showModal !== 'function') return;
 e.preventDefault(); op = l;
 vw.removeAttribute('src'); vw.src = l.href; vw.alt = q('img', l).alt;
 cap.textContent = l.dataset.caption; dlg.showModal(); D.body.style.overflow = 'hidden';
}));
on(q('.viewer-close', dlg), 'click', () => dlg.close());
on(dlg, 'click', e => {
 if (e.target === dlg) {
  const r = rc(dlg);
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dlg.close();
 }
});
on(dlg, 'close', () => { D.body.style.overflow = ''; vw.removeAttribute('src'); vw.alt = ''; foc(op); });
const defSt = q('.audio-status'), stFor = a => a.closest('.upcoming-section')?.querySelector('.audio-status') || defSt;
if (sounds.length) {
 D.documentElement.classList.add('audio-ready');
 for (const a of sounds) {
  const opt = a.closest('.sound-option'), b = q('.sound-play', opt), lb = ga(a, 'aria-label'), st = stFor(a);
  const vol = Number(a.dataset.playbackVolume);
  if (Number.isFinite(vol) && vol > 0 && vol <= 1) a.volume = vol;
  const show = p => {
   sa(b, 'aria-pressed', p); sa(b, 'aria-label', fmt(p ? "Pause %s" : "Play %s", lb));
   q('.sound-symbol', b).textContent = p ? 'Ⅱ' : '▶'; opt.classList.toggle('is-playing', p);
  };
  on(b, 'click', async () => {
   if (!a.paused) { a.pause(); st.textContent = fmt("Paused: %s", lb); return; }
   pauseAll(a); if (a.ended) a.currentTime = 0;
   try { await a.play(); } catch (err) { if (err.name !== 'AbortError') st.textContent = "This sound could not be opened. Please try again later."; }
  });
  on(a, 'play', () => { pauseAll(a); show(true); st.textContent = fmt("Playing: %s", lb); });
  on(a, 'pause', () => { show(false); if (!a.ended && !sounds.some(o => !o.paused && stFor(o) === st)) st.textContent = fmt("Paused: %s", lb); });
  on(a, 'ended', () => { show(false); st.textContent = fmt("Finished: %s. Pick another to compare?", lb); });
  on(a, 'error', () => { show(false); st.textContent = "This sound cannot be played right now. Please try again later."; });
 }
 for (const v of videos) {
  const st = q('.audio-status', v.closest('#lab')), lb = ga(v, 'aria-label');
  on(v, 'play', () => { pauseAll(v); if (st) st.textContent = fmt("Playing: %s", lb); });
  on(v, 'pause', () => { if (st && !v.ended && !media.some(o => !o.paused)) st.textContent = fmt("Paused: %s", lb); });
  on(v, 'ended', () => { if (st) st.textContent = fmt("Finished playing: %s", lb); });
  on(v, 'error', () => { if (st) st.textContent = "This video cannot be played right now. Please try again later."; });
 }
 on(D, 'visibilitychange', () => { if (D.hidden) pauseAll(); });
}
const tabs = qa('[data-release-tab]');
if (tabs.length) {
 D.documentElement.classList.add('tabs-ready');
 tabs.forEach(b => {
  const p = gid(b.dataset.releaseTab);
  if (!p) return;
  const hs = qa('.release-content h4', p);
  if (hs.length >= 3) {
   const toc = mk('nav', 'release-toc'); sa(toc, 'aria-label', "Sections in this release");
   hs.forEach((h4, i) => { h4.id = p.id + '-sec-' + (i + 1); const a = mk('a', '', h4.textContent.trim()); a.href = '#' + h4.id; toc.append(a); });
   q('.release-content', p)?.before(toc);
  }
 });
 const selT = tab => tabs.forEach(b => {
  const s = b === tab; sa(b, 'aria-selected', s); b.tabIndex = s ? 0 : -1;
  const p = gid(b.dataset.releaseTab);
  if (!p) return;
  if (!s) qa('video, audio', p).forEach(m => { if (!m.paused) m.pause(); });
  p.hidden = !s; if (s) p.classList.add('is-visible');
 });
 tabs.forEach((t, i) => {
  on(t, 'click', () => selT(t));
  on(t, 'keydown', e => {
   const m = {ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i - 1 + tabs.length) % tabs.length, Home: 0, End: tabs.length - 1};
   if (!(e.key in m)) return;
   e.preventDefault(); selT(tabs[m[e.key]]); tabs[m[e.key]].focus();
  });
 });
 selT(tabs.find(t => ga(t, 'aria-selected') === 'true') || tabs[0]);
}
qa('[data-copy]').forEach(b => on(b, 'click', async () => {
 const st = q('.copy-status');
 try { await navigator.clipboard.writeText(b.dataset.copy); st.textContent = fmt("Group ID copied: %s. Search for it in QQ.", b.dataset.copy); }
 catch { st.textContent = fmt("QQ Group ID: %s. Select or long-press the text to copy.", b.dataset.copy); }
}));
const mac = gid('macos-download'), b = mac && q('.download.macos', mac), pn = mac && q('.macos-install-popover', mac);
if (b && pn) {
 const hov = matchMedia('(hover: hover) and (pointer: fine)'), cls = mac.classList;
 let pin = 0, ov = 0, cl = 0, ct = 0, ud = null;
 const iso = () => cls.contains('is-open'), ms = () => mac.matches(':hover, :focus-within');
 const posH = () => {
  if (!iso() && !ms()) return;
  const bx = rc(mac), ar = rc(b), hd = q('.site-header'), hb = Math.max(0, hd ? rc(hd).bottom : 0);
  const ab = ar.top - Math.max(16, hb + 8) - 12, bl = innerHeight - ar.bottom - 20;
  if (ud === null) ud = ab >= 300 || ab > bl;
  pn.style.maxHeight = Math.max(120, Math.min(480, ud ? ab : bl)) + 'px';
  const w = rc(pn).width, lf = Math.max(16, Math.min(bx.right - w, innerWidth - w - 16));
  pn.style.right = pn.style.bottom = 'auto'; pn.style.left = lf - bx.left + 'px';
  pn.style.top = (ud ? -rc(pn).height - 12 : ar.bottom - bx.top + 8) + 'px';
 };
 const showH = o => { if (o) cls.remove('is-dismissed'); else ud = null; cls.toggle('is-open', !!o); sa(b, 'aria-expanded', !!o); if (o) posH(); };
 const clr = () => { if (!ov && !pin && !mac.contains(D.activeElement)) { cls.remove('is-dismissed'); showH(0); } };
 const hid = () => { pin = ov = 0; showH(0); cls.add('is-dismissed'); };
 on(mac, 'pointerenter', e => { if (e.pointerType !== 'touch' && hov.matches) { clearTimeout(ct); ov = 1; showH(1); } });
 on(mac, 'pointerleave', e => { if (e.pointerType !== 'touch' && hov.matches) { ov = 0; ct = setTimeout(clr, 150); } });
 on(mac, 'focusin', e => { if (!cl && (e.target === b || pn.contains(e.target)) && (hov.matches || b.matches(':focus-visible') || pn.contains(e.target))) showH(1); });
 on(mac, 'focusout', () => setTimeout(clr, 0));
 on(D, 'pointerdown', e => { if ((iso() || ms()) && !mac.contains(e.target)) hid(); });
 on(D, 'keydown', e => { if (e.key === 'Escape' && (iso() || (ms() && !cls.contains('is-dismissed')))) { e.preventDefault(); cl = 1; hid(); if (pn.contains(D.activeElement)) foc(b); cl = 0; } });
 on(W, 'resize', posH, {passive: true}); on(W, 'scroll', posH, {passive: true}); D.fonts?.ready.then(posH);
 const lnk = () => { if (location.hash === '#macos-download') { pin = 1; showH(1); } };
 on(W, 'hashchange', lnk); lnk();
}
})();
// 3. Feedback client
(() => {
const $ = id => gid('feedback-' + id), pn = $('paper');
if (!pn) return;
const SK = 'ptb-website-feedback-session-v1', PK = 'ptb-website-feedback-pending-v1';
const stg = {
 get: k => { try { return JSON.parse(sessionStorage.getItem(k)); } catch { return null; } },
 set: (k, v) => { try { if (v === null) sessionStorage.removeItem(k); else sessionStorage.setItem(k, JSON.stringify(v)); } catch {} },
};
let idn = stg.get(SK);
if (!idn || typeof idn.token !== 'string' || !/^[A-Za-z0-9_-]{43}$/.test(idn.token) || typeof idn.email !== 'string') idn = null;
let ch = '', retry = 0, cdT = 0, busy = false, cur = 0, pend = stg.get(PK), imgs = [], owner = idn ? idn.owner || idn.email : null;
const drafts = new Map();
const errs = {
 invalid_email: "Enter a valid email address.", mail_not_configured: "Email is temporarily unavailable. Please try again later.",
 verification_rate_limited: "Too many code requests. Please try again later.", verification_expired: "This code has expired or reached its attempt limit. Request a new one.",
 verification_invalid: "Incorrect code. Please check your email.", feedback_unauthorized: "Your session has expired. Verify your email again.",
 invalid_image: "Choose PNG, JPEG or WebP images, no larger than 2 MB each.", invalid_message: "Write a message or add an image before sending.",
 message_key_conflict: "The retry content has changed. Refresh the conversation before sending.", message_rate_limited: "Messages are being sent too frequently. Please try again later.",
 conversation_budget: "This conversation has reached its attachment limit. Please use the email address below.", attachment_budget: "The total image size exceeds the limit. Remove some images and try again.",
};
const fIn = $('images'), fBtn = $('images-choose'), fNm = $('file-name');
if (fIn && fBtn && fNm) { fIn.hidden = true; fBtn.hidden = false; fNm.hidden = false; on(fBtn, 'click', () => fIn.click()); }
const syncF = () => {
 const fs = fIn ? [...fIn.files] : [];
 if (fNm) fNm.textContent = imgs.length ? (fs.length ? fs.map(f => f.name).join(', ') : fmt("%s image(s) selected", imgs.length)) : (fNm.dataset.emptyLabel || "No images selected");
 if ($('images-clear')) $('images-clear').hidden = !imgs.length;
};
const clrF = () => { imgs = []; if (fIn) fIn.value = ''; $('previews')?.replaceChildren(); syncF(); };
const clrD = () => { if ($('module')) $('module').value = ''; if ($('text')) $('text').value = ''; clrF(); pend = null; stg.set(PK, null); };
const stash = k => { if (!k) return; const m = $('module')?.value || '', t = $('text')?.value || ''; if (m || t) drafts.set(k, {m, t}); else drafts.delete(k); };
const rest = k => { const s = k ? drafts.get(k) : null; if ($('module')) $('module').value = s ? s.m : ''; if ($('text')) $('text').value = s ? s.t : ''; if (s) drafts.delete(k); clrF(); };
const stopCd = () => { retry = 0; if (cdT) { clearInterval(cdT); cdT = 0; } };
const startCd = s => { stopCd(); if (!s || s <= 0) return; retry = Date.now() + s * 1000; cdT = setInterval(() => { if (Date.now() >= retry) stopCd(); if (!busy) render(); }, 1000); };
const setSt = (t, err = false) => { $('status').textContent = t; $('status').classList.toggle('is-error', err); };
const render = () => {
 $('auth').hidden = !!idn; $('identity').hidden = !idn; $('history').hidden = !idn;
 if (idn) $('email-label').textContent = idn.email;
 $('code-row').hidden = !ch;
 qa('button, input, textarea', pn).forEach(e => { e.disabled = busy; });
 $('submit').disabled = busy || !idn;
 const sec = retry ? Math.max(0, Math.ceil((retry - Date.now()) / 1000)) : 0;
 if (retry && sec === 0) stopCd();
 $('code-send').disabled = busy || sec > 0;
 $('code-send').textContent = sec ? fmt("Resend in %s s", sec) : (ch ? "Resend code" : "Send code");
 $('email').disabled = busy || !!ch;
 syncF();
};
const rstAuth = () => { idn = null; ch = ''; cur = 0; stg.set(SK, null); $('messages').replaceChildren(); $('code').value = ''; $('email').value = ''; };
const onUnauth = () => { const ex = idn ? idn.owner || idn.email : owner; if (ex) owner = ex; rstAuth(); render(); };
const swAcc = () => { stash(idn ? idn.owner || idn.email : owner); owner = null; stopCd(); rstAuth(); clrD(); render(); };
const hashP = async p => {
 const txt = JSON.stringify(p);
 if (globalThis.crypto?.subtle?.digest) {
  const d = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(txt));
  return Array.from(new Uint8Array(d)).map(x => x.toString(16).padStart(2, '0')).join('');
 }
 let h1 = 0x811c9dc5, h2 = 0x9e3779b9;
 for (let i = 0; i < txt.length; i++) { const c = txt.charCodeAt(i); h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0; h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b) >>> 0; }
 return h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0') + '-' + txt.length;
};
const reqId = () => (globalThis.crypto?.randomUUID ? crypto.randomUUID() : 'req-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 10));
async function api(route, body, auth = true) {
 const ab = new AbortController(), t = setTimeout(() => ab.abort(), 35000);
 try {
  const h = {Accept: 'application/json'};
  if (body !== undefined) h['Content-Type'] = 'application/json';
  if (auth && idn) h.Authorization = 'Bearer ' + idn.token;
  const r = await fetch('/api/v1/feedback/' + route, {method: body === undefined ? 'GET' : 'POST', headers: h, body: body === undefined ? undefined : JSON.stringify(body), credentials: 'omit', cache: 'no-store', redirect: 'error', signal: ab.signal});
  const raw = await r.text();
  let data = {};
  if (raw) { try { data = JSON.parse(raw); } catch { data = {}; } }
  if (!r.ok) {
   if (r.status === 401) onUnauth();
   throw Error(errs[data.detail] || (r.status === 429 ? "Too many requests. Please try again later." : "The feedback service is temporarily unavailable. Keep your message and try again later."));
  }
  if (typeof data !== 'object' || data === null) throw Error("Unexpected response from the feedback service. Please try again later.");
  return data;
 } catch (err) {
  if (err instanceof TypeError || err.name === 'AbortError') throw Error("The network is unavailable. Your message is still here; refresh the conversation and retry.");
  throw err;
 } finally { clearTimeout(t); }
}
async function run(fn, errF = null) {
 if (busy) return;
 busy = true; render();
 let ft = null;
 try { ft = (await fn()) || null; } catch (err) { setSt(err.message, true); ft = errF; }
 finally { busy = false; render(); if (ft instanceof HTMLElement && !ft.disabled && !ft.closest('[hidden]')) ft.focus(); }
}
const addMsg = msg => {
 const id = Number(msg.id);
 if (q('[data-id="' + id + '"]', $('messages'))) return;
 const it = mk('article', 'feedback-message ' + (msg.role === 'admin' ? 'from-author' : 'from-visitor'));
 it.dataset.id = String(id);
 const hd = mk('header');
 hd.append(mk('strong', '', msg.role === 'admin' ? "Shaozi Jing" : "Your note"), mk('time', '', new Date(msg.created * 1000).toLocaleString("en-US", {month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit'})));
 it.append(hd, mk('p', '', msg.text));
 for (const pic of msg.images || []) {
  if (!['image/png', 'image/jpeg', 'image/webp'].includes(pic.mime) || typeof pic.data !== 'string') continue;
  const img = mk('img'); img.src = 'data:' + pic.mime + ';base64,' + pic.data; img.alt = "Feedback attachment"; img.loading = 'lazy'; it.append(img);
 }
 $('messages').append(it);
};
async function refresh(reset = false) {
 const data = await api('conversation?after=' + (reset ? 0 : cur));
 if (reset) { cur = 0; $('messages').replaceChildren(); }
 if (data.messages.length) q('.feedback-empty', $('messages'))?.remove();
 data.messages.forEach(addMsg);
 cur = data.cursor; $('more').hidden = !data.hasMore; $('mail').checked = data.mailNotifications;
 if (!cur) $('messages').replaceChildren(mk('p', 'feedback-empty', "Your messages and replies will appear here."));
 if ($('history').open && cur) await api('read', {through: cur});
 return data;
}
on($('code-send'), 'click', () => run(async () => {
 if (Date.now() < retry) return null;
 if (!$('email').reportValidity()) return $('email');
 const data = await api('verification', {email: $('email').value.trim()}, false);
 ch = data.challenge; startCd(data.retryAfter); setSt("A verification email has been queued. Please check your inbox."); return $('code');
}, $('email')));
on($('code-verify'), 'click', () => run(async () => {
 if (!/^[0-9]{6}$/.test($('code').value)) { setSt("Enter the 6-digit code from your email.", true); return $('code'); }
 const nId = await api('verification/complete', {challenge: ch, code: $('code').value}, false);
 const nOw = nId.owner || nId.email;
 if (owner && owner !== nOw) { stash(owner); rest(nOw); }
 else if (!owner && drafts.has(nOw)) rest(nOw);
 idn = nId; owner = nOw; stg.set(SK, idn);
 ch = ''; stopCd(); $('code').value = ''; render();
 await refresh(true); setSt("Email verified. You can now send your note."); return $('module');
}, $('code')));
on($('email-change'), 'click', () => { ch = ''; stopCd(); $('code').value = ''; render(); setSt("Enter a new email address and request a new code."); $('email').focus(); });
on($('switch'), 'click', () => { swAcc(); setSt("Your conversation is stored on the server. Verify the original email again to retrieve it."); $('email').focus(); });
on($('email'), 'keydown', e => { if (e.key === 'Enter') { e.preventDefault(); $('code-send').click(); } });
on($('code'), 'keydown', e => { if (e.key === 'Enter') { e.preventDefault(); $('code-verify').click(); } });
const okMimes = ['image/png', 'image/jpeg', 'image/webp'];
on(fIn, 'change', () => run(async () => {
 const fs = [...fIn.files];
 imgs = []; $('previews').replaceChildren();
 if (fs.length > 4 || fs.some(f => !okMimes.includes(f.type) || f.size > 2000000)) { clrF(); throw Error("Choose up to 4 PNG, JPEG or WebP images, no larger than 2 MB each."); }
 try {
  imgs = await Promise.all(fs.map(f => new Promise((res, rej) => {
   const r = new FileReader();
   r.onload = () => res({data: String(r.result).split(',')[1], mime: f.type});
   r.onerror = () => rej(Error("The image could not be read. Please select it again."));
   r.readAsDataURL(f);
  })));
 } catch (err) { clrF(); throw err; }
 for (const f of imgs) { const img = mk('img'); img.src = 'data:' + f.mime + ';base64,' + f.data; img.alt = "Screenshot to send"; $('previews').append(img); }
 syncF(); setSt(imgs.length ? fmt("%s screenshot(s) selected; you can remove them before sending.", imgs.length) : "Screenshots removed."); return null;
}));
on($('images-clear'), 'click', () => { clrF(); render(); setSt("Screenshots removed."); });
on($('mail'), 'change', () => {
 if (!idn) return;
 const ck = $('mail').checked;
 run(async () => {
  try { await api('preferences', {mailNotifications: ck}); setSt(ck ? "Reply notifications by email are enabled." : "Email notifications are disabled. Replies will still appear here."); }
  catch (err) { $('mail').checked = !ck; throw err; }
 });
});
on($('submit'), 'click', () => run(async () => {
 if (!idn) return $('email');
 const mod = $('module').value.trim(), msg = $('text').value.trim();
 if (!msg && !imgs.length) { setSt("Write a message or add a screenshot before sending your note.", true); return $('text'); }
 const body = {text: (mod ? fmt("From website · %s", mod) : "From the website") + '\n\n' + msg, images: imgs.map(({data}) => ({data}))};
 const fp = await hashP({owner: idn.owner, ...body});
 if (!pend || pend.fingerprint !== fp) { pend = {fingerprint: fp, requestId: reqId()}; stg.set(PK, pend); }
 await api('preferences', {mailNotifications: $('mail').checked});
 await api('messages', {...body, requestId: pend.requestId});
 drafts.delete(idn.owner || idn.email); clrD();
 setSt("Your note has reached Shaozi's feedback inbox. Replies will appear here too.");
 $('history').open = true;
 try { await refresh(); } catch { setSt("Your note was sent, but the conversation has not refreshed. Click Check for replies later."); }
 return null;
}));
on($('refresh'), 'click', () => run(async () => { await refresh(); setSt("Latest replies loaded."); }));
on($('more'), 'click', () => run(() => refresh()));
on($('history'), 'toggle', () => { if ($('history').open && idn && cur && !busy) run(() => api('read', {through: cur})); });
render();
if (idn) run(async () => { await refresh(true); setSt("Restored the feedback conversation for this tab."); });
})();
// 4. Server aggregates
(() => {
const pn = q('.site-stats');
if (!pn) return;
const keys = ['views', 'downloads', 'web', 'stars'], num = n => n.toLocaleString("en-US"), ok = n => Number.isSafeInteger(n) && n >= 0;
const dt = t => new Date(t * 1000).toLocaleString("en-US", {timeZone: 'Asia/Shanghai', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false});
let hist = [], busy = false, lastF = 0, hAct = false, needH = false, selT = null;
const align = () => qa('[data-chart]', pn).forEach(c => {
  sp(c, '--chart-top', q('.stats-chart-total', c).offsetTop + 'px');
  const svg = q('svg', c), r = rc(svg);
  if (r.width && r.height) qa('.chart-dot', c).forEach(d => { sa(d, 'rx', (3.5 * svg.viewBox.baseVal.width) / r.width); sa(d, 'ry', (3.5 * svg.viewBox.baseVal.height) / r.height); });
});
const ro = new ResizeObserver(align); qa('[data-chart]', pn).forEach(c => ro.observe(c)); align();
const okN = v => ok(v) ? v : null, isArr = Array.isArray;
const merge = (a, b) => {
 const m = new Map();
 for (const p of a) if (isArr(p) && p.length >= 5 && ok(p[0]))
  m.set(p[0], [p[0], okN(p[1]), ok(p[2]) ? p[2] + (ok(p[5]) ? p[5] : 0) : null, okN(p[3]), okN(p[4]), okN(p[6]), null, null, null, null]);
 if (isArr(b)) for (const r of b) if (isArr(r) && r.length >= 3 && ok(r[0])) {
  const c = m.get(r[0]) || [r[0], null, null, null, null, null, null, null, null, null];
  for (let i = 1; i < 5; i++) if (ok(r[i])) c[i + 5] = r[i];
  m.set(r[0], c);
 }
 return [...m.values()].sort((x, y) => x[0] - y[0]);
};
function* samples(pts, col, start, span, red) {
 const sel = red && pts.length > 2048 ? new Set() : null, brk = new Set();
 let bk = -1, f = 0, l = 0, lo = 0, hi = 0;
 const keep = () => { if (bk >= 0) for (const idx of [f, lo, hi, l]) sel.add(idx); };
 for (let i = 0; i < pts.length; i++) {
  const p = pts[i], age = Date.now() / 1000 - p[0], gap = age < 172800 ? 1800 : age < 7776000 ? 10800 : 259200;
  if (i === 0 || p[0] - pts[i - 1][0] > gap) { brk.add(i); if (sel) { sel.add(i); if (i) sel.add(i - 1); } }
  if (!sel) continue;
  const nx = Math.min(255, Math.floor(((p[0] - start) / span) * 256));
  if (nx !== bk) { keep(); bk = nx; f = l = lo = hi = i; }
  else { l = i; if (p[col] < pts[lo][col]) lo = i; if (p[col] > pts[hi][col]) hi = i; }
 }
 if (sel) keep();
 for (const i of sel ? [...sel].sort((a, b) => a - b) : pts.keys()) yield {point: pts[i], move: brk.has(i)};
}
function charts() {
 const rng = q('[data-stats-range]', pn).value;
 const vals = hist.filter(p => p[0] >= (rng === 'all' ? 0 : Date.now() / 1000 - Number(rng) * 86400));
 const st = vals[0]?.[0], en = vals.at(-1)?.[0], span = Math.max(1, en - st);
 const dts = qa('[data-stats-dates] span', pn), sels = [];
 tx(dts[0], vals.length ? dt(st) : ''); tx(dts[1], vals.length ? dt(en) : '');
 const near = ts => {
  let lo = 0, hi = vals.length - 1;
  while (lo < hi) { const m = (lo + hi) >> 1; if (vals[m][0] < ts) lo = m + 1; else hi = m; }
  return lo > 0 && ts - vals[lo - 1][0] <= vals[lo][0] - ts ? lo - 1 : lo;
 };
 const pick = (pos, rem = false) => { const p = vals[pos]; if (!p) return; sels.forEach(fn => fn(p)); if (rem) selT = p[0] === en ? null : p[0]; };
 const insp = c => qa('[data-chart]', pn).forEach(x => cl(x).toggle('is-inspecting', x === c));
 const COLS = [
  [{c: 1, n: 'PhoneticToolbox', pf: 'ptb-views'}, {c: 6, n: 'VoxFigura', pf: 'vf-views'}],
  [{c: 2, n: 'PhoneticToolbox', pf: 'ptb'}, {c: 5, n: "IPA input method", pf: 'ime'}, {c: 7, n: 'VoxFigura', pf: 'vf'}],
  [{c: 3, n: 'PhoneticToolbox', pf: 'ptb-web'}, {c: 8, n: 'VoxFigura', pf: 'vf-web'}],
  [{c: 4, n: 'PhoneticToolbox', pf: 'ptb-stars'}, {c: 9, n: 'VoxFigura', pf: 'vf-stars'}]
 ];
 qa('[data-chart]', pn).forEach((card, idx) => {
  const cols = COLS[idx], ser = cols.map(s => ({...s, v: vals.filter(p => ok(p[s.c]))}));
  const hasR = ser.some(s => s.v.length), svg = q('svg', card), emp = q('.chart-empty', card), sl = q('input', card), out = q('output', card);
  svg.replaceChildren(); emp.hidden = hasR; sl.disabled = vals.length < 2 || !hasR;
  sl.oninput = sl.onkeydown = sl.onpointermove = sl.onpointerdown = null;
  if (!vals.length) { sl.min = '0'; sl.max = '1'; sl.value = '0'; sl.removeAttribute('aria-valuetext'); tx(out, "No records yet"); return; }
  const max = ser.reduce((m, s) => s.v.reduce((v, p) => Math.max(v, p[s.c]), m), 1);
  sl.min = String(st); sl.max = String(st + span); sl.step = '1';
  const xy = (p, c) => [38 + ((p[0] - st) / span) * 426, 153 - (p[c] / max) * 125];
  const nd = (tag, at, par = svg) => { const e = D.createElementNS('http://www.w3.org/2000/svg', tag); for (const [k, v] of Object.entries(at)) sa(e, k, v); par.append(e); return e; };
  tx(nd('title', {}), fmt("%s, %s real samples. Hover, click, or use arrow keys to inspect across all four charts.", q('h3', card).textContent, vals.filter(p => cols.some(s => ok(p[s.c]))).length));
  for (const v of [0, max / 2]) nd('path', {d: `M38 ${153 - (v / max) * 125}H464`, class: 'chart-grid'});
  const cl = nd('line', {x1: 464, x2: 464, y1: 28, y2: 153, class: 'chart-cursor'});
  for (const s of ser) {
   if (!s.v.length) continue;
   let d = '', ar = '', sg = '', fx = 0;
   for (const {point: p, move} of samples(s.v, s.c, st, span, rng === 'all')) {
    const [x, y] = xy(p, s.c), cmd = move ? `M${x},${y}` : `H${x}V${y}`;
    d += cmd;
    if (move) { if (sg) ar += sg + `V153H${fx}Z`; sg = cmd; fx = x; } else sg += cmd;
   }
   if (sg) ar += sg + `V153H${fx}Z`;
   if (ser.filter(s => s.v.length).length === 1) {
    const df = nd('defs', {}), g = nd('linearGradient', {id: 'stats-fill-' + keys[idx], x1: 0, y1: 0, x2: 0, y2: 1}, df);
    nd('stop', {offset: '0%', 'stop-color': 'var(--chart-color)', 'stop-opacity': '.12'}, g);
    nd('stop', {offset: '100%', 'stop-color': 'var(--chart-color)', 'stop-opacity': '.01'}, g);
    nd('path', {d: ar, class: 'chart-area', fill: 'url(#stats-fill-' + keys[idx] + ')'});
   }
   nd('path', {d, class: 'chart-line', 'data-platform': s.pf});
   s.mk = nd('ellipse', {cx: 0, cy: 0, rx: 3.5, ry: 3.5, class: 'chart-dot', 'data-platform': s.pf});
  }
  sels.push(p => {
   sl.value = String(p[0]);
   const lbs = [], cx = 38 + ((p[0] - st) / span) * 426;
   sa(cl, 'x1', cx); sa(cl, 'x2', cx); cl.style.display = p[0] === en ? 'none' : '';
   for (const s of ser) {
    let lo = 0, hi = s.v.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (s.v[m][0] <= p[0]) lo = m + 1; else hi = m; }
    const sm = s.v[lo - 1];
    if (s.mk) { s.mk.style.display = sm ? '' : 'none'; if (sm) { const [x, y] = xy(sm, s.c); sa(s.mk, 'cx', x); sa(s.mk, 'cy', y); } }
    const vt = sm ? fmt(idx === 3 ? "%s" : "%s", num(sm[s.c])) : "No records yet";
    lbs.push(s.n ? s.n + ' ' + vt : vt);
   }
   tx(out, dt(p[0]) + ' · ' + lbs.join(' · ')); sa(sl, 'aria-valuetext', out.textContent);
  });
  sl.oninput = () => pick(near(Number(sl.value)), true);
  sl.onkeydown = e => {
   if (e.key === 'Escape') { selT = null; pick(vals.length - 1); card.classList.remove('is-inspecting'); return; }
   const off = {ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10};
   if (!(e.key in off) && e.key !== 'Home' && e.key !== 'End') return;
   e.preventDefault();
   const cur = near(Number(sl.value));
   pick(e.key === 'Home' ? 0 : e.key === 'End' ? vals.length - 1 : Math.max(0, Math.min(vals.length - 1, cur + off[e.key])), true);
  };
  const ptAt = e => {
   if (sl.disabled) return;
   const r = rc(svg);
   insp(card); pick(near(st + Math.max(0, Math.min(1, (((e.clientX - r.left) / r.width) * 480 - 38) / 426)) * span), true);
  };
  sl.onpointerdown = ptAt; sl.onpointermove = e => { if (e.pointerType === 'mouse' || e.buttons) ptAt(e); };
  sl.onfocus = () => insp(card); sl.onblur = () => card.classList.remove('is-inspecting');
  sl.onpointerleave = e => { if (e.pointerType === 'mouse' && D.activeElement !== sl) card.classList.remove('is-inspecting'); };
 });
 if (!vals.length) return;
 pick(selT == null ? vals.length - 1 : near(selT)); align();
}
const fj = u => fetch(u, {cache: 'no-store', credentials: 'omit'});
async function snap(withH) {
 for (let i = 0; i < (withH ? 2 : 1); i++) {
  const r = await fj('/site-stats.json');
  if (!r.ok) throw Error();
  const data = await r.json();
  if (!withH) return {data, series: null, vfSeries: null};
  const [h, vh] = await Promise.all([fj('/site-stats-history.json'), data.voxfigura ? fj('/voxfigura-stats-history.json').catch(() => null) : null]);
  if (!h.ok) throw Error();
  const series = await h.json();
  if (series.schema !== 1 || !isArr(series.points)) throw Error();
  const vfSeries = vh?.ok ? await vh.json().catch(() => null) : null;
  if (i === 0 && data.historyUpdatedAt && series.updatedAt && data.historyUpdatedAt !== series.updatedAt) continue;
  return {data, series, vfSeries};
 }
 throw Error();
}
const set = (s, v) => tx(q(s, pn), v);
async function upd(forceH = false) {
 if (D.hidden) return;
 if (busy) { if (forceH || (hAct && !hist.length)) needH = true; return; }
 busy = true;
 try {
  const {data, series, vfSeries} = await snap(forceH || hAct), d = data.downloads;
  const mac = d?.macos, ime = d?.ime, ut = d?.untimed?.total ?? 0, vf = data.voxfigura;
  if (!ok(ut) || data.schema !== 1 || ![data.pageViews, d?.total, d?.portable, d?.installer].every(ok) || (mac != null && !ok(mac)) || (ime != null && !ok(ime)) || d.total !== d.portable + d.installer + (mac ?? 0) + (ime ?? 0)) throw Error();
  const vfV = ok(vf?.pageViews) ? vf.pageViews : 0, vfD = ok(vf?.downloads) ? vf.downloads : 0, vfW = ok(vf?.webUses) ? vf.webUses : 0, vfS = ok(vf?.github?.count) ? vf.github.count : 0;
  [data.pageViews + vfV, d.total + vfD, ok(data.webUses) ? data.webUses + vfW : (vfW ? vfW : null), ok(data.github?.count) ? data.github.count + vfS : null].forEach((v, i) => set('[data-stat="' + keys[i] + '"]', ok(v) ? num(v) : '—'));
  [['view="ptb"', num(data.pageViews)], ['view="voxfigura"', vf ? num(vfV) : '—'], ['platform="ptb"', num(d.portable + d.installer + (mac ?? 0))], ['platform="ime"', ok(ime) ? num(ime) : '—'], ['platform="voxfigura"', vf ? num(vfD) : '—'], ['web="ptb"', ok(data.webUses) ? num(data.webUses) : '—'], ['web="voxfigura"', ok(vf?.webUses) ? num(vfW) : '—'], ['star="ptb"', ok(data.github?.count) ? num(data.github.count) : '—'], ['star="voxfigura"', ok(vf?.github?.count) ? num(vfS) : '—']].forEach(([s, v]) => set('[data-stat-' + s + ']', v));
  lastF = Date.now();
  pn.dataset.statsState = 'ok';
  if (series) {
   hist = merge(series.points, vfSeries?.schema === 1 ? vfSeries.points : null);
   charts();
  }
 } catch {
  pn.dataset.statsState = 'error';
 } finally {
  busy = false;
  if (needH) { needH = false; void upd(true); }
 }
}
const actH = () => { hAct = true; if (!hist.length) { if (busy) needH = true; else void upd(true); } };
on(q('[data-stats-range]', pn), 'change', () => { if (!hAct) actH(); else charts(); });
['focusin', 'pointerenter'].forEach(ev => on(pn, ev, actH, {once: true}));
if ('IntersectionObserver' in W) {
 const obs = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { obs.disconnect(); actH(); } }, {rootMargin: '400px 0px'});
 obs.observe(pn);
} else hAct = true;
on(D, 'visibilitychange', () => { if (!D.hidden && (Date.now() - lastF >= 30000 || (hAct && !hist.length))) void upd(hAct && !hist.length); });
void upd(false); setInterval(() => void upd(), 60000);
})();
// 5. Reading dock
(() => {
const dk = q('.reading-dock');
if (!dk) return;
const tg = q('.reading-toggle', dk), mn = q('.reading-menu', dk), lks = qa('a', mn), secs = lks.map(a => q(ga(a, 'href')));
let pend = false;
const close = (f = false) => { mn.hidden = true; sa(tg, 'aria-expanded', false); if (f) foc(tg); };
const upd = () => {
 pend = false;
 const s = D.documentElement.scrollHeight - innerHeight;
 sp(dk, '--reading-progress', (s > 0 ? Math.min(100, Math.max(0, (scrollY / s) * 100)) : 0).toFixed(2));
 dk.hidden = scrollY < 420 && !dk.contains(D.activeElement);
 let cur = 0;
 for (let i = 0; i < secs.length; i++) if (secs[i] && rc(secs[i]).top < innerHeight * 0.4) cur = i;
 lks.forEach((a, i) => { if (i === cur) sa(a, 'aria-current', 'location'); else a.removeAttribute('aria-current'); });
};
const qUp = () => { if (!pend) { pend = true; requestAnimationFrame(upd); } };
on(tg, 'click', () => { const o = mn.hidden; mn.hidden = !o; sa(tg, 'aria-expanded', o); });
on(D, 'keydown', e => { if (e.key === 'Escape' && !mn.hidden) close(true); });
on(D, 'pointerdown', e => { if (!dk.contains(e.target)) close(); });
lks.forEach((a, i) => on(a, 'click', () => { close(); if (secs[i]) { sa(secs[i], 'tabindex', -1); foc(secs[i]); } }));
on(q('.reading-top', dk), 'click', () => {
 close(); foc(q('.site-header .brand'));
 W.scrollTo({top: 0, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'});
});
on(W, 'scroll', qUp, {passive: true}); on(W, 'resize', qUp, {passive: true}); upd();
})();
// 6. Tutorial TV player
(() => {
const chB = qa('.tutorial-channel[data-tutorial]'), epB = qa('[data-tutorial-episode]');
if (!chB.length) return;
const sc = gid('tutorial-screen'), fs = gid('tutorial-fullscreen'), st = gid('tutorial-status'), eps = gid('tutorial-episodes'), ext = q('.tutorial-actions a');
const vids = new Map();
[...chB, ...epB].forEach(b => {
 const k = b.dataset.tutorial || b.dataset.tutorialEpisode;
 if (k && b.dataset.bvid && b.dataset.title) vids.set(k, {bvid: b.dataset.bvid, title: b.dataset.title});
});
let sel = '';
const play = key => {
 const cb = chB.find(b => b.dataset.tutorial === key);
 if (!vids.has(key)) {
  if (!cb || sel === key) return;
  sel = key;
  const bx = mk('div', 'tutorial-idle'), ttl = cb.textContent.trim();
  bx.append(mk('strong', '', ttl), mk('p', '', "Tutorials are being updated."));
  sc.replaceChildren(bx);
  chB.forEach(b => sa(b, 'aria-pressed', b === cb));
  eps.hidden = fs.hidden = ext.hidden = true;
  st.textContent = fmt("%s · Tutorial in production", ttl);
  return;
 }
 const v = vids.get(key);
 if (!v || sel === key) return;
 pauseAll(); sel = key;
 const fr = mk('iframe');
 fr.title = fmt("%s · Bilibili video", v.title);
 fr.src = 'https://player.bilibili.com/player.html?bvid=' + v.bvid + '&page=1&autoplay=0';
 fr.allow = 'fullscreen; autoplay; encrypted-media; picture-in-picture';
 fr.allowFullscreen = true; fr.referrerPolicy = 'strict-origin-when-cross-origin';
 sc.replaceChildren(fr);
 const ch = key === 'spectrogram-special' ? 'spectrogram' : key;
 chB.forEach(b => sa(b, 'aria-pressed', b.dataset.tutorial === ch));
 eps.hidden = ch !== 'spectrogram';
 epB.forEach(b => sa(b, 'aria-pressed', b.dataset.tutorialEpisode === key));
 ext.href = 'https://www.bilibili.com/video/' + v.bvid + '/'; ext.hidden = false;
 sa(ext, 'aria-label', fmt("Watch %s on Bilibili", v.title));
 st.textContent = v.title;
 if (D.fullscreenEnabled && sc.requestFullscreen) fs.hidden = false;
};
qa('[data-tutorial]').forEach(b => on(b, 'click', () => play(b.dataset.tutorial)));
epB.forEach(b => on(b, 'click', () => play(b.dataset.tutorialEpisode)));
const lnk = () => { const m = /^#tutorial-([a-z0-9-]+)$/.exec(location.hash); if (m) play(m[1]); };
on(W, 'hashchange', lnk); lnk();
on(fs, 'click', async () => { try { await sc.requestFullscreen(); st.textContent = ''; } catch { st.textContent = "Use the video's full-screen control, or watch on Bilibili."; } });
})();
// 7. Bibliography
(() => {
qa('.reference-catalog').forEach(cat => {
 const qry = q('.reference-query', cat), mod = q('.reference-module', cat), st = q('.reference-count', cat), res = q('.reference-results', cat);
 const rows = qa('.reference-source', cat).map(el => ({el, text: el.textContent.toLowerCase(), mods: el.dataset.modules.split(' ')}));
 q('.reference-filters', cat).hidden = false;
 const flt = () => {
  const term = qry.value.trim().toLowerCase();
  let cnt = 0;
  for (const r of rows) { r.el.hidden = !(r.text.includes(term) && (!mod.value || r.mods.includes(mod.value))); if (!r.el.hidden) cnt++; }
  st.textContent = cnt ? fmt("Showing %s sources", cnt) : "No matching sources. Try different search terms or change the module filter.";
  res.scrollTop = 0;
 };
 on(qry, 'input', flt); on(mod, 'change', flt);
 on(cat, 'toggle', () => { q(':scope > summary span', cat).textContent = cat.open ? "Collapse list" : "Expand to browse"; });
 qa('.reference-copy', cat).forEach(b => {
  b.hidden = false;
  on(b, 'click', async () => {
   const cit = q('.reference-citation', b.closest('.reference-source'));
   try { await navigator.clipboard.writeText(cit.textContent); st.textContent = "Citation copied"; }
   catch { const r = D.createRange(); r.selectNodeContents(cit); const s = getSelection(); s.removeAllRanges(); s.addRange(r); st.textContent = "Citation text selected. Copy it now."; }
  });
 });
});
})();
})();
