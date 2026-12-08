(() => {
  'use strict';
  const D = document, W = window;
  const pn = D.querySelector('.site-stats');
  if (!pn) return;

  const q = (s, r = pn) => r?.querySelector(s);
  const qa = (s, r = pn) => [...(r ? r.querySelectorAll(s) : [])];
  const sa = (e, k, v) => e.setAttribute(k, String(v));
  const rc = e => e.getBoundingClientRect();
  const tx = (e, v) => { if (e) e.textContent = v; };
  const mk = (tag, cls, txt) => {
    const e = D.createElement(tag);
    if (cls) e.className = cls;
    if (txt != null) e.textContent = txt;
    return e;
  };
  const fmt = (tpl, ...a) => {
    let i = 0;
    return tpl.replace(/%s/g, () => String(a[i++] ?? ''));
  };

  const keys = ['views', 'downloads', 'web', 'stars'];
  const num = n => n.toLocaleString("en-US");
  const ok = n => Number.isSafeInteger(n) && n >= 0;
  const okN = v => ok(v) ? v : null;
  const isArr = Array.isArray;
  const dt = t => new Date(t * 1000).toLocaleString("en-US", {
    timeZone: 'Asia/Shanghai',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false
  });

  const PL = 8, PR = 472, PW = PR - PL, PT = 12, PB = 172, PH = PB - PT, PM = (PT + PB) / 2;
  const f2 = n => n.toFixed(2);
  const rangeSel = q('[data-stats-range]');
  const pillsBox = q('.stats-range-pills');
  const pillBtns = qa('[data-stats-period]');
  const focused = new Map();
  let hist = [], busy = false, lastF = 0, hAct = false, needH = false, selT = null;

  const syncRangeUI = val => {
    if (rangeSel && rangeSel.value !== val) rangeSel.value = val;
    pillBtns.forEach(btn => sa(btn, 'aria-pressed', btn.dataset.statsPeriod === val));
  };
  if (pillsBox && pillBtns.length && rangeSel) {
    pn.classList.add('stats-ready');
    pillsBox.hidden = false;
    syncRangeUI(rangeSel.value);
  }

  const align = () => qa('[data-chart]').forEach(c => {
    const svg = q('.chart-plot svg', c), r = svg ? rc(svg) : null;
    if (!r || !r.width || !r.height) return;
    const vw = svg.viewBox.baseVal.width || 480, vh = svg.viewBox.baseVal.height || 184;
    const dx = (3.6 * vw) / r.width, dy = (3.6 * vh) / r.height;
    const hx = (7.2 * vw) / r.width, hy = (7.2 * vh) / r.height;
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) return;
    qa('.chart-dot', c).forEach(d => { sa(d, 'rx', dx); sa(d, 'ry', dy); });
    qa('.chart-halo', c).forEach(h => { sa(h, 'rx', hx); sa(h, 'ry', hy); });
  });
  const ro = new ResizeObserver(align);
  qa('[data-chart]').forEach(c => ro.observe(c));
  align();

  const merge = (a, b) => {
    const m = new Map();
    for (const p of a) {
      if (isArr(p) && p.length >= 5 && ok(p[0])) {
        m.set(p[0], [
          p[0],
          okN(p[1]),
          ok(p[2]) ? p[2] + (ok(p[5]) ? p[5] : 0) : null,
          okN(p[3]),
          okN(p[4]),
          okN(p[6]),
          null, null, null, null
        ]);
      }
    }
    if (isArr(b)) {
      for (const r of b) {
        if (isArr(r) && r.length >= 3 && ok(r[0])) {
          const c = m.get(r[0]) || [r[0], null, null, null, null, null, null, null, null, null];
          for (let i = 1; i < 5; i++) if (ok(r[i])) c[i + 5] = r[i];
          m.set(r[0], c);
        }
      }
    }
    return [...m.values()].sort((x, y) => x[0] - y[0]);
  };

  function splitSegments(pts) {
    const segs = [];
    let cur = [];
    const nowSec = Date.now() / 1000;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i], age = nowSec - p[0];
      const gap = age < 172800 ? 1800 : age < 7776000 ? 10800 : 259200;
      if (i > 0 && p[0] - pts[i - 1][0] > gap) {
        if (cur.length) segs.push(cur);
        cur = [];
      }
      cur.push(p);
    }
    if (cur.length) segs.push(cur);
    return segs;
  }

  function buildKnots(seg, col, xOf, yOf, span) {
    if (!seg.length) return [];
    if (seg.length === 1) return [[xOf(seg[0][0]), yOf(seg[0][col])]];
    const runs = [];
    for (let i = 0; i < seg.length;) {
      let j = i;
      while (j + 1 < seg.length && seg[j + 1][col] === seg[i][col]) j++;
      runs.push([i, j, seg[i][col]]);
      i = j + 1;
    }
    if (runs.length === 1) {
      return [
        [xOf(seg[0][0]), yOf(seg[0][col])],
        [xOf(seg[seg.length - 1][0]), yOf(seg[seg.length - 1][col])]
      ];
    }
    const raw = [[seg[0][0], seg[0][col]]];
    for (let k = 0; k < runs.length; k++) {
      const [a, b, val] = runs[k];
      const tA = seg[a][0], tB = seg[b][0], tM = 0.5 * (tA + tB);
      if (k === 0) {
        if (b > a && tB - tA > span * 0.03 && tM > raw[0][0]) raw.push([tM, val]);
      } else if (k === runs.length - 1) {
        if (b > a && tB - tA > span * 0.03 && tM > raw[raw.length - 1][0] && seg[seg.length - 1][0] > tM) {
          raw.push([tM, val]);
        }
      } else {
        raw.push([tM, val]);
      }
    }
    const last = seg[seg.length - 1];
    if (last[0] > raw[raw.length - 1][0] || last[col] !== raw[raw.length - 1][1]) {
      raw.push([last[0], last[col]]);
    }

    let pts = [];
    for (const [t, v] of raw) {
      const x = xOf(t), y = yOf(v);
      if (!pts.length || x > pts[pts.length - 1][0] + 1e-4) {
        pts.push([x, y]);
      } else {
        pts[pts.length - 1][1] = y;
      }
    }
    if (pts.length <= 2) return pts;

    const segSpanX = pts[pts.length - 1][0] - pts[0][0];
    const maxBins = Math.max(6, Math.min(40, Math.round(segSpanX / 12)));
    if (pts.length > maxBins + 2) {
      const x0 = pts[0][0], dx = Math.max(1e-6, segSpanX);
      const buckets = Array.from({length: maxBins}, () => []);
      for (let i = 1; i < pts.length - 1; i++) {
        const bi = Math.min(maxBins - 1, Math.max(0, Math.floor(((pts[i][0] - x0) / dx) * maxBins)));
        buckets[bi].push(pts[i]);
      }
      const binned = [pts[0]];
      for (const b of buckets) {
        if (!b.length) continue;
        let sx = 0, sy = 0;
        for (const pt of b) { sx += pt[0]; sy += pt[1]; }
        const mx = sx / b.length, my = sy / b.length;
        if (mx > binned[binned.length - 1][0] + 1e-4 && mx < pts[pts.length - 1][0] - 1e-4) {
          binned.push([mx, my]);
        }
      }
      binned.push(pts[pts.length - 1]);
      pts = binned;
    }

    // Merge overly close interior knots so bursty timestamps produce flowing splines.
    if (pts.length > 3) {
      const merged = [pts[0]];
      let accX = pts[1][0], accY = pts[1][1], cnt = 1;
      for (let i = 2; i < pts.length - 1; i++) {
        if (pts[i][0] - merged[merged.length - 1][0] < 5 && (pts[i][0] - accX / cnt) < 5) {
          accX += pts[i][0];
          accY += pts[i][1];
          cnt++;
        } else {
          merged.push([accX / cnt, accY / cnt]);
          accX = pts[i][0];
          accY = pts[i][1];
          cnt = 1;
        }
      }
      const lastMidX = accX / cnt, lastMidY = accY / cnt;
      if (pts[pts.length - 1][0] - lastMidX < 3 && merged.length > 1) {
        const prev = merged[merged.length - 1];
        prev[0] = (prev[0] + lastMidX) * 0.5;
        prev[1] = (prev[1] + lastMidY) * 0.5;
      } else if (lastMidX > merged[merged.length - 1][0] + 1e-4 && lastMidX < pts[pts.length - 1][0] - 1e-4) {
        merged.push([lastMidX, lastMidY]);
      }
      merged.push(pts[pts.length - 1]);
      pts = merged;
    }
    return pts;
  }

  function monotoneCubicPath(pts) {
    const n = pts.length;
    if (!n) return '';
    if (n === 1) return `M${f2(pts[0][0])},${f2(pts[0][1])}L${f2(pts[0][0])},${f2(pts[0][1])}`;
    if (n === 2) return `M${f2(pts[0][0])},${f2(pts[0][1])}L${f2(pts[1][0])},${f2(pts[1][1])}`;
    const h = [], d = [], m = new Array(n).fill(0);
    for (let i = 0; i < n - 1; i++) {
      const hi = Math.max(1e-4, pts[i + 1][0] - pts[i][0]);
      h.push(hi);
      d.push((pts[i + 1][1] - pts[i][1]) / hi);
    }
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for (let i = 1; i < n - 1; i++) {
      if (d[i - 1] * d[i] > 0) {
        const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1];
        m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
      } else {
        m[i] = 0;
      }
    }
    for (let i = 0; i < n - 1; i++) {
      if (Math.abs(d[i]) < 1e-9) {
        m[i] = 0;
        m[i + 1] = 0;
        continue;
      }
      const a = m[i] / d[i], b = m[i + 1] / d[i], sq = a * a + b * b;
      if (sq > 9) {
        const tau = 3 / Math.sqrt(sq);
        m[i] = tau * a * d[i];
        m[i + 1] = tau * b * d[i];
      }
    }
    const clampY = y => Math.max(PT, Math.min(PB, y));
    let out = `M${f2(pts[0][0])},${f2(pts[0][1])}`;
    for (let i = 0; i < n - 1; i++) {
      const x0 = pts[i][0], y0 = pts[i][1], x1 = pts[i + 1][0], y1 = pts[i + 1][1];
      const dx3 = h[i] / 3;
      const c1x = x0 + dx3, c1y = clampY(y0 + dx3 * m[i]);
      const c2x = x1 - dx3, c2y = clampY(y1 - dx3 * m[i + 1]);
      out += `C${f2(c1x)},${f2(c1y)} ${f2(c2x)},${f2(c2y)} ${f2(x1)},${f2(y1)}`;
    }
    return out;
  }

  function applyHoverEmphasis(card, pf) {
    qa('.chart-line, .chart-area, .chart-dot, .chart-halo', card).forEach(el => {
      const match = el.dataset.platform === pf;
      el.classList.toggle('is-muted', Boolean(pf) && !match);
      el.classList.toggle('is-active', Boolean(pf) && match);
    });
  }

  function charts() {
    const rng = rangeSel ? rangeSel.value : 'all';
    const cutoff = rng === 'all' ? 0 : Date.now() / 1000 - Number(rng) * 86400;
    const vals = hist.filter(p => p[0] >= cutoff);
    const st = vals[0]?.[0], en = vals[vals.length - 1]?.[0];
    const span = vals.length > 1 ? Math.max(1, en - st) : 1;
    const dts = qa('[data-stats-dates] span'), sels = [];
    tx(dts[0], vals.length ? dt(st) : '');
    tx(dts[1], vals.length ? dt(en) : '');

    const near = ts => {
      let lo = 0, hi = vals.length - 1;
      while (lo < hi) {
        const m = (lo + hi) >> 1;
        if (vals[m][0] < ts) lo = m + 1;
        else hi = m;
      }
      return lo > 0 && ts - vals[lo - 1][0] <= vals[lo][0] - ts ? lo - 1 : lo;
    };
    const pick = (pos, rem = false) => {
      const p = vals[pos];
      if (!p) return;
      sels.forEach(fn => fn(p));
      if (rem) selT = p[0] === en ? null : p[0];
    };
    const insp = c => qa('[data-chart]').forEach(x => x.classList.toggle('is-inspecting', x === c));

    const COLS = [
      [{c: 1, n: 'PhoneticToolbox', pf: 'ptb-views'}, {c: 6, n: 'VoxFigura', pf: 'vf-views'}],
      [{c: 2, n: 'PhoneticToolbox', pf: 'ptb'}, {c: 5, n: "IPA input method", pf: 'ime'}, {c: 7, n: 'VoxFigura', pf: 'vf'}],
      [{c: 3, n: 'PhoneticToolbox', pf: 'ptb-web'}, {c: 8, n: 'VoxFigura', pf: 'vf-web'}],
      [{c: 4, n: 'PhoneticToolbox', pf: 'ptb-stars'}, {c: 9, n: 'VoxFigura', pf: 'vf-stars'}]
    ];

    qa('[data-chart]').forEach((card, idx) => {
      const key = keys[idx], cols = COLS[idx];
      const ser = cols.map(s => ({...s, v: vals.filter(p => ok(p[s.c]))}));
      const hasR = ser.some(s => s.v.length);
      const svg = q('.chart-plot svg', card), emp = q('.chart-empty', card), sl = q('input', card), out = q('output', card);
      const yAxis = q('.chart-yaxis', card), axMax = q('[data-axis-max]', card), axMid = q('[data-axis-mid]', card), axMin = q('[data-axis-min]', card);
      const deltaEl = q('[data-stat-delta]', card);
      const legendBtns = qa('.stats-legend-pill', card);

      let focPf = focused.get(key) || null;
      if (focPf && !ser.some(s => s.pf === focPf && s.v.length)) {
        focused.delete(key);
        focPf = null;
      }
      const activeSer = focPf ? ser.filter(s => s.pf === focPf) : ser.filter(s => s.v.length);

      legendBtns.forEach(btn => {
        const pf = btn.dataset.legendSeries, hasPts = ser.some(s => s.pf === pf && s.v.length);
        btn.disabled = !hasPts;
        sa(btn, 'aria-pressed', focPf === pf);
        btn.classList.toggle('is-focused', focPf === pf);
        btn.classList.toggle('is-dimmed', Boolean(focPf) && focPf !== pf);
        btn.onclick = () => {
          focused.set(key, focPf === pf ? null : pf);
          if (!focused.get(key)) focused.delete(key);
          charts();
        };
        btn.onpointerenter = () => { if (!focPf && hasPts) applyHoverEmphasis(card, pf); };
        btn.onpointerleave = () => { if (!focPf) applyHoverEmphasis(card, null); };
      });

      svg.replaceChildren();
      emp.hidden = hasR;
      sl.disabled = vals.length < 2 || !hasR;
      sl.oninput = sl.onkeydown = sl.onpointermove = sl.onpointerdown = sl.onpointerleave = sl.onfocus = sl.onblur = null;

      if (!vals.length || !hasR) {
        if (yAxis) yAxis.hidden = true;
        if (deltaEl) deltaEl.hidden = true;
        sl.min = '0';
        sl.max = '1';
        sl.value = '0';
        sl.removeAttribute('aria-valuetext');
        tx(out, "No records yet");
        return;
      }

      let rawMin = Infinity, rawMax = -Infinity;
      for (const s of activeSer) {
        for (const p of s.v) {
          const val = p[s.c];
          if (val < rawMin) rawMin = val;
          if (val > rawMax) rawMax = val;
        }
      }
      const isFlat = rawMin === rawMax;
      const ySpan = isFlat ? 1 : rawMax - rawMin;

      if (yAxis) {
        yAxis.hidden = false;
        if (isFlat) {
          tx(axMax, '');
          tx(axMid, num(rawMin));
          tx(axMin, '');
        } else {
          tx(axMax, num(rawMax));
          tx(axMid, ySpan >= 2 ? num(Math.round((rawMin + rawMax) / 2)) : '');
          tx(axMin, num(rawMin));
        }
      }

      if (deltaEl) {
        const hasDelta = rng !== 'all' && activeSer.some(s => s.v.length >= 2);
        deltaEl.hidden = !hasDelta;
        if (hasDelta) {
          let diff = 0;
          for (const s of activeSer) {
            if (s.v.length >= 2) diff += s.v[s.v.length - 1][s.c] - s.v[0][s.c];
          }
          deltaEl.classList.toggle('is-flat', diff === 0);
          deltaEl.classList.toggle('is-down', diff < 0);
          tx(deltaEl, diff > 0 ? fmt('+%s', num(diff)) : diff < 0 ? fmt('−%s', num(-diff)) : '0');
        }
      }

      const singleTime = vals.length <= 1 || st === en;
      const xOf = ts => singleTime ? (PL + PR) * 0.5 : PL + ((ts - st) / span) * PW;
      const yOf = val => isFlat ? PM : PB - ((val - rawMin) / ySpan) * PH;

      sl.min = String(st);
      sl.max = String(singleTime ? st + 1 : st + span);
      sl.step = '1';

      const nd = (tag, at, par = svg) => {
        const e = D.createElementNS('http://www.w3.org/2000/svg', tag);
        for (const [k, v] of Object.entries(at)) sa(e, k, v);
        par.append(e);
        return e;
      };
      tx(nd('title', {}), fmt("%s, %s real samples. Hover, click, or use arrow keys to inspect across all four charts.", q('h3', card).textContent.trim(), vals.filter(p => cols.some(s => ok(p[s.c]))).length));

      for (const gy of (isFlat ? [PM] : [PT, PM, PB])) {
        nd('path', {d: `M${PL} ${f2(gy)}H${PR}`, class: 'chart-grid'});
      }

      const defs = nd('defs', {});
      const cl = nd('line', {x1: PR, x2: PR, y1: PT, y2: PB, class: 'chart-cursor'});
      const soloMode = activeSer.length === 1;

      for (const s of activeSer) {
        const gid = fmt('stats-fill-%s-%s', key, s.pf);
        const grad = nd('linearGradient', {id: gid, x1: 0, y1: 0, x2: 0, y2: 1}, defs);
        nd('stop', {offset: '0%', 'stop-color': s.pf === 'ptb-views' || s.pf === 'ptb' || s.pf === 'ptb-web' || s.pf === 'ptb-stars' ? 'var(--chart-color)' : fmt('var(--%s-color, var(--chart-color))', s.pf === 'vf-views' ? 'vf-view' : s.pf === 'ime' ? 'ime-dl' : s.pf === 'vf' ? 'vf-dl' : s.pf === 'vf-web' ? 'vf-web' : 'vf-star'), 'stop-opacity': soloMode ? '.17' : '.08'}, grad);
        nd('stop', {offset: '100%', 'stop-color': s.pf === 'ptb-views' || s.pf === 'ptb' || s.pf === 'ptb-web' || s.pf === 'ptb-stars' ? 'var(--chart-color)' : fmt('var(--%s-color, var(--chart-color))', s.pf === 'vf-views' ? 'vf-view' : s.pf === 'ime' ? 'ime-dl' : s.pf === 'vf' ? 'vf-dl' : s.pf === 'vf-web' ? 'vf-web' : 'vf-star'), 'stop-opacity': '0'}, grad);

        const segs = splitSegments(s.v);
        let dAll = '', arAll = '';
        for (const seg of segs) {
          const knots = buildKnots(seg, s.c, xOf, yOf, span);
          if (!knots.length) continue;
          const pSeg = monotoneCubicPath(knots);
          dAll += pSeg;
          if (knots.length >= 2) {
            const firstX = f2(knots[0][0]), lastX = f2(knots[knots.length - 1][0]);
            arAll += pSeg + `L${lastX},${PB}L${firstX},${PB}Z`;
          }
        }
        if (arAll) nd('path', {d: arAll, class: 'chart-area', 'data-platform': s.pf, fill: `url(#${gid})`});
        if (dAll) nd('path', {d: dAll, class: 'chart-line', 'data-platform': s.pf});
        s.hl = nd('ellipse', {cx: 0, cy: 0, rx: 7.2, ry: 7.2, class: 'chart-halo', 'data-platform': s.pf});
        s.mk = nd('ellipse', {cx: 0, cy: 0, rx: 3.6, ry: 3.6, class: 'chart-dot', 'data-platform': s.pf});
      }

      sels.push(p => {
        sl.value = String(p[0]);
        const cx = xOf(p[0]);
        sa(cl, 'x1', f2(cx));
        sa(cl, 'x2', f2(cx));
        cl.style.display = p[0] === en ? 'none' : '';

        const lbs = [];
        const tipItems = mk('div', 'chart-tip-items');
        for (const s of ser) {
          let lo = 0, hi = s.v.length;
          while (lo < hi) {
            const m = (lo + hi) >> 1;
            if (s.v[m][0] <= p[0]) lo = m + 1;
            else hi = m;
          }
          const sm = s.v[lo - 1];
          const drawn = activeSer.includes(s);
          if (drawn && s.mk) {
            const showDot = Boolean(sm);
            s.mk.style.display = showDot ? '' : 'none';
            if (s.hl) s.hl.style.display = showDot ? '' : 'none';
            if (showDot) {
              const x = f2(xOf(sm[0])), y = f2(yOf(sm[s.c]));
              sa(s.mk, 'cx', x);
              sa(s.mk, 'cy', y);
              if (s.hl) { sa(s.hl, 'cx', x); sa(s.hl, 'cy', y); }
            }
          }
          const vt = sm ? fmt(idx === 3 ? "%s" : "%s", num(sm[s.c])) : "No records yet";
          const label = fmt('%s %s', s.n, vt);
          lbs.push(label);
          const row = mk('span', 'chart-tip-row');
          const dot = mk('span', 'chart-tip-dot');
          dot.dataset.platform = s.pf;
          row.append(dot, label);
          tipItems.append(row);
        }
        out.replaceChildren(mk('span', 'chart-tip-time', dt(p[0])), tipItems);
        out.classList.toggle('is-tip-right', cx <= (PL + PR) * 0.5);
        sa(sl, 'aria-valuetext', fmt('%s · %s', dt(p[0]), lbs.join(' · ')));
      });

      sl.oninput = () => pick(near(Number(sl.value)), true);
      sl.onkeydown = e => {
        if (e.key === 'Escape') {
          selT = null;
          pick(vals.length - 1);
          card.classList.remove('is-inspecting');
          return;
        }
        const off = {ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10};
        if (!(e.key in off) && e.key !== 'Home' && e.key !== 'End') return;
        e.preventDefault();
        const cur = near(Number(sl.value));
        const next = e.key === 'Home' ? 0 : e.key === 'End' ? vals.length - 1 : Math.max(0, Math.min(vals.length - 1, cur + off[e.key]));
        pick(next, true);
      };
      const ptAt = e => {
        if (sl.disabled) return;
        const r = rc(svg);
        if (!r.width) return;
        const frac = Math.max(0, Math.min(1, (((e.clientX - r.left) / r.width) * 480 - PL) / PW));
        insp(card);
        pick(near(st + frac * span), true);
      };
      sl.onpointerdown = ptAt;
      sl.onpointermove = e => { if (e.pointerType === 'mouse' || e.buttons) ptAt(e); };
      sl.onfocus = () => insp(card);
      sl.onblur = () => {
        card.classList.remove('is-inspecting');
        if (selT != null && !qa('[data-chart].is-inspecting').length) {
          selT = null;
          pick(vals.length - 1);
        }
      };
      sl.onpointerleave = e => {
        if (e.pointerType === 'mouse' && D.activeElement !== sl) {
          card.classList.remove('is-inspecting');
          if (selT != null && !qa('[data-chart].is-inspecting').length) {
            selT = null;
            pick(vals.length - 1);
          }
        }
      };
    });

    if (!vals.length) return;
    pick(selT == null ? vals.length - 1 : near(selT));
    align();
  }

  const fj = u => fetch(u, {cache: 'no-store', credentials: 'omit'});
  async function snap(withH) {
    for (let i = 0; i < (withH ? 2 : 1); i++) {
      const r = await fj('/site-stats.json');
      if (!r.ok) throw Error();
      const data = await r.json();
      if (!withH) return {data, series: null, vfSeries: null};
      const [h, vh] = await Promise.all([
        fj('/site-stats-history.json'),
        data.voxfigura ? fj('/voxfigura-stats-history.json').catch(() => null) : null
      ]);
      if (!h.ok) throw Error();
      const series = await h.json();
      if (series.schema !== 1 || !isArr(series.points)) throw Error();
      const vfSeries = vh?.ok ? await vh.json().catch(() => null) : null;
      if (i === 0 && data.historyUpdatedAt && series.updatedAt && data.historyUpdatedAt !== series.updatedAt) continue;
      return {data, series, vfSeries};
    }
    throw Error();
  }

  const set = (s, v) => tx(q(s), v);
  async function upd(forceH = false) {
    if (D.hidden) return;
    if (busy) {
      if (forceH || (hAct && !hist.length)) needH = true;
      return;
    }
    busy = true;
    try {
      const {data, series, vfSeries} = await snap(forceH || hAct), d = data.downloads;
      const mac = d?.macos, ime = d?.ime, ut = d?.untimed?.total ?? 0, vf = data.voxfigura;
      if (!ok(ut) || data.schema !== 1 || ![data.pageViews, d?.total, d?.portable, d?.installer].every(ok) ||
          (mac != null && !ok(mac)) || (ime != null && !ok(ime)) ||
          d.total !== d.portable + d.installer + (mac ?? 0) + (ime ?? 0)) throw Error();
      const vfV = ok(vf?.pageViews) ? vf.pageViews : 0;
      const vfD = ok(vf?.downloads) ? vf.downloads : 0;
      const vfW = ok(vf?.webUses) ? vf.webUses : 0;
      const vfS = ok(vf?.github?.count) ? vf.github.count : 0;
      [
        data.pageViews + vfV,
        d.total + vfD,
        ok(data.webUses) ? data.webUses + vfW : (vfW ? vfW : null),
        ok(data.github?.count) ? data.github.count + vfS : null
      ].forEach((v, i) => set(fmt('[data-stat="%s"]', keys[i]), ok(v) ? num(v) : '—'));
      [
        ['view="ptb"', num(data.pageViews)],
        ['view="voxfigura"', vf ? num(vfV) : '—'],
        ['platform="ptb"', num(d.portable + d.installer + (mac ?? 0))],
        ['platform="ime"', ok(ime) ? num(ime) : '—'],
        ['platform="voxfigura"', vf ? num(vfD) : '—'],
        ['web="ptb"', ok(data.webUses) ? num(data.webUses) : '—'],
        ['web="voxfigura"', ok(vf?.webUses) ? num(vfW) : '—'],
        ['star="ptb"', ok(data.github?.count) ? num(data.github.count) : '—'],
        ['star="voxfigura"', ok(vf?.github?.count) ? num(vfS) : '—']
      ].forEach(([s, v]) => set(fmt('[data-stat-%s]', s), v));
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
      if (needH) {
        needH = false;
        void upd(true);
      }
    }
  }

  const actH = () => {
    hAct = true;
    if (!hist.length) {
      if (busy) needH = true;
      else void upd(true);
    }
  };
  const onRange = val => {
    syncRangeUI(val);
    selT = null;
    if (!hAct) actH();
    else charts();
  };
  if (rangeSel) rangeSel.addEventListener('change', () => onRange(rangeSel.value));
  pillBtns.forEach(btn => btn.addEventListener('click', () => onRange(btn.dataset.statsPeriod)));
  ['focusin', 'pointerenter'].forEach(ev => pn.addEventListener(ev, actH, {once: true}));
  if ('IntersectionObserver' in W) {
    const obs = new IntersectionObserver(es => {
      if (es.some(e => e.isIntersecting)) {
        obs.disconnect();
        actH();
      }
    }, {rootMargin: '400px 0px'});
    obs.observe(pn);
  } else {
    hAct = true;
  }
  D.addEventListener('visibilitychange', () => {
    if (!D.hidden && (Date.now() - lastF >= 30000 || (hAct && !hist.length))) void upd(hAct && !hist.length);
  });
  void upd(false);
  setInterval(() => void upd(), 60000);
})();
