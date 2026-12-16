// Charts of the project page. Plain HTML elements, positioned in percent, so they resize with the page.
(function () {
  const D = window.WSP_DATA;
  const METHODS = ['GRPO', 'WSP'];
  const SHORT = { 'ARC-Challenge': 'ARC-C' };

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  const pct = (x) => x.toFixed(3) + '%';
  function signed(x, digits) {
    const s = Math.abs(x).toFixed(digits === undefined ? 1 : digits);
    if (Number(s) === 0) return s;
    return (x > 0 ? '+' : '−') + s;
  }
  function pText(p) {
    if (p >= 0.995) return 'p = 1';
    if (p < 0.001) return 'p < 0.001';
    return 'p = ' + (p < 0.01 ? p.toFixed(4) : p.toFixed(p < 0.1 ? 3 : 2));
  }
  const modelName = (id) => D.models.find((m) => m.id === id).name;
  const ofModel = (id) => D.settings.filter((s) => s.model === id);

  // ---------- tooltip ----------
  const tip = document.getElementById('tip');
  function fillTip(lines) {
    tip.replaceChildren();
    lines.forEach((l, k) => {
      const p = el('p', k === 0 ? 't' : '');
      if (k === 0) p.textContent = l;
      else {
        const key = el('i');
        key.style.background = l.color || 'transparent';
        p.append(key, el('b', '', l.value), el('span', '', l.label));
      }
      tip.append(p);
    });
  }
  function placeTip(x, y) {
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - w - 8)) + 'px';
    tip.style.top = (y + 18 + h > innerHeight ? y - h - 12 : y + 18) + 'px';
  }
  function placeAtNode() {
    const r = tip.owner.getBoundingClientRect();
    placeTip(r.left + Math.min(r.width / 2, 220), r.bottom - 14);
  }
  // The tip follows a mouse; after a tap or keyboard focus it stays at the row.
  function withTip(node, lines) {
    const show = (pinned) => { fillTip(lines); tip.owner = node; tip.pinned = pinned; tip.hidden = false; };
    const hide = () => { tip.hidden = true; };
    let touch = false;
    node.tabIndex = 0;
    node.setAttribute('role', 'img');
    node.setAttribute('aria-label', lines.map((l, k) => (k ? l.label + ' ' + l.value : l)).join('; '));
    node.addEventListener('pointerdown', (e) => { touch = e.pointerType !== 'mouse'; });
    node.addEventListener('pointermove', (e) => {
      if (e.pointerType !== 'mouse') return;
      if (tip.hidden || tip.owner !== node || tip.pinned) show(false);
      placeTip(e.clientX, e.clientY);
    });
    node.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') hide(); });
    node.addEventListener('click', () => { if (touch) { show(true); placeAtNode(); } });
    node.addEventListener('focus', () => { if (node.matches(':focus-visible')) { show(true); placeAtNode(); } });
    node.addEventListener('blur', hide);
  }
  addEventListener('scroll', () => { if (!tip.hidden) { if (tip.pinned) placeAtNode(); else tip.hidden = true; } }, { passive: true });
  document.addEventListener('pointerdown', (e) => { if (!tip.hidden && !tip.owner.contains(e.target)) tip.hidden = true; });

  function legend(box, items) {
    box.replaceChildren(...items.map((it) => {
      const s = el('span'), i = el('i', it.round ? 'round' : '');
      if (it.ring) { i.style.border = '2px solid ' + it.color; } else i.style.background = it.color;
      if (it.faded) i.style.opacity = 0.38;
      s.append(i, document.createTextNode(it.label));
      return s;
    }));
  }

  // ---------- horizontal bars, two rows (GRPO, WSP) per benchmark ----------
  function bars(box, rows, domain, ticks) {
    const [lo, hi] = domain, at = (v) => ((v - lo) / (hi - lo)) * 100;
    const root = el('div', 'bars'), grid = el('div', 'bars-grid');
    ticks.forEach((t) => { const l = el('i', t === 0 ? 'zero' : ''); l.style.left = pct(at(t)); grid.append(l); });
    root.append(grid);
    let last = null;
    rows.forEach((r) => {
      if (r.bench !== last) { const h = el('h4'); h.append(el('span', '', r.bench)); root.append(h); last = r.bench; }
      const row = el('div', 'bar-row'), track = el('div', 'track');
      row.append(el('span', 'bar-name', r.method), track);
      if (r.empty) {
        const e = el('em', '', 'no edit'); e.style.left = pct(at(0)); track.append(e);
      } else {
        let pos = 0, neg = 0;
        const segs = r.parts.filter((p) => Math.abs(p.v) > 0.004);
        segs.forEach((p) => {
          const from = p.v > 0 ? pos : neg + p.v, seg = el('i', p.faded ? 'ns' : '');
          seg.style.left = pct(at(from)); seg.style.background = p.color;
          seg.style.width = 'calc(' + pct((Math.abs(p.v) / (hi - lo)) * 100) + (p.v > 0 && pos > 0 ? ' - 2px)' : ')');
          if (p.v > 0 && pos > 0) seg.style.marginLeft = '2px';
          if (p.v > 0) pos += p.v; else neg += p.v;
          p.node = seg;
        });
        // round only the outer end of each stack
        const lastPos = segs.filter((p) => p.v > 0).pop(), lastNeg = segs.filter((p) => p.v < 0).pop();
        if (lastPos) lastPos.node.style.borderRadius = '0 4px 4px 0';
        if (lastNeg) lastNeg.node.style.borderRadius = '4px 0 0 4px';
        segs.forEach((p) => track.append(p.node));
        const b = el('b', '', signed(r.total)); b.style.left = pct(at(Math.max(pos, 0))); track.append(b);
      }
      withTip(row, r.tip);
      root.append(row);
    });
    const axis = el('div', 'bars-axis');
    ticks.forEach((t) => { const s = el('span', '', String(t).replace('-', '−')); s.style.left = pct(at(t)); axis.append(s); });
    root.append(axis);
    box.replaceChildren(root);
  }

  const css = getComputedStyle(document.documentElement);
  const C = Object.fromEntries(['grpo', 'wsp', 'base', 'len', 'rec'].map((k) => [k, css.getPropertyValue('--' + k).trim()]));
  const MC = [C.grpo, C.wsp];

  function drawSplit(model) {
    const split = [], sub = [], table = [];
    ofModel(model).forEach((s) => METHODS.forEach((m, j) => {
      const empty = j === 1 && s.empty, head = modelName(model) + ' · ' + s.bench + ' · ' + m;
      const sig = s.p[j] < 0.05, ssig = s.sub.p[j] < 0.05;
      split.push({
        bench: s.bench, method: m, empty, total: s.gain[j],
        parts: [{ v: s.len[j], color: C.len }, { v: s.rec[j], color: C.rec }],
        tip: empty ? [head, { value: '0', label: 'no edit delivered' }] : [head,
          { value: signed(s.gain[j], 2), label: 'strict gain, ' + pText(s.p[j]) + (sig ? '' : ' (not significant)') },
          { value: signed(s.len[j], 2), label: 'lenient gain (content)', color: C.len },
          { value: signed(s.rec[j], 2), label: 'recovered answers (format)', color: C.rec }],
      });
      sub.push({
        bench: s.bench, method: m, empty, total: s.sub.d[j],
        parts: [{ v: s.sub.d[j], color: MC[j], faded: !ssig }],
        tip: empty ? [head, { value: '0', label: 'no edit delivered' }] : [head,
          { value: signed(s.sub.d[j], 2), label: 'change, ' + pText(s.sub.p[j]) + (ssig ? '' : ' (not significant)'), color: MC[j] },
          { value: s.sub.n.toLocaleString('en-US'), label: 'questions with a readable base answer' }],
      });
      table.push([s.bench, m].concat(empty ? ['no edit', '–', '–', '–', '–', '–'] : [signed(s.gain[j], 2), signed(s.len[j], 2), signed(s.rec[j], 2), pText(s.p[j]).slice(2).replace('= ', ''), signed(s.sub.d[j], 2), pText(s.sub.p[j]).slice(2).replace('= ', '')]));
    }));
    // the scales stay fixed when the model changes, so bars can be compared across models
    bars(document.getElementById('chart-fcs'), split, [-5, 50], [0, 10, 20, 30, 40, 50]);
    bars(document.getElementById('chart-sub'), sub, [-5, 25], [0, 10, 20]);
    const t = el('table', 'plain'), hr = el('tr');
    ['Benchmark', 'Method', 'Strict gain', 'Lenient gain', 'Recovered', 'p', 'Readable only', 'p'].forEach((h) => { const th = el('th', '', h); th.scope = 'col'; hr.append(th); });
    const th = el('thead'), tb = el('tbody'); th.append(hr);
    table.forEach((r) => { const tr = el('tr'); r.forEach((c) => tr.append(el('td', '', c))); tb.append(tr); });
    t.append(th, tb);
    document.getElementById('fcs-table').replaceChildren(t);
  }

  // ---------- accuracy table with a dot plot in each row ----------
  const METRICS = [
    { id: 'strict', label: 'Strict accuracy', p: 'p' },
    { id: 'lenient', label: 'Lenient accuracy', p: 'plen' },
    { id: 'parse', label: 'Parse rate', p: null },
  ];
  function drawMain(metric) {
    const M = METRICS.find((m) => m.id === metric);
    const t = el('table', 'acc'), head = el('thead'), hr = el('tr');
    const h0 = el('th', '', 'Benchmark'), hp = el('th', 'plot'), ticks = el('span', 'ticks');
    [0, 25, 50, 75, 100].forEach((v) => { const s = el('span', '', v === 100 ? '100%' : String(v)); s.style.left = v + '%'; ticks.append(s); });
    hp.append(ticks); h0.scope = hp.scope = 'col'; hr.append(h0, hp);
    ['Base', 'GRPO', 'WSP'].forEach((x) => { const h = el('th', 'v', x); h.scope = 'col'; hr.append(h); });
    head.append(hr); t.append(head);
    D.models.forEach((m) => {
      const tb = el('tbody'), gr = el('tr'), gh = el('th', '', m.name);
      gh.scope = 'rowgroup'; gh.colSpan = 5; gr.append(gh); tb.append(gr);
      ofModel(m.id).forEach((s) => {
        const v = s[metric], best = Math.max(...v), tr = el('tr', 'r'), name = el('td', '', s.bench);
        const cell = el('td', 'plot'), d = el('span', 'dots'), line = el('u');
        line.style.left = Math.min(...v) + '%'; line.style.width = best - Math.min(...v) + '%';
        d.append(line);
        [['b', v[0]], ['g', v[1]], [s.empty ? 'w0' : 'w', v[2]]].forEach(([c, x]) => { const i = el('i', c); i.style.left = x + '%'; d.append(i); });
        cell.append(d); tr.append(name, cell);
        v.forEach((x, j) => {
          const td = el('td', 'v'), num = el(x === best && !(j === 2 && s.empty && v[1] === best) ? 'b' : 'span', '', x.toFixed(2));
          td.append(num);
          if (j && M.p && !(j === 2 && s.empty) && s[M.p][j - 1] < 0.05 && x > v[0]) td.append(el('sup', '', '*'));
          tr.append(td);
        });
        const lines = [m.name + ' · ' + s.bench,
          { value: v[0].toFixed(2), label: 'base', color: C.base },
          { value: v[1].toFixed(2), label: 'GRPO' + (M.p ? ', ' + pText(s[M.p][0]) + ' vs. base' : ''), color: C.grpo },
          { value: v[2].toFixed(2), label: s.empty ? 'WSP, no edit delivered' : 'WSP' + (M.p ? ', ' + pText(s[M.p][1]) + ' vs. base' : ''), color: C.wsp }];
        if (M.p && !s.empty) lines.push({ value: pText(s[M.p][2]).slice(2).replace('= ', ''), label: 'p-value, WSP vs. GRPO' });
        withTip(d, lines);
        tb.append(tr);
      });
      t.append(tb);
    });
    const foot = el('p', 'foot', M.p
      ? 'Bold: best of the three. * significantly above the base model (exact McNemar test, p < 0.05).'
      : 'Bold: best of the three. The parse rate is the share of responses in which the strict grader finds a final answer.');
    // explicit roles, because the phone layout turns the table rows into grids
    const roles = { table: 'table', thead: 'rowgroup', tbody: 'rowgroup', tr: 'row', td: 'cell', 'th[scope="col"]': 'columnheader', 'th[scope="rowgroup"]': 'rowheader' };
    Object.entries(roles).forEach(([q, role]) => (q === 'table' ? [t] : t.querySelectorAll(q)).forEach((x) => x.setAttribute('role', role)));
    document.getElementById('chart-main').replaceChildren(t, foot);
  }

  legend(document.getElementById('fcs-legend'), [{ color: C.len, label: 'Lenient gain (content)' }, { color: C.rec, label: 'Recovered answers (format)' }]);
  legend(document.getElementById('sub-legend'), [{ color: C.grpo, label: 'GRPO' }, { color: C.wsp, label: 'WSP' }, { color: '#6b7680', faded: true, label: 'Faded: not significant' }]);
  legend(document.getElementById('main-legend'), [{ color: C.base, round: true, label: 'Base model' }, { color: C.grpo, round: true, label: 'GRPO' }, { color: C.wsp, round: true, label: 'WSP' }, { color: C.wsp, round: true, ring: true, label: 'WSP, no edit (same as base)' }]);

  window.WSP_CHARTS = { drawSplit, drawMain, METRICS };
})();
