// Page behavior: filters, example tabs, section highlighting, copy button.
(function () {
  const D = window.WSP_DATA, Charts = window.WSP_CHARTS;
  const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];

  // A row of buttons in which exactly one is pressed.
  function filter(box, options, start, onPick) {
    const buttons = options.map(({ id, label }) => {
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = label;
      b.addEventListener('click', () => pick(id));
      box.append(b);
      return [id, b];
    });
    function pick(id) {
      buttons.forEach(([k, b]) => b.setAttribute('aria-pressed', String(k === id)));
      onPick(id);
    }
    pick(start);
  }

  const models = D.models.map((m) => ({ id: m.id, label: m.name }));
  filter($('#edit-filter'), models.concat({ id: 'all', label: 'All 20 sessions' }), 'Qwen3', (id) => {
    $$('#edit-grid .edit').forEach((c) => { c.hidden = id !== 'all' && c.dataset.model !== id; });
  });
  filter($('#fcs-filter'), models, 'Qwen3', Charts.drawSplit);
  filter($('#metric-filter'), Charts.METRICS, 'strict', Charts.drawMain);

  // Example tabs, with arrow-key support.
  const tabs = $$('[role="tab"]');
  function openTab(tab, focus) {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
    });
    if (focus) tab.focus();
  }
  tabs.forEach((t, i) => {
    t.addEventListener('click', () => openTab(t));
    t.addEventListener('keydown', (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (step) { e.preventDefault(); openTab(tabs[(i + step + tabs.length) % tabs.length], true); }
    });
  });

  // Squares for "18 of 20".
  $$('.units').forEach((u) => {
    u.setAttribute('aria-hidden', 'true');
    for (let k = 0; k < Number(u.dataset.of); k++) {
      const i = document.createElement('i');
      if (k < Number(u.dataset.on)) i.className = u.dataset.m;
      u.append(i);
    }
  });

  // Highlight the current section in the table of contents.
  const links = $$('.toc li a'), bar = $('.toc');
  const sections = links.map((a) => document.querySelector(a.getAttribute('href')));
  let current = null;
  function onScroll() {
    const line = innerHeight * 0.3;
    let k = -1;
    sections.forEach((s, j) => { if (s.getBoundingClientRect().top <= line) k = j; });
    if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) k = sections.length - 1;
    if (k !== current) {
      current = k;
      links.forEach((a, j) => (j === k ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current')));
      if (bar.scrollWidth > bar.clientWidth) bar.scrollTo({ left: k < 0 ? 0 : links[k].offsetLeft - 60 });
    }
    $('.to-top').classList.toggle('on', scrollY > 700);
  }
  addEventListener('scroll', onScroll, { passive: true });
  addEventListener('resize', onScroll);
  onScroll();

  // Copy BibTeX.
  $$('.copy').forEach((b) => b.addEventListener('click', async () => {
    const label = b.querySelector('span'), text = $(b.dataset.copy).textContent;
    try {
      await navigator.clipboard.writeText(text);
      label.textContent = 'Copied';
    } catch (err) {
      const r = document.createRange(); r.selectNodeContents($(b.dataset.copy));
      const s = getSelection(); s.removeAllRanges(); s.addRange(r);
      label.textContent = 'Press Ctrl/Cmd + C';
    }
    setTimeout(() => { label.textContent = 'Copy'; }, 2000);
  }));
})();
