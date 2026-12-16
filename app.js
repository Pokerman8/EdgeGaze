'use strict';

// Accuracy: ICLR 2027/tables/main_results.tex.
// Cost: ICLR 2027/tables/efficiency.tex (Tonini has 53.8M measured params).
const models = [
  { name: 'HGTTR', params: 43.0, latency: 5.5, flops: 201.6, tableParams: 43.0, gf: [.917, .133, .069, .547], vat: [.893, .137, .821, .514] },
  { name: 'Tonini et al.', params: 53.8, latency: 5.4, flops: 163.2, tableParams: 54.0, gf: [.922, .072, .033, .573], vat: [.923, .102, .944, .607] },
  { name: 'GazeHTA', params: 862.4, latency: 43.0, flops: 1902.5, tableParams: 862.4, gf: [.929, .063, .025, .626], vat: [.957, .064, 1, .772] },
  { name: 'EdgeGaze N', variant: 'N', params: 8.5, latency: 3.1, flops: 10.9, tableParams: 8.5, gf: [.955, .065, .033, .721], vat: [.966, .075, .999, .804] },
  { name: 'EdgeGaze S', variant: 'S', params: 16.2, latency: 4.0, flops: 24.7, tableParams: 16.2, gf: [.959, .059, .029, .771], vat: [.978, .055, .999, .822] },
  { name: 'EdgeGaze M', variant: 'M', params: 26.7, latency: 4.9, flops: 51.0, tableParams: 26.7, gf: [.960, .056, .027, .798], vat: [.977, .056, 1, .824] }
];
const state = { axis: 'latency', variant: 'M', dataset: 'gf' };

function setPressed(selector, attribute, value) {
  document.querySelectorAll(selector).forEach(button => {
    const active = button.dataset[attribute] === value;
    button.classList.toggle('is-active', active);
    button.setAttribute('aria-pressed', String(active));
  });
}

const comparison = document.querySelector('.prediction-stage');
const split = document.querySelector('#compare-split');
const prediction = document.querySelector('#prediction-image');
const baseline = document.querySelector('#compare-baseline');
const methods = {
  gazehta: { name: 'GazeHTA', image: 'assets/prediction-gazehta.png' },
  gazelle: { name: 'Gaze-LLE', image: 'assets/prediction-gazelle.png' }
};

function updateSplit() {
  comparison.style.setProperty('--split', split.value + '%');
  comparison.querySelector('.compare-label').hidden = split.valueAsNumber < 22;
  baseline.hidden = split.valueAsNumber > 78;
  split.setAttribute('aria-valuetext', `${split.value}% EdgeGaze, ${100 - split.valueAsNumber}% ${baseline.textContent}`);
}

let opponent = 'gazehta';
function compare(key) {
  if (key !== 'edgegaze') opponent = key;
  const model = methods[opponent];
  prediction.src = key === 'edgegaze' ? 'assets/prediction-edgegaze.png' : model.image;
  prediction.alt = (key === 'edgegaze' ? 'EdgeGaze' : model.name) + ' predictions';
  baseline.textContent = model.name;
  split.value = key === 'edgegaze' ? 100 : 55;
  setPressed('[data-prediction]', 'prediction', key);
  updateSplit();
}
document.querySelectorAll('[data-prediction]').forEach(button => {
  button.addEventListener('click', () => compare(button.dataset.prediction));
});
split.addEventListener('input', () => {
  if (prediction.getAttribute('src') !== methods[opponent].image) {
    prediction.src = methods[opponent].image;
    prediction.alt = methods[opponent].name + ' predictions';
    setPressed('[data-prediction]', 'prediction', opponent);
  }
  updateSplit();
});
updateSplit();

const axisSettings = {
  latency: { min: 2.5, max: 65, ticks: [3, 5, 10, 20, 50], label: 'Engine latency (ms) (log)', unit: 'ms' },
  params: { min: 6, max: 1500, ticks: [10, 30, 100, 300, 1000], label: 'Total parameters (M) (log)', unit: 'M params' },
  flops: { min: 7, max: 3400, ticks: [10, 30, 100, 300, 1000, 3000], label: 'Compute (GFLOPs) (log)', unit: 'GFLOPs' }
};

function renderChart() {
  const config = axisSettings[state.axis];
  const width = Math.min(700, document.querySelector('#efficiency-chart').clientWidth);
  const plot = { left: 48, right: width - 23, top: 50, bottom: 274 };
  const x = value => plot.left + (Math.log(value) - Math.log(config.min)) / (Math.log(config.max) - Math.log(config.min)) * (plot.right - plot.left);
  const y = value => plot.bottom - (value - .04) / .11 * (plot.bottom - plot.top);
  const yTicks = [.04, .06, .08, .10, .12, .14];
  const ticks = width < 420 && state.axis !== 'latency' ? config.ticks.filter((_, index) => index % 2 === 0) : config.ticks;
  const vertical = ticks.map(tick => `<line class="chart-grid" x1="${x(tick)}" y1="${plot.top}" x2="${x(tick)}" y2="${plot.bottom}"/><text class="chart-axis" x="${x(tick)}" y="295" text-anchor="middle">${tick}</text>`).join('');
  const horizontal = yTicks.map(tick => `<line class="chart-grid" x1="${plot.left}" y1="${y(tick)}" x2="${plot.right}" y2="${y(tick)}"/><text class="chart-axis" x="40" y="${y(tick) + 4}" text-anchor="end">${tick.toFixed(2)}</text>`).join('');
  const ours = models.filter(model => model.variant);
  const path = ours.map((model, index) => `${index ? 'L' : 'M'}${x(model[state.axis])},${y(model.gf[1])}`).join(' ');
  const points = models.map(model => {
    const px = x(model[state.axis]);
    const py = y(model.gf[1]);
    const selected = model.variant === state.variant;
    const color = model.variant ? '#c1f67d' : '#79dad5';
    const label = model.variant ? model.variant : model.name;
    // Keep nearby latency points readable; labels move with the chosen axis.
    let dx = 12;
    let dy = -9;
    let anchor = 'start';
    if (model.variant === 'N') { dx = -3; dy = -14; anchor = 'middle'; }
    if (model.variant === 'S') { dx = -4; dy = 26; anchor = 'middle'; }
    if (model.variant === 'M') { dx = 14; dy = 20; }
    if (model.name === 'GazeHTA') { dx = -12; dy = -12; anchor = 'end'; }
    const detail = `${model.name} · ${model[state.axis].toFixed(1)} ${config.unit} · Avg. Dist. ${model.gf[1].toFixed(3)}`;
    return `<g class="chart-point ${model.variant ? 'ours' : ''}" tabindex="0" role="${model.variant ? 'button' : 'img'}" aria-label="${detail}" data-chart-model="${model.name}"><title>${detail}</title>${selected ? `<circle cx="${px}" cy="${py}" r="13" fill="#bafa7838" stroke="#c1f67d"/>` : ''}<circle cx="${px}" cy="${py}" r="${model.variant ? 5.5 : 4.5}" fill="${color}"/><text x="${px + dx}" y="${py + dy}" text-anchor="${anchor}">${label}</text></g>`;
  }).join('');
  document.querySelector('#efficiency-chart').innerHTML = `<svg viewBox="0 0 ${width} 332" role="group" aria-labelledby="chart-title chart-desc"><title id="chart-title">GazeFollow accuracy versus ${state.axis}</title><desc id="chart-desc">GazeFollow average distance on the vertical axis; ${config.label} on the horizontal axis. Lower is better on both axes. Tab through points for individual model values. Exact model metrics are available in the benchmark table and variant panel.</desc><text x="13" y="21" class="chart-axis-title">GazeFollow Avg. Dist. ↓</text>${vertical}${horizontal}<path d="${path}" fill="none" stroke="#c1f67d" stroke-width="2.6" pathLength="1" class="chart-trace"/>${points}<text x="${width/2}" y="325" class="chart-axis-title" text-anchor="middle">${config.label}</text></svg>`;
  document.querySelectorAll('[data-chart-model]').forEach(point => {
    const model = models.find(item => item.name === point.dataset.chartModel);
    if (!model.variant) return;
    const select = () => document.querySelector(`[data-variant="${model.variant}"]`).click();
    point.addEventListener('click', select);
    point.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        select();
        document.querySelector(`[data-chart-model="${model.name}"]`).focus();
      }
    });
  });
}

function renderVariant() {
  const model = models.find(item => item.variant === state.variant);
  document.querySelector('#variant-details').innerHTML = `<h3>EdgeGaze <span>${model.variant}</span></h3><dl><div><dt>Parameters</dt><dd>${model.params.toFixed(1)} <span>M</span></dd></div><div><dt>Engine latency</dt><dd>${model.latency.toFixed(1)} <span>ms</span></dd></div><div><dt>Compute</dt><dd>${model.flops.toFixed(1)} <span>GFLOPs</span></dd></div><div><dt>GazeFollow AUC</dt><dd>${model.gf[0].toFixed(3)}</dd></div></dl>`;
}

function renderTable() {
  const gf = state.dataset === 'gf';
  const headings = gf ? ['AUC ↑', 'Avg. Dist. ↓', 'Min. Dist. ↓', 'mAP ↑'] : ['AUC ↑', 'Dist. ↓', 'Out-of-frame AP ↑', 'mAP ↑'];
  const direction = gf ? [1, -1, -1, 1] : [1, -1, 1, 1];
  const best = headings.map((_, i) => (direction[i] === 1 ? Math.max : Math.min)(...models.map(model => model[state.dataset][i])));
  const rows = models.map(model => `<tr class="${model.variant ? 'ours-row' : ''} ${model.variant === state.variant ? 'selected-row' : ''}"><th scope="row">${model.variant ? `EdgeGaze <span>${model.variant}</span>` : model.name}</th><td>${model.tableParams.toFixed(1)}</td>${model[state.dataset].map((value, i) => `<td>${value === best[i] ? `<strong>${value.toFixed(3)}</strong>` : value.toFixed(3)}</td>`).join('')}</tr>`).join('');
  const datasetName = gf ? 'GazeFollow' : 'VideoAttentionTarget';
  document.querySelector('#benchmark-table').innerHTML = `<caption class="sr-only">Selected end-to-end methods on ${datasetName}, as reported in the manuscript.</caption><thead><tr><th scope="col">Method</th><th scope="col">Params (M)</th>${headings.map(heading => `<th scope="col">${heading}</th>`).join('')}</tr></thead><tbody>${rows}</tbody>`;
}

document.querySelectorAll('[data-axis]').forEach(button => button.addEventListener('click', () => {
  state.axis = button.dataset.axis;
  setPressed('[data-axis]', 'axis', state.axis);
  renderChart();
}));
document.querySelectorAll('[data-variant]').forEach(button => button.addEventListener('click', () => {
  state.variant = button.dataset.variant;
  setPressed('[data-variant]', 'variant', state.variant);
  renderVariant();
  renderChart();
  renderTable();
}));
document.querySelectorAll('[data-dataset]').forEach(button => button.addEventListener('click', () => {
  state.dataset = button.dataset.dataset;
  setPressed('[data-dataset]', 'dataset', state.dataset);
  renderTable();
}));

const dialog = document.querySelector('#figure-dialog');
const viewer = dialog.querySelector('.dialog-image-wrap');

function openFigure(content) {
  viewer.replaceChildren(content);
  dialog.showModal();
}

document.querySelectorAll('[data-lightbox]').forEach(trigger => trigger.addEventListener('click', event => {
  if (!dialog.showModal) return;
  event.preventDefault();
  const image = new Image();
  image.id = 'dialog-image';
  image.src = trigger.dataset.lightbox;
  image.alt = trigger.dataset.caption;
  openFigure(image);
}));
dialog.querySelector('.dialog-close').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => {
  if (event.target === dialog) dialog.close();
});

let copyTimer;
document.querySelector('#copy-citation').addEventListener('click', async () => {
  const status = document.querySelector('#copy-status');
  const citation = document.querySelector('#citation-text');
  clearTimeout(copyTimer);
  try {
    if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable');
    await navigator.clipboard.writeText(citation.textContent);
    status.textContent = 'Citation copied to clipboard.';
    copyTimer = setTimeout(() => { status.textContent = ''; }, 4000);
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = 'Citation selected. Press Ctrl+C (or ⌘C) to copy.';
  }
});

renderChart();
let chartWidth = document.querySelector('#efficiency-chart').clientWidth;
new ResizeObserver(([entry]) => {
  const width = Math.round(entry.contentRect.width);
  if (width !== chartWidth) {
    chartWidth = width;
    renderChart();
  }
}).observe(document.querySelector('#efficiency-chart'));

const navToggle = document.querySelector('.nav-toggle');
const closeNav = () => navToggle.setAttribute('aria-expanded', 'false');
navToggle.addEventListener('click', () => {
  navToggle.setAttribute('aria-expanded', String(navToggle.getAttribute('aria-expanded') !== 'true'));
});
document.addEventListener('click', event => {
  if (!navToggle.contains(event.target)) closeNav();
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && navToggle.getAttribute('aria-expanded') === 'true') {
    closeNav();
    navToggle.focus();
  }
});
document.querySelector('.site-header').addEventListener('focusout', event => {
  if (!event.currentTarget.contains(event.relatedTarget)) closeNav();
});

const navTargets = Array.from(document.querySelectorAll('#main-nav a'), link => ({
  link, section: document.querySelector(link.hash === '#video-demo' ? '.hero-interactive' : link.hash)
}));
let currentLink;
function highlightSection() {
  const atBottom = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  const threshold = Math.max(110, innerHeight * .25);
  const active = navTargets.findLast(({ section }) => atBottom || section.getBoundingClientRect().top <= threshold)?.link;
  if (active === currentLink) return;
  currentLink?.removeAttribute('aria-current');
  active?.setAttribute('aria-current', 'location');
  currentLink = active;
}
window.addEventListener('scroll', highlightSection, { passive: true });
window.addEventListener('resize', highlightSection);
highlightSection();
