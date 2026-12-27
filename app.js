'use strict';

// Accuracy: ICLR 2027/tables/main_results.tex.
// Baseline costs and latency: ICLR 2027/tables/efficiency.tex (Tonini has 53.8M measured params).
// EdgeGaze parameters and GFLOPs: deployed models with math SDPA (docs/deployment.md).
const models = [
  { name: 'HGTTR', params: 43.0, latency: 5.5, orin: 12.8, color: '#6ddcf6', flops: 201.6, tableParams: 43.0, gf: [.917, .133, .069, .547], vat: [.893, .137, .821, .514] },
  { name: 'Tonini et al.', params: 53.8, latency: 5.4, orin: 11.1, color: '#84aaff', flops: 163.2, tableParams: 54.0, gf: [.922, .072, .033, .573], vat: [.923, .102, .944, .607] },
  { name: 'GazeHTA', params: 862.4, latency: 43.0, orin: 111.7, color: '#ffad73', flops: 1902.5, tableParams: 862.4, gf: [.929, .063, .025, .626], vat: [.957, .064, 1, .772] },
  { name: 'EdgeGaze N', variant: 'N', params: 8.5, latency: 3.1, orin: 5.2, color: '#67f4b6', flops: 26.7, tableParams: 8.5, gf: [.955, .065, .033, .721], vat: [.966, .075, .999, .804] },
  { name: 'EdgeGaze S', variant: 'S', params: 16.2, latency: 4.0, orin: 7.5, color: '#9de88c', flops: 48.3, tableParams: 16.2, gf: [.959, .059, .029, .771], vat: [.978, .055, .999, .822] },
  { name: 'EdgeGaze M', variant: 'M', params: 26.6, latency: 4.9, orin: 9.8, color: '#c0ff77', flops: 81.8, tableParams: 26.6, gf: [.960, .056, .027, .798], vat: [.977, .056, 1, .824] }
];
const averageHeads = 599 / 100;
const benchmarkModels = [
  ...models.map(model => model.variant ? { ...model, name: 'EdgeGaze-' + model.variant } : model),
  { name: 'Sharingan', params: 127.2, latency: 8.9, orin: 22.5, flops: 86.2 + 11.6 * averageHeads, color: '#fa9eca', gf: [.944, .113], vat: [null, .107] },
  { name: 'Gaze-LLE', params: 328.3, latency: 21.5, flops: 671.1 + 5.4 * averageHeads, color: '#b89dff', gf: [.958, .099], vat: [.937, .103] },
  { name: 'GazeMoE', params: 328.8, latency: 22.6, flops: 671.2 + 9.4 * averageHeads, color: '#e2aeff', gf: [.959, .101], vat: [.939, .097] },
  { name: 'ViTGaze', params: 43.3, latency: 44.1, flops: 50.2 + 93.5 * averageHeads, color: '#f1d476', gf: [.949, .105], vat: [.938, .102] },
  { name: 'PAGE', params: 1718.5, latency: 107.2, flops: 1779.3 + 458.7 * averageHeads, color: '#ff8387', gf: [.966, .080], vat: [.972, .064] }
];
function setPressed(selector, attribute, value) {
  document.querySelectorAll(selector).forEach(button => {
    const active = button.dataset[attribute] === value;
    button.classList.toggle('is-active', active);
    button.setAttribute('aria-pressed', String(active));
  });
}

function renderTable(dataset) {
  const gf = dataset === 'gf';
  const headings = gf ? ['AUC ↑', 'Avg. Dist. ↓', 'Min. Dist. ↓', 'mAP ↑'] : ['AUC ↑', 'Dist. ↓', 'Out-of-frame AP ↑', 'mAP ↑'];
  const direction = gf ? [1, -1, -1, 1] : [1, -1, 1, 1];
  const best = headings.map((_, i) => (direction[i] === 1 ? Math.max : Math.min)(...models.map(model => model[dataset][i])));
  const rows = models.map(model => `<tr class="${model.variant ? 'ours-row' : ''} ${model.variant === 'M' ? 'selected-row' : ''}"><th scope="row">${model.variant ? `EdgeGaze <span>${model.variant}</span>` : model.name}</th><td>${model.tableParams.toFixed(1)}</td>${model[dataset].map((value, i) => `<td>${value === best[i] ? `<strong>${value.toFixed(3)}</strong>` : value.toFixed(3)}</td>`).join('')}</tr>`).join('');
  const datasetName = gf ? 'GazeFollow' : 'VideoAttentionTarget';
  document.querySelector('#benchmark-table').innerHTML = `<caption class="sr-only">Selected end-to-end methods on ${datasetName}.</caption><thead><tr><th scope="col">Method</th><th scope="col">Params (M)</th>${headings.map(heading => `<th scope="col">${heading}</th>`).join('')}</tr></thead><tbody>${rows}</tbody>`;
}

document.querySelectorAll('[data-dataset]').forEach(button => button.addEventListener('click', () => {
  const dataset = button.dataset.dataset;
  setPressed('[data-dataset]', 'dataset', dataset);
  renderTable(dataset);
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
  image.addEventListener('error', () => { image.src = trigger.href; }, { once: true });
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
  link, section: document.querySelector(link.hash)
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
