'use strict';

(() => {
  const root = document.querySelector('#frontier');
  const plot = root.querySelector('.frontier-plot');
  const svg = plot.querySelector('svg');
  const tip = plot.querySelector('.frontier-tip');
  const help = root.querySelector('dialog');
  const axes = {
    latency: { domain: [2.5, 145], ticks: [3, 5, 10, 20, 50, 100], label: 'Engine latency (ms)' },
    params: { domain: [6, 2300], ticks: [10, 30, 100, 300, 1000, 2000], label: 'Parameters (M)' },
    flops: { domain: [7, 6400], ticks: [10, 30, 100, 300, 1000, 3000], label: 'Compute (GFLOPs)' }
  };
  const controls = { bench: 'gf', score: 'auc', cost: 'latency' };
  const sorted = [...benchmarkModels].sort((first, second) => second.params - first.params);
  const clamp = (value, min, max) => Math.max(min, Math.min(value, max));
  let ours = sorted.find(model => model.variant === 'M');
  let baseline = sorted.find(model => model.name === 'GazeHTA');
  let pinned = null;
  let inView = false;
  let firstVisit = true;
  let points = [];
  let width, height;

  function element(tag, attributes, parent = svg, label) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (label !== undefined) node.textContent = label;
    parent.append(node);
    return node;
  }

  const definitions = element('defs', {});
  const axesLayer = element('g', { 'aria-hidden': true });
  const frontier = element('path', { class: 'front-line', pathLength: 1 });
  const link = element('line', { class: 'compare-link' });
  const bubbles = element('g', {});
  const captions = element('g', { 'aria-hidden': true });
  const nodes = sorted.map((model, index) => {
    const name = model.name;
    const gradient = element('radialGradient', { id: 'orb-' + index, cx: '.35', cy: '.28', r: '.78' }, definitions);
    for (const [offset, opacity] of [[0, .72], [.35, .34], [.8, .15], [1, .44]]) {
      element('stop', { offset, 'stop-color': model.color, 'stop-opacity': opacity }, gradient);
    }
    const variant = model.variant ? ' edge' : '';
    const group = element('g', { class: 'bubble' + variant, tabindex: 0, role: 'button', 'data-model': name }, bubbles);
    const caption = element('g', { class: 'bubble-caption' + variant, 'data-label': name }, captions);
    for (const target of [group, caption]) {
      target.style.setProperty('--tone', model.color);
      target.style.setProperty('--delay', (model.variant ? .45 + 'NSM'.indexOf(model.variant) * .1 : index * .045) + 's');
      target.addEventListener('pointerenter', event => {
        if (event.pointerType === 'mouse') comparePoint(model);
      });
      target.addEventListener('pointerleave', event => {
        if (event.pointerType === 'mouse') comparePoint(pinned);
      });
      target.addEventListener('click', () => select(model));
    }
    group.addEventListener('focus', () => comparePoint(model));
    group.addEventListener('blur', () => comparePoint(pinned));
    group.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        select(model);
      }
    });
    const hit = element('circle', { fill: 'transparent' }, group);
    const orb = element('circle', { class: 'orb', fill: 'url(#orb-' + index + ')' }, group);
    const beacon = element('circle', { class: 'beacon' }, group);
    element('circle', { class: 'center', r: 2.2 }, group);
    const leader = element('line', {}, caption);
    const labelHit = element('rect', { fill: 'transparent' }, caption);
    const text = element('text', {}, caption, name);
    return { model, group, hit, orb, beacon, caption, leader, labelHit, text };
  });

  function select(model) {
    if (model.variant) ours = model;
    else baseline = model;
    pinned = pinned === model ? null : model;
    comparePoint(pinned);
  }

  function comparePoint(model) {
    const first = points.find(point => point.model === (model?.variant ? model : ours));
    const second = points.find(point => point.model === (model?.variant ? baseline : model));
    const show = Boolean(model && first && second);
    plot.classList.toggle('comparing', show);
    tip.hidden = !show;
    link.style.display = show ? '' : 'none';
    for (const point of points) {
      const active = show && (point === first || point === second);
      point.group.classList.toggle('chosen', active);
      point.caption.classList.toggle('chosen', active);
      point.group.setAttribute('aria-pressed', String(pinned === point.model));
    }
    if (!show) return;
    link.setAttribute('x1', first.left);
    link.setAttribute('y1', first.top);
    link.setAttribute('x2', second.left);
    link.setAttribute('y2', second.top);
    const pair = [first.model, second.model];
    const numeric = (label, format) => '<span>' + label + '</span>' +
      pair.map(item => '<span>' + format(item) + '</span>').join('');
    tip.innerHTML = '<span></span>' + pair.map(item => '<b style="--tone:' + item.color + '">' + item.name + '</b>').join('') +
      numeric('AUC ↑', item => item[controls.bench][0]?.toFixed(3) ?? '—') +
      numeric(controls.bench === 'gf' ? 'Avg. L2 ↓' : 'L2 ↓', item => item[controls.bench][1].toFixed(3)) +
      numeric('Latency', item => item.latency.toFixed(1) + ' ms') +
      numeric('Params', item => item.params.toFixed(1) + 'M') +
      numeric('GFLOPs', item => item.flops.toFixed(1));
    const anchor = model.variant ? first : second;
    const gap = anchor.radius + 14;
    const tipWidth = tip.offsetWidth;
    const tipHeight = tip.offsetHeight;
    const candidates = [
      [anchor.left + gap, anchor.top - tipHeight / 2],
      [anchor.left - gap - tipWidth, anchor.top - tipHeight / 2],
      [anchor.left - tipWidth / 2, anchor.top + gap],
      [anchor.left - tipWidth / 2, anchor.top - gap - tipHeight]
    ].map(([left, top]) => ({ left: clamp(left, 0, width - tipWidth), top: clamp(top, 0, height - tipHeight) }));
    const cost = box => pair.reduce((total, item) => {
      const point = item === first.model ? first : second;
      const distance = distanceToBox(point, box.left, box.top, tipWidth, tipHeight);
      return total + Math.max(0, point.radius + 10 - distance) * (point === anchor ? 5 : 1);
    }, 0);
    const best = candidates.sort((first, second) => cost(first) - cost(second))[0];
    tip.style.left = best.left + 'px';
    tip.style.top = best.top + 'px';
  }

  function distanceToBox(point, left, top, boxWidth, boxHeight) {
    return Math.hypot(point.left - clamp(point.left, left, left + boxWidth),
      point.top - clamp(point.top, top, top + boxHeight));
  }

  function placeLabels(bounds, efficient) {
    const placed = [];
    for (const point of [...points].reverse()) {
      const { text, leader, caption, labelHit, radius } = point;
      const half = Math.ceil(text.getComputedTextLength() / 2) + 4;
      let best = { penalty: Infinity };
      for (let ring = 0; ring < 6; ring++) {
        for (const [horizontal, vertical] of [[1, -1], [-1, -1], [1, 1], [-1, 1], [0, -1], [0, 1], [1, 0], [-1, 0]]) {
          const gap = radius + 6 + ring * 13;
          const left = clamp(point.left + horizontal * (gap * .78 + half), bounds.left + half, width - half);
          const top = clamp(point.top + vertical * (gap * .78 + 10), bounds.top + 10, bounds.bottom - 10);
          let penalty = Math.hypot(left - point.left, top - point.top);
          for (const other of placed) {
            if (Math.abs(other.left - left) < half + other.half && Math.abs(other.top - top) < 22) penalty += 2000;
          }
          for (const other of points) {
            const distance = distanceToBox(other, left - half, top - 10, half * 2, 20);
            penalty += Math.max(0, other.radius + 4 - distance) * 15;
            if (other !== point && Math.hypot(other.left - point.left, other.top - point.top) < other.radius + radius + 8) {
              if (Math.abs(other.left - left) < half && Math.abs(other.top - top) < Math.abs(point.top - top)) penalty += 80;
            }
          }
          for (let index = 1; index < efficient.length; index++) {
            const start = efficient[index - 1];
            const end = efficient[index];
            if (left + half < start.left || left - half > end.left) continue;
            const lineAt = coord => start.top + (end.top - start.top) *
              clamp((coord - start.left) / (end.left - start.left), 0, 1);
            if (lineAt(left + half) <= top + 11 && lineAt(left - half) >= top - 11) penalty += 120;
          }
          if (penalty < best.penalty) best = { left, top, half, penalty };
        }
      }
      placed.push(best);
      caption.style.transform = 'translate(' + best.left + 'px,' + best.top + 'px)';
      const dx = point.left - best.left;
      const dy = point.top - best.top;
      const length = Math.hypot(dx, dy);
      const start = Math.min(half / Math.abs(dx), 10 / Math.abs(dy), 1);
      const end = 1 - radius / Math.max(length, 1);
      leader.style.display = start < end && length > radius + 16 ? '' : 'none';
      leader.setAttribute('x1', dx * start);
      leader.setAttribute('y1', dy * start);
      leader.setAttribute('x2', dx * end);
      leader.setAttribute('y2', dy * end);
      labelHit.setAttribute('x', -half);
      labelHit.setAttribute('y', -11);
      labelHit.setAttribute('width', 2 * half);
      labelHit.setAttribute('height', 22);
    }
  }

  function trace() {
    frontier.classList.remove('tracing');
    frontier.getBoundingClientRect();
    frontier.classList.add('tracing');
  }

  function render() {
    if (!plot.clientWidth) return;
    width = plot.clientWidth;
    height = plot.clientHeight;
    svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
    const narrow = width < 600;
    const axis = axes[controls.cost];
    const distance = controls.score === 'dist';
    const gazeFollow = controls.bench === 'gf';
    const metric = distance ? (gazeFollow ? 'Avg. L2 ↓' : 'L2 ↓') : 'AUC ↑';
    const [minimum, maximum] = distance ? [.04, .15] : gazeFollow ? [.91, .975] : [.88, .99];
    const maxRadius = Math.min(width * .051, height * .139);
    const bounds = { left: narrow ? 41 : 52, right: width - 12, top: 40, bottom: height - 60 };
    const position = value => bounds.left + Math.log(value / axis.domain[0]) / Math.log(axis.domain[1] / axis.domain[0]) * (bounds.right - bounds.left);
    const level = value => bounds.top + (distance ? value - minimum : maximum - value) /
      (maximum - minimum) * (bounds.bottom - bounds.top);
    axesLayer.replaceChildren();
    let previous = -100;
    for (const tick of axis.ticks) {
      const left = position(tick);
      if (left - previous < (controls.cost === 'latency' ? 31 : 46)) continue;
      previous = left;
      element('line', { class: 'guide', x1: left, x2: left, y1: bounds.top, y2: bounds.bottom }, axesLayer);
      element('text', { x: left, y: bounds.bottom + 22, 'text-anchor': 'middle' }, axesLayer, tick);
    }
    const step = distance || !gazeFollow ? 2 : 1;
    for (let value = Math.round(minimum * 100); value <= maximum * 100; value += step) {
      const top = level(value / 100);
      element('line', { class: 'guide', x1: bounds.left, x2: bounds.right, y1: top, y2: top }, axesLayer);
      element('text', { x: bounds.left - 9, y: top + 5, 'text-anchor': 'end' }, axesLayer, (value / 100).toFixed(2));
    }
    element('text', { x: 0, y: 19, class: 'axis-name' }, axesLayer, metric);
    element('text', { x: 98, y: 19, class: 'better' }, axesLayer, '↖ Better');
    element('text', { x: width / 2, y: height - 5, class: 'axis-name', 'text-anchor': 'middle' }, axesLayer,
      axis.label + ' · log scale');

    points = nodes.filter(point => {
      point.score = point.model[controls.bench][distance ? 1 : 0];
      const present = Number.isFinite(point.score);
      point.group.style.display = point.caption.style.display = present ? '' : 'none';
      return present;
    });
    for (const point of points) {
      const { model, group, hit, orb, beacon, text } = point;
      point.cost = model[controls.cost];
      point.left = position(point.cost);
      point.top = level(point.score);
      point.radius = maxRadius * Math.sqrt(model.params / sorted[0].params);
      group.style.transform = 'translate(' + point.left + 'px,' + point.top + 'px)';
      group.setAttribute('aria-label', model.name + ', ' + metric + ' ' + point.score.toFixed(3) + ', ' +
        point.cost.toFixed(1) + ' ' + axis.label + ', ' + model.params + 'M parameters');
      hit.setAttribute('r', Math.max(point.radius, 12));
      orb.setAttribute('r', point.radius);
      beacon.setAttribute('r', point.radius + 6);
      text.textContent = model.variant && width < 920 ? model.variant : model.name;
    }
    const efficient = points.filter(point => !points.some(other =>
      other.cost <= point.cost && (distance ? other.score <= point.score : other.score >= point.score) &&
      (other.cost < point.cost || other.score !== point.score)
    )).sort((first, second) => first.cost - second.cost);
    frontier.setAttribute('d', efficient.map((point, index) => (index ? 'L' : 'M') + point.left + ',' + point.top).join(' '));
    for (const point of points) point.group.dataset.frontier = String(efficient.includes(point));
    if (!points.some(point => point.model === baseline)) baseline = sorted.find(model => model.name === 'GazeHTA');
    pinned = null;
    comparePoint(null);
    placeLabels(bounds, efficient);
    if (inView) trace();
  }

  for (const key of Object.keys(controls)) {
    const selector = '[data-' + key + ']';
    root.querySelectorAll(selector).forEach(button => button.addEventListener('click', () => {
      controls[key] = button.dataset[key];
      setPressed(selector, key, controls[key]);
      root.querySelector('[data-score="dist"]').textContent = controls.bench === 'gf' ? 'Avg. L2 ↓' : 'L2 ↓';
      render();
    }));
  }
  function clearSelection() {
    pinned = null;
    comparePoint(null);
  }
  svg.addEventListener('click', event => {
    if (!event.target.closest('.bubble, .bubble-caption')) clearSelection();
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') clearSelection();
  });
  root.querySelector('#frontier-info').addEventListener('click', () => help.showModal());
  help.querySelector('button').addEventListener('click', () => help.close());
  new ResizeObserver(() => {
    if (plot.clientWidth !== width || plot.clientHeight !== height) render();
  }).observe(plot);
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    for (const point of nodes) point.beacon.classList.toggle('pulsing', inView && Boolean(point.model.variant));
    if (!inView) return;
    if (firstVisit) {
      firstVisit = false;
      plot.classList.add('entering');
      setTimeout(() => plot.classList.remove('entering'), 1600);
    }
    trace();
  }, { threshold: .12 }).observe(plot);
  render();
})();
