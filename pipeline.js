'use strict';

(() => {
  const player = document.querySelector('.pipeline-player');
  if (!player) return;

  const slot = player.parentElement;
  const dialog = document.querySelector('.pipeline-dialog');
  const viewport = player.querySelector('.pipeline-window');
  const diagram = player.querySelector('.pipeline-map');
  const predictions = diagram.querySelector('#pipe-predictions rect');
  const scanner = diagram.querySelector('.pipe-scan');
  const controls = player.querySelector('.pipeline-controls');
  const play = player.querySelector('#pipeline-play');
  const overview = player.querySelector('#pipeline-full');
  const expand = player.querySelector('#pipeline-expand');
  const navigation = player.querySelector('.pipeline-steps');
  const steps = [...navigation.querySelectorAll('button')];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const stages = [0, 3.6, 8, 12.78, 18];
  const duration = stages[steps.length];
  const framing = [
    [0, 160], [1.5, 350], [3, 520], [3.6, 546], [4.2, 712], [5.8, 897], [7.45, 1150],
    [8, 1150], [8.78, 565], [9.12, 758], [9.85, 158], [10.8, 690], [11.6, 790],
    [12.9, 1143], [14.2, 1130], [15.5, 1400], [duration, 1400]
  ];
  const pieces = [...diagram.querySelectorAll('[data-at]')].map(element => {
    const link = element.classList.contains('pipe-link');
    const length = link ? element.getTotalLength() : 0;
    let signal;
    if (link) {
      signal = document.createElementNS(diagram.namespaceURI, 'circle');
      signal.setAttribute('r', 5);
      signal.setAttribute('fill', getComputedStyle(element).stroke);
      signal.setAttribute('stroke', '#11221d');
      signal.setAttribute('stroke-width', '1.5');
      diagram.append(signal);
    }
    return {
      element, length, signal, start: Number(element.dataset.at),
      span: Number(element.dataset.duration || (link ? .3 : .44))
    };
  });

  const clamp = value => Math.max(0, Math.min(1, value));
  const smooth = value => value * value * (3 - 2 * value);
  const panels = [...diagram.querySelectorAll('.pipe-panel, .pipe-output, .pipe-priors, .pipe-targets')];
  let position = duration;
  let chapter = -1;
  let running = false;
  let started = false;
  let visible = false;
  let previousTime = 0;
  let animation = 0;
  let follow = true;
  let mapWidth = 0;
  let windowWidth = 0;

  function pan() {
    if (!follow || mapWidth <= windowWidth) return;
    if (position === duration) {
      viewport.scrollLeft = 0;
      return;
    }
    const next = framing.findIndex(([time]) => time > position);
    let center = framing[framing.length - 1][1];
    if (next > 0) {
      const [start, from] = framing[next - 1];
      const [end, to] = framing[next];
      center = from + (to - from) * smooth((position - start) / (end - start));
    }
    viewport.scrollLeft = center * mapWidth / diagram.viewBox.baseVal.width - windowWidth / 2 + (viewport.scrollWidth - mapWidth) / 2;
  }

  function render() {
    const active = stages.reduce((current, start, index) => position >= start ? index : current, 0);
    if (active !== chapter) {
      chapter = active;
      player.classList.toggle('pipeline-complete', active === steps.length);
      diagram.style.setProperty('--active-color', active % 2 ? '#f2a6ff' : '#bcff76');
      panels.forEach(panel => {
        const start = Number(panel.closest('[data-at]').dataset.at);
        panel.classList.toggle('pipe-active', start >= stages[active] && start < stages[active + 1]);
      });
      measure();
      steps.forEach((button, index) => {
        if (active === index) button.setAttribute('aria-current', 'step');
        else button.removeAttribute('aria-current');
      });
    }
    steps.forEach((button, index) => {
      const start = stages[index];
      const end = stages[index + 1];
      button.style.setProperty('--progress', clamp((position - start) / (end - start)));
    });
    for (const piece of pieces) {
      const amount = clamp((position - piece.start) / piece.span);
      if (amount === piece.amount) continue;
      piece.amount = amount;
      const { element, length, signal } = piece;
      const progress = smooth(amount);
      const moving = amount > 0 && amount < 1;
      if (length) {
        element.style.opacity = amount ? 1 : .09;
        element.style.strokeDasharray = moving ? `${length * progress} ${length}` : '';
        element.style.markerEnd = moving ? 'none' : '';
        signal.style.display = moving ? '' : 'none';
        if (moving) {
          const point = element.getPointAtLength(length * progress);
          signal.setAttribute('cx', point.x);
          signal.setAttribute('cy', point.y);
        }
      } else {
        element.style.opacity = .085 + .915 * progress;
        element.style.transform = moving ? `translateY(${(1 - progress) * 6}px)` : '';
      }
    }
    const reveal = smooth(clamp((position - 16.5) / 1.15));
    predictions.setAttribute('width', 268 * reveal);
    scanner.setAttribute('visibility', reveal > 0 && reveal < 1 ? 'visible' : 'hidden');
    scanner.setAttribute('transform', `translate(${268 * reveal}, 0)`);
    pan();
  }

  function tick(now) {
    position = Math.min(duration, position + Math.min(100, now - previousTime) / 1000);
    previousTime = now;
    render();
    if (position === duration) setPlayback(false);
    else animation = requestAnimationFrame(tick);
  }

  function sync() {
    cancelAnimationFrame(animation);
    if (!running || document.hidden || (!visible && !dialog.open)) return;
    previousTime = performance.now();
    animation = requestAnimationFrame(tick);
  }

  function setPlayback(enabled) {
    started = true;
    running = enabled;
    play.textContent = running ? 'Pause' : position === duration ? 'Replay' : 'Play';
    sync();
  }

  function seek(time, autoplay) {
    position = time;
    follow = true;
    render();
    setPlayback(autoplay);
  }

  function measure() {
    mapWidth = diagram.clientWidth;
    windowWidth = viewport.clientWidth;
    pan();
  }

  play.addEventListener('click', () => {
    if (position === duration) seek(0, true);
    else setPlayback(!running);
  });
  steps.forEach((button, index) => button.addEventListener('click', () => {
    if (reduced.matches) seek(stages[index + 1] - .01, false);
    else seek(stages[index], true);
  }));
  overview.addEventListener('click', () => seek(duration, false));
  for (const event of ['pointerdown', 'wheel', 'keydown']) {
    viewport.addEventListener(event, () => { follow = false; }, { passive: true });
  }

  function toggleDialog() {
    if (dialog.open) {
      dialog.close();
      return;
    }
    slot.style.height = slot.offsetHeight + 'px';
    dialog.append(player);
    dialog.showModal();
    expand.setAttribute('aria-label', 'Close expanded diagram');
    expand.title = 'Close expanded diagram';
    expand.querySelector('path').setAttribute('d', 'M5 5L19 19M19 5L5 19');
    measure();
    sync();
  }

  expand.addEventListener('click', toggleDialog);
  dialog.addEventListener('close', () => {
    slot.append(player);
    slot.style.height = '';
    expand.setAttribute('aria-label', 'Expand diagram');
    expand.title = 'Expand diagram';
    expand.querySelector('path').setAttribute('d', 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6');
    expand.focus({ preventScroll: true });
    measure();
    sync();
  });
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });

  controls.hidden = navigation.hidden = false;
  if (!dialog.showModal) expand.hidden = true;
  if (!reduced.matches) position = 0;
  render();
  const resize = new ResizeObserver(measure);
  resize.observe(viewport);
  resize.observe(diagram);
  new IntersectionObserver(([entry]) => {
    visible = entry.intersectionRatio >= .35;
    if (visible && !started && !reduced.matches) seek(0, true);
    else sync();
  }, { threshold: [0, .35] }).observe(slot);
  document.addEventListener('visibilitychange', sync);
  reduced.addEventListener('change', () => {
    if (reduced.matches) seek(duration, false);
  });
})();
