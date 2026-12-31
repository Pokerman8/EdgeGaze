'use strict';

(() => {
  const gallery = document.querySelector('.gallery-wall');
  const cases = [...document.querySelector('#gallery-cases').content.querySelectorAll('img')];
  const motion = document.querySelector('#gallery-motion');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const zoom = document.querySelector('#gallery-zoom');
  const modal = document.querySelector('#figure-dialog');
  const wrap = (number, length) => ((number % length) + length) % length;
  const rows = [];
  let selection = [];
  let current = -1;
  let playing = !reduced.matches;
  let visible = false;
  let animation;
  let lastTime;

  // Keep the two outcomes paired on narrow screens and in the enlarged view.
  const scenes = document.querySelector('.result-scenes');
  const examples = [...document.querySelectorAll('.result-grid figure')];
  function chooseScene(scene) {
    setPressed('.result-scenes [data-scene]', 'scene', scene);
    for (const example of examples) {
      example.classList.toggle('other-scene', example.dataset.sceneId !== scene);
    }
  }
  scenes.querySelectorAll('button').forEach(button => {
    button.addEventListener('click', () => chooseScene(button.dataset.scene));
  });
  chooseScene(scenes.querySelector('.is-active').dataset.scene);
  scenes.hidden = false;

  function inspectResult(example) {
    const pair = examples.filter(item => item.dataset.sceneId === example.dataset.sceneId);
    const scene = scenes.querySelector(`[data-scene="${example.dataset.sceneId}"]`);
    const image = new Image();
    const detail = document.createElement('div');
    detail.className = 'result-detail';
    const caption = document.createElement('p');
    caption.setAttribute('aria-live', 'polite');
    const source = document.createElement('small');
    const switches = document.createElement('div');
    switches.className = 'segmented';
    switches.setAttribute('role', 'group');
    switches.setAttribute('aria-label', 'Compare predictions in this scene');
    detail.append(switches, caption);

    function display(item) {
      const original = item.querySelector('img');
      image.src = original.src;
      image.alt = original.alt;
      const error = item.querySelector('figcaption span').textContent;
      source.textContent = [scene.dataset.source, scene.textContent, 'Frame ' + item.dataset.frame, error].join(' · ');
      caption.replaceChildren(source, original.alt);
      setPressed('.result-detail button', 'outcome', item.closest('section').id);
    }
    for (const item of pair) {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.outcome = item.closest('section').id;
      button.textContent = button.dataset.outcome === 'successful-cases' ? 'Success' : 'Failure';
      button.addEventListener('click', () => display(item));
      switches.append(button);
    }
    modal.addEventListener('keydown', changeOutcome);
    function changeOutcome(event) {
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      event.preventDefault();
      const next = switches.querySelector('[aria-pressed="false"]');
      next.click();
      next.focus();
    }
    const content = document.createDocumentFragment();
    content.append(image, detail);
    modal.classList.add('result-viewer');
    openFigure(content);
    display(example);
    modal.addEventListener('close', () => {
      modal.removeEventListener('keydown', changeOutcome);
      modal.classList.remove('result-viewer');
    }, { once: true });
  }
  for (const example of examples) {
    example.querySelector('a').addEventListener('click', event => {
      if (!modal.showModal || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      inspectResult(example);
    });
  }

  function showCase(index) {
    current = wrap(index, selection.length);
    const image = selection[current].cloneNode();
    image.alt += ` · ${current + 1} / ${selection.length}`;
    modal.classList.add('case-viewer');
    if (modal.open) modal.querySelector('.dialog-image-wrap').replaceChildren(image);
    else openFigure(image);
    sync();
  }

  document.querySelector('#case-prev').addEventListener('click', () => showCase(current - 1));
  document.querySelector('#case-next').addEventListener('click', () => showCase(current + 1));
  modal.addEventListener('keydown', event => {
    if (current < 0) return;
    if (event.key === 'ArrowLeft') showCase(current - 1);
    if (event.key === 'ArrowRight') showCase(current + 1);
  });
  modal.addEventListener('close', () => {
    current = -1;
    modal.classList.remove('case-viewer');
    sync();
  });

  function makeRow(speed, index) {
    const lane = document.createElement('div');
    lane.className = 'gallery-row';
    const track = document.createElement('div');
    track.className = 'gallery-track';
    lane.append(track);
    const row = { lane, speed, nearby: false, offset: 0, hovered: false, dragging: false, items: [] };
    let startX = 0;
    let previousX = 0;
    let moved = false;
    let first = 0;
    let span = 0;
    let size = 0;
    let gap = 0;
    let limit = 0;

    function setTabStop() {
      if (lane.contains(document.activeElement)) return;
      let left = -row.offset;
      for (const tile of track.children) {
        if (left >= 0) {
          if (row.tabStop !== tile) {
            if (row.tabStop) row.tabStop.tabIndex = -1;
            row.tabStop = tile;
            tile.tabIndex = 0;
          }
          break;
        }
        left += parseFloat(tile.style.width) + gap;
      }
    }

    function add(position, prepend) {
      const item = row.items[wrap(position, row.items.length)];
      const tile = document.createElement('button');
      tile.type = 'button';
      tile.tabIndex = -1;
      tile.className = 'gallery-tile';
      const image = item.cloneNode();
      image.draggable = false;
      image.decoding = 'async';
      image.alt += ` · ${selection.indexOf(item) + 1}`;
      const width = Math.round(size * Number(image.getAttribute('width')) / Number(image.getAttribute('height')));
      tile.style.width = width + 'px';
      tile.addEventListener('click', event => {
        if (!moved || event.detail === 0) showCase(selection.indexOf(item));
      });
      tile.append(image);
      if (prepend) track.prepend(tile);
      else track.append(tile);
      span += width + gap;
      return width + gap;
    }

    row.move = delta => {
      if (!size || !row.items.length) return;
      row.offset += delta;
      while (row.offset < size) row.offset += add(--first, true);
      while (span - row.offset < limit + size) add(first + track.childElementCount, false);
      while (row.offset > size * 4) {
        const tile = track.firstElementChild;
        const width = parseFloat(tile.style.width) + gap;
        if (row.offset - width < size) break;
        tile.remove();
        first++;
        span -= width;
        row.offset -= width;
      }
      while (span - row.offset > limit + size * 4) {
        const tile = track.lastElementChild;
        const width = parseFloat(tile.style.width) + gap;
        if (span - row.offset - width < limit + size) break;
        tile.remove();
        span -= width;
      }
      track.style.transform = `translate3d(${-row.offset}px,0,0)`;
      setTabStop();
    };

    row.reset = items => {
      row.items = items;
      track.replaceChildren();
      size = lane.clientHeight;
      limit = lane.clientWidth;
      gap = parseFloat(getComputedStyle(track).columnGap);
      span = first = 0;
      row.offset = size * [.36, .92, .14][index];
      if (row.nearby) row.move(0);
    };
    lane.addEventListener('pointerenter', event => { row.hovered = event.pointerType === 'mouse'; });
    lane.addEventListener('pointerleave', event => {
      row.hovered = false;
      if (!lane.hasPointerCapture(event.pointerId)) row.dragging = false;
    });
    lane.addEventListener('pointerdown', event => {
      if (event.button !== 0 || !event.isPrimary) return;
      if (event.pointerType === 'mouse') event.preventDefault();
      startX = previousX = event.clientX;
      row.dragging = true;
      moved = false;
    });
    lane.addEventListener('pointermove', event => {
      if (!row.dragging || !event.isPrimary) return;
      if (!moved && Math.abs(event.clientX - startX) < 5) return;
      if (!moved) lane.setPointerCapture(event.pointerId);
      moved = true;
      row.move(previousX - event.clientX);
      previousX = event.clientX;
    });
    const release = () => { row.dragging = false; };
    lane.addEventListener('pointerup', release);
    lane.addEventListener('pointercancel', release);
    lane.addEventListener('lostpointercapture', release);
    lane.addEventListener('wheel', event => {
      if (Math.abs(event.deltaX) <= Math.abs(event.deltaY)) return;
      event.preventDefault();
      row.move(Math.max(-limit, Math.min(limit, event.deltaX)));
    }, { passive: false });
    lane.addEventListener('keydown', event => {
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      event.preventDefault();
      const tile = event.key === 'ArrowLeft' ? event.target.previousElementSibling : event.target.nextElementSibling;
      if (!tile) return;
      moved = false;
      event.target.tabIndex = -1;
      tile.tabIndex = 0;
      row.tabStop = tile;
      tile.focus({ preventScroll: true });
    });
    lane.addEventListener('focusin', event => {
      if (!event.target.matches(':focus-visible')) return;
      const rect = event.target.getBoundingClientRect();
      if (rect.left < 0 || rect.right > limit) row.move(rect.left + rect.width / 2 - limit / 2);
    });
    return row;
  }

  function tick(now) {
    const seconds = Math.min(.08, (now - lastTime) / 1000);
    lastTime = now;
    for (const row of rows) {
      if (!row.nearby || row.hovered || row.dragging || row.lane.matches(':has(:focus-visible)')) continue;
      row.move(seconds * row.speed);
    }
    animation = requestAnimationFrame(tick);
  }

  function sync() {
    cancelAnimationFrame(animation);
    motion.title = playing ? 'Pause gallery' : 'Play gallery';
    motion.setAttribute('aria-label', motion.title);
    motion.querySelector('path').setAttribute('d', playing ? 'M6 4h4v16H6zm8 0h4v16h-4z' : 'M6 3v18l15-9Z');
    if (!visible || !playing || document.hidden || modal.open) return;
    lastTime = performance.now();
    animation = requestAnimationFrame(tick);
  }

  function filter(key) {
    const items = cases.filter(image => key === 'all' ||
      (key === 'wild' ? image.hasAttribute('data-sport') : image.dataset.set === key));
    const groups = rows.map((row, index) => items.filter((_, itemIndex) => itemIndex % rows.length === index));
    selection = groups.flat();
    rows.forEach((row, index) => row.reset(groups[index]));
    zoom.href = key === 'wild' ? 'assets/qualitative.png' : 'assets/cross-datasets.png';
    zoom.dataset.lightbox = zoom.href.replace(/\.png$/, '.webp');
    zoom.dataset.caption = key === 'wild' ? 'Sports model comparison' : 'Cross-dataset predictions';
    setPressed('[data-gallery]', 'gallery', key);
  }

  if (!cases.length) return;
  rows.push(...[44, -37, 49].map(makeRow));
  gallery.replaceChildren(...rows.map(row => row.lane));
  document.querySelectorAll('[data-gallery]').forEach(button => {
    button.addEventListener('click', () => filter(button.dataset.gallery));
  });
  motion.addEventListener('click', () => { playing = !playing; sync(); });
  reduced.addEventListener('change', () => { playing = !reduced.matches; sync(); });
  document.addEventListener('visibilitychange', sync);
  filter('all');
  new ResizeObserver(() => rows.forEach(row => row.reset(row.items))).observe(gallery);
  // Fill each strip just before it scrolls into view, including in reduced motion.
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const row = rows.find(item => item.lane === entry.target);
      row.nearby = entry.isIntersecting;
      if (row.nearby) row.move(0);
    }
    visible = rows.some(row => row.nearby);
    sync();
  }, { rootMargin: '72px 0px' });
  rows.forEach(row => observer.observe(row.lane));
  sync();
})();
