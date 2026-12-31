'use strict';

(() => {
  const gallery = document.querySelector('#in-the-wild');
  const groups = [
    { section: gallery.querySelector('#successful-cases'), failure: false, speeds: [44, -37] },
    { section: gallery.querySelector('#failure-cases'), failure: true, speeds: [36] }
  ];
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

  function showCase(index) {
    current = wrap(index, selection.length);
    const image = selection[current].cloneNode();
    const note = image.dataset.failure;
    const caption = document.createElement('figcaption');
    caption.setAttribute('aria-live', 'polite');
    const label = document.createElement('strong');
    label.textContent = note ? 'Failure case' : 'Successful case';
    caption.append(label, ' · ' + image.alt + ' · ' + (current + 1) + ' / ' + selection.length);
    if (note) {
      const description = document.createElement('p');
      description.textContent = note;
      caption.append(description);
    }
    const figure = document.createElement('figure');
    figure.style.setProperty('--image-width', image.getAttribute('width') + 'px');
    figure.append(image, caption);
    modal.classList.add('case-viewer');
    modal.classList.toggle('failure-view', Boolean(note));
    modal.classList.toggle('single-view', selection.length === 1);
    if (modal.open) modal.querySelector('.dialog-image-wrap').replaceChildren(figure);
    else openFigure(figure);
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
    modal.classList.remove('case-viewer', 'failure-view', 'single-view');
    sync();
  });

  function makeRow(group, speed, index) {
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

    const tileWidth = image => Math.round(size * image.getAttribute('width') / image.getAttribute('height'));

    function add(position, prepend) {
      const item = row.items[wrap(position, row.items.length)];
      const tile = document.createElement('button');
      tile.type = 'button';
      tile.tabIndex = row.fixed ? 0 : -1;
      tile.className = 'gallery-tile';
      const image = item.cloneNode();
      image.draggable = false;
      image.decoding = 'async';
      const positionInGroup = group.items.indexOf(item);
      image.alt += ' · ' + (positionInGroup + 1);
      const width = tileWidth(item);
      tile.style.width = width + 'px';
      tile.addEventListener('click', event => {
        if (moved && event.detail !== 0) return;
        selection = group.items;
        showCase(positionInGroup);
      });
      tile.append(image);
      if (prepend) track.prepend(tile);
      else track.append(tile);
      span += width + gap;
      return width + gap;
    }

    row.move = delta => {
      if (!size || !row.items.length) return;
      if (row.fixed) {
        if (!track.childElementCount) row.items.forEach((_, i) => add(i, false));
        return;
      }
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
      moved = false;
      row.tabStop = null;
      // Small filtered sets fit in one row. Show each image only once.
      row.fixed = items.reduce((total, item) => total + tileWidth(item) + gap, -gap) <= limit;
      lane.classList.toggle('is-still', row.fixed);
      track.style.transform = '';
      row.offset = row.fixed ? 0 : size * [.36, .92, .14][index];
      if (row.nearby) row.move(0);
    };
    lane.addEventListener('pointerenter', event => { row.hovered = event.pointerType === 'mouse'; });
    lane.addEventListener('pointerleave', event => {
      row.hovered = false;
      if (!lane.hasPointerCapture(event.pointerId)) row.dragging = false;
    });
    lane.addEventListener('pointerdown', event => {
      if (row.fixed || event.button !== 0 || !event.isPrimary) return;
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
      if (row.fixed || Math.abs(event.deltaX) <= Math.abs(event.deltaY)) return;
      event.preventDefault();
      row.move(Math.max(-limit, Math.min(limit, event.deltaX)));
    }, { passive: false });
    lane.addEventListener('keydown', event => {
      if (row.fixed || (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight')) return;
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
      if (row.fixed || !row.nearby || row.hovered || row.dragging || row.lane.matches(':has(:focus-visible)')) continue;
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
    for (const group of groups) {
      group.items = items.filter(image => image.hasAttribute('data-failure') === group.failure);
      group.section.hidden = !group.items.length;
      group.section.querySelector('.gallery-count').textContent = group.items.length;
      group.rows.forEach((row, i) => {
        row.reset(group.items.filter((_, index) => index % group.rows.length === i));
      });
    }
    gallery.querySelector('#gallery-summary').textContent =
      groups[0].items.length + ' successful cases and ' + groups[1].items.length + ' failure cases.';
    zoom.href = key === 'wild' ? 'assets/qualitative.png' : 'assets/cross-datasets.png';
    zoom.dataset.lightbox = zoom.href.replace(/\.png$/, '.webp');
    zoom.dataset.caption = key === 'wild' ? 'Sports model comparison' : 'Cross-dataset predictions';
    setPressed('[data-gallery]', 'gallery', key);
  }

  if (!cases.length) return;
  for (const group of groups) {
    group.rows = group.speeds.map((speed, i) => makeRow(group, speed, rows.length + i));
    group.section.querySelector('.gallery-wall').replaceChildren(...group.rows.map(row => row.lane));
    rows.push(...group.rows);
  }
  document.querySelectorAll('[data-gallery]').forEach(button => {
    button.addEventListener('click', () => filter(button.dataset.gallery));
  });
  motion.addEventListener('click', () => { playing = !playing; sync(); });
  reduced.addEventListener('change', () => { playing = !reduced.matches; sync(); });
  document.addEventListener('visibilitychange', sync);
  filter('all');
  const resize = new ResizeObserver(() => rows.forEach(row => row.reset(row.items)));
  groups.forEach(group => resize.observe(group.section.querySelector('.gallery-wall')));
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
