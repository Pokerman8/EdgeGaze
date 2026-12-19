'use strict';

(() => {
  const field = document.querySelector('.gaze-field');
  const gallery = document.querySelector('#in-the-wild');
  const viewer = document.querySelector('#video-demo');
  const page = document.querySelector('.page-gaze');
  const background = page?.getContext('2d');
  if (!field || !viewer || !background || !window.ResizeObserver) return;

  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const phone = matchMedia('(max-width: 700px)');
  const sides = [...field.querySelectorAll('canvas')].map((canvas, index) => ({
    canvas, context: canvas.getContext('2d'), mirrored: index === 1,
    color: index ? '#75e7cf' : '#c1f67d', pointer: null, influence: 0
  }));
  if (sides.some(side => !side.context)) return;

  const circle = Math.PI * 2;
  const eye = new Path2D('M-30 0 Q0 -30 30 0 Q0 30 -30 0Z');
  const corners = new Path2D('M-25 -30H-39V-16 M25 -30H39V-16 M-25 30H-39V16 M25 30H39V16');
  const stops = [[.69, .43], [.76, .21], [.42, .39], [.38, .59], [.78, .36]];
  const mix = (from, to, fraction) => from + (to - from) * fraction;
  let viewerTop = 0;
  let fieldBottom = 0;
  let viewerHeight = 0;
  let viewerMargin = 0;
  let pageWidth = 0;
  let pageHeight = 0;
  let pointer = null;
  let pointerMoved = false;
  let scrollFrame = 0;
  let frame = 0;
  let lastPaint = 0;
  let clock = 0;
  let lastScroll = 0;

  function dot(context, centerX, centerY, radius, opacity) {
    context.globalAlpha = opacity;
    context.beginPath();
    context.arc(centerX, centerY, radius, 0, circle);
    context.fill();
  }

  function drawEye(context, originX, originY, targetX, targetY, scale, phase) {
    const angle = Math.atan2(targetY - originY, targetX - originX);
    const irisX = Math.cos(angle) * 8;
    const irisY = Math.sin(angle) * 4;
    const startX = originX + irisX * scale;
    const startY = originY + irisY * scale;
    context.lineWidth = 1;
    context.globalAlpha = .32;
    context.beginPath();
    context.moveTo(startX, startY);
    context.lineTo(targetX, targetY);
    context.stroke();
    const travel = phase / 3 % 1;
    dot(context, mix(startX, targetX, travel), mix(startY, targetY, travel),
      1.9, .85 * Math.sin(travel * Math.PI));

    context.save();
    context.translate(originX, originY);
    context.scale(scale, scale);
    context.lineWidth = 1.15 / scale;
    context.globalAlpha = .42;
    context.stroke(corners);
    const blink = Math.max(0, 1 - Math.abs(phase % 6 - 4) / .14);
    context.scale(1, 1 - .94 * blink);
    context.fillStyle = '#101412';
    context.globalAlpha = 1;
    context.fill(eye);
    context.fillStyle = context.strokeStyle;
    context.globalAlpha = .56;
    context.stroke(eye);
    context.beginPath();
    context.arc(irisX, irisY, 9, 0, circle);
    context.stroke();
    dot(context, irisX, irisY, 4, .85);
    context.restore();
  }

  function drawFocus(context, targetX, targetY, size, time) {
    const pulse = 1 + .13 * Math.sin(time * 2);
    const radius = 92 * size * pulse;
    const color = context.strokeStyle;
    const halo = context.createRadialGradient(targetX, targetY, 0, targetX, targetY, radius);
    halo.addColorStop(0, color + '38');
    halo.addColorStop(.48, color + '0d');
    halo.addColorStop(1, color + '00');
    context.globalAlpha = 1;
    context.fillStyle = halo;
    context.fillRect(targetX - radius, targetY - radius, radius * 2, radius * 2);
    context.fillStyle = color;
    context.lineWidth = 1;
    for (const ring of [1, 2, 3]) {
      context.globalAlpha = .56 / ring;
      context.beginPath();
      context.arc(targetX, targetY, (ring ** 1.55) * 10 * size * pulse, 0, circle);
      context.stroke();
    }
    dot(context, targetX, targetY, 4 * size, .93);
  }

  function fixation(side, time, delay) {
    const step = time / 3.7;
    const index = Math.floor(step) % stops.length;
    const next = stops[(index + 1) % stops.length];
    const progress = Math.max(0, Math.min(1, (step % 1 - delay) / .22));
    const blend = progress ** 2 * (3 - 2 * progress);
    let x = side.width * (mix(stops[index][0], next[0], blend) + .032 * Math.sin(time * 1.4));
    let y = side.height * (mix(stops[index][1], next[1], blend) + .036 * Math.cos(time * 1.1));
    if (side.pointer && !motion.matches) {
      x = mix(x, side.pointer.x, side.influence);
      y = mix(y, side.pointer.y, side.influence);
    }
    return { x, y };
  }

  function draw(side) {
    const { context, width, height, mirrored, color } = side;
    if (!width || !height) return;
    context.clearRect(0, 0, width, height);
    context.strokeStyle = context.fillStyle = color;
    const seconds = motion.matches ? 0 : clock;
    if (phone.matches) {
      const x = width * (.5 + .15 * Math.sin(seconds * .85));
      const y = height * (.5 + .18 * Math.sin(seconds * 1.3));
      drawEye(context, width * .17, height / 2, x, y, .51, seconds);
      drawEye(context, width * .83, height / 2, x, y, .51, seconds + 2.4);
      drawFocus(context, x, y, .52, seconds);
      return;
    }
    const time = seconds + (mirrored ? 5.2 : 0);
    const size = Math.min(1.1, width / 375);
    const sway = Math.sin(time * .65) * .035;
    const first = fixation(side, time, .53);
    const second = fixation(side, time, .77);
    drawEye(context, width * (.23 + sway), height * (mirrored ? .36 : .24) + 9 * Math.sin(time),
      first.x, first.y, size, time);
    drawEye(context, width * (.25 - sway), height * (mirrored ? .76 : .81) + 10 * Math.cos(time * .8),
      second.x, second.y, size * .74, time + 2.4);
    drawFocus(context, first.x, first.y, size, time);
    const separation = Math.hypot(first.x - second.x, first.y - second.y);
    if (separation > 6) drawFocus(context, second.x, second.y, size * Math.min(.72, separation / 75), time);
  }

  function drawRow(row, top, spacing, seconds, focus) {
    const compact = phone.matches;
    const besideVideo = row * spacing < viewerHeight;
    const margin = besideVideo ? viewerMargin : Math.max(compact ? 18 : 42, (pageWidth - 1280) / 2);
    const reach = Math.min(320, pageWidth * .28);
    const size = Math.min(.9, margin / 145 + .29);
    for (const [index, side] of sides.entries()) {
      const phase = row * 2.31 + index * 4.56;
      const time = seconds * (.77 + .16 * Math.cos(phase)) + phase;
      const reversed = margin < 64 || (row + index) % 2;
      const edge = margin * (.5 + (reversed ? .26 : .06) * Math.sin(time * .73));
      const inner = edge + reach * (.65 + .26 * Math.cos(time * .59));
      const start = top + spacing * (.23 + .18 * index + .12 * Math.sin(time));
      const end = top + spacing * (.68 + .12 * index + .13 * Math.cos(time * .92));
      const originX = reversed ? inner : edge;
      const originY = reversed ? end : start;
      let targetX = reversed ? edge : inner;
      let targetY = reversed ? start : end;
      if (focus) {
        const localX = side.mirrored ? pageWidth - focus.x : focus.x;
        if (localX <= pageWidth * .52) {
          targetX = mix(targetX, localX, focus.influence);
          targetY = mix(targetY, focus.y, focus.influence);
        }
      }
      background.save();
      if (side.mirrored) {
        background.translate(pageWidth, 0);
        background.scale(-1, 1);
      }
      background.strokeStyle = background.fillStyle = sides[(row + index) % 2].color;
      drawEye(background, originX, originY, targetX, targetY, size, time);
      drawFocus(background, targetX, targetY, size, time);
      background.restore();
    }
    if (!compact && !besideVideo) {
      const phase = row * 5.67 + seconds;
      const center = pageWidth * (.5 + .14 * Math.sin(row * 7.39));
      const direction = row % 2 ? 1 : -1;
      let targetX = center + direction * reach * (.49 + .28 * Math.sin(phase * .7));
      let targetY = top + spacing * (.55 + .24 * Math.cos(phase * .58));
      if (focus && Math.abs(focus.x - pageWidth / 2) <= pageWidth * .3) {
        targetX = mix(targetX, focus.x, focus.influence);
        targetY = mix(targetY, focus.y, focus.influence);
      }
      background.strokeStyle = background.fillStyle = sides[row % 2].color;
      drawEye(background, center - direction * reach * .18, top + spacing * .24,
        targetX, targetY, .67, phase);
      drawFocus(background, targetX, targetY, .8, phase);
    }
  }

  function paint() {
    lastScroll = window.scrollY;
    const start = viewerTop - lastScroll;
    if (start > 0) sides.forEach(draw);
    background.clearRect(0, 0, pageWidth, pageHeight);
    if (start >= pageHeight) return;
    const spacing = phone.matches ? 225 : 320;
    const first = Math.max(0, Math.floor(-start / spacing) - 1);
    const seconds = motion.matches ? 0 : clock;
    const focus = pointer && !motion.matches && pointer.y >= fieldBottom - lastScroll ? pointer : null;
    for (let row = first; start + row * spacing < pageHeight + 80; row++) {
      const top = start + row * spacing;
      const nearby = focus && Math.abs(Math.max(start, focus.y) - (top + spacing / 2)) <= spacing;
      drawRow(row, top, spacing, seconds, nearby ? focus : null);
    }
  }

  function animate(now) {
    frame = requestAnimationFrame(animate);
    if (!pointerMoved && lastScroll === window.scrollY && now - lastPaint < 1000 / 30 - 1) return;
    pointerMoved = false;
    const elapsed = Math.min(.1, (now - lastPaint) / 1000);
    clock += elapsed;
    lastPaint = now;
    if (pointer && now - pointer.time >= 1600) {
      pointer.influence *= Math.exp(-elapsed * 3);
      if (pointer.influence < .001) pointer = null;
    }
    for (const side of sides) {
      if (!side.pointer) continue;
      const active = now - side.pointer.time < 1600;
      side.influence = mix(side.influence, active ? 1 : 0, 1 - Math.exp(-elapsed * (active ? 7 : 3)));
    }
    paint();
  }

  function sync() {
    cancelAnimationFrame(frame);
    if (document.hidden || !pageWidth) return;
    paint();
    if (!motion.matches) {
      lastPaint = performance.now();
      frame = requestAnimationFrame(animate);
    }
  }

  function resize() {
    pageWidth = page.clientWidth;
    pageHeight = page.clientHeight;
    const bounds = viewer.getBoundingClientRect();
    viewerTop = gallery.getBoundingClientRect().top + window.scrollY;
    fieldBottom = field.getBoundingClientRect().bottom + window.scrollY;
    viewerHeight = bounds.bottom + window.scrollY - viewerTop;
    viewerMargin = bounds.left;
    const density = Math.min(window.devicePixelRatio, 1.5, Math.sqrt(2200000 / (pageWidth * pageHeight)));
    page.width = Math.round(pageWidth * density);
    page.height = Math.round(pageHeight * density);
    if (pageWidth && pageHeight) {
      background.setTransform(page.width / pageWidth, 0, 0, page.height / pageHeight, 0, 0);
    }
    pointer = null;
    const ratio = Math.min(window.devicePixelRatio, 1.5);
    for (const side of sides) {
      const { canvas, context } = side;
      side.width = canvas.clientWidth;
      side.height = canvas.clientHeight;
      canvas.width = Math.round(side.width * ratio);
      canvas.height = Math.round(side.height * ratio);
      context.setTransform(side.mirrored ? -ratio : ratio, 0, 0, ratio, side.mirrored ? canvas.width : 0, 0);
      side.pointer = null;
      side.influence = 0;
    }
    sync();
  }

  window.addEventListener('pointermove', event => {
    if (motion.matches || event.pointerType !== 'mouse') return;
    pointer = { x: event.clientX, y: event.clientY, time: performance.now(), influence: 1 };
    pointerMoved = true;
    if (phone.matches || window.scrollY >= viewerTop) return;
    if (event.target.closest('a, button, .authors, .affiliations')) return;
    for (const side of sides) {
      const bounds = side.canvas.getBoundingClientRect();
      const x = side.mirrored ? bounds.right - event.clientX : event.clientX - bounds.left;
      const y = event.clientY - bounds.top;
      if (x < 0 || y < 0 || x > bounds.width || y > bounds.height) continue;
      side.pointer = { x, y, time: performance.now() };
    }
  }, { passive: true });
  document.addEventListener('pointerleave', () => { pointer = null; });
  const observer = new ResizeObserver(resize);
  observer.observe(page);
  observer.observe(field);
  observer.observe(gallery);
  observer.observe(viewer);
  window.addEventListener('scroll', () => {
    if (!motion.matches || scrollFrame) return;
    scrollFrame = requestAnimationFrame(() => {
      scrollFrame = 0;
      paint();
    });
  }, { passive: true });
  document.addEventListener('visibilitychange', sync);
  motion.addEventListener('change', sync);
})();
