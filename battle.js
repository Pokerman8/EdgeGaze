'use strict';

(() => {
  const section = document.querySelector('#battle');
  const find = selector => section.querySelector(selector);
  const list = selector => [...section.querySelectorAll(selector)];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const player = find('.battle-player');
  const stage = find('.battle-stage');
  const source = find('#battle-source');
  const thumbnails = find('.battle-clips');
  const views = list('.battle-stage canvas');
  const play = find('#battle-play');
  const timeline = find('#battle-time');
  const divider = find('#battle-divider');
  const retry = find('#battle-retry');
  const manifest = new URL(document.querySelector('#video-demo').dataset.manifest, document.baseURI);
  const asset = path => new URL(path, manifest).href;
  const byName = name => benchmarkModels.find(model => model.name === name);
  const edge = byName('EdgeGaze-M');
  const rivals = {
    gazehta: byName('GazeHTA'),
    gazelle: byName('Gaze-LLE'),
    hgttr: byName('HGTTR')
  };
  let rival = 'gazehta';
  let hardware = 'latency';
  let clips = [];
  let scene = 0;
  let selected = 'all';
  let tracks, frames, request;
  let visible = false;
  let scrubbing = false;
  let playing = !reduced.matches;
  let automatic = playing;
  let currentFrame = 0;
  let frameCallback;

  function setAuto(enabled) {
    automatic = enabled;
    find('#battle-auto').setAttribute('aria-pressed', String(enabled));
  }

  function icon(button, active, label) {
    button.setAttribute('aria-label', (active ? 'Pause ' : 'Play ') + label);
    button.querySelector('path').setAttribute('d', active ? 'M5 4h5v16H5zM14 4h5v16h-5z' : 'M6 4v16l14-8z');
  }

  const moment = find('#battle-moment');
  const rate = find('#battle-rate');
  const marker = find('#battle-reference');
  const status = find('#battle-status');
  const smooth = find('#battle-smooth');
  const trails = find('#battle-trails');
  const colors = { edge: '#b7ff58', rival: '#ff9554', object: '#5be5ff' };
  const enabled = button => button.getAttribute('aria-pressed') === 'true';
  let collection = 'wild';
  let library = [];
  let filtered;
  let replayEnd = null;
  let momentStart = null;

  function filterSeries(series, fps) {
    const alpha = 1 - Math.exp(-1 / (fps * .085));
    let previous = [];
    return series.map(rows => {
      previous = rows.map(row => {
        const last = previous.find(item => item[0] === row[0]);
        return last ? row.map((value, index) => index < 5 ? value : last[index] + alpha * (value - last[index])) : row;
      });
      return previous;
    });
  }

  function setSpeed(value) {
    replayEnd = null;
    moment.classList.remove('is-replaying');
    source.playbackRate = value;
    rate.textContent = value + '×';
  }

  const zoom = find('#battle-zoom');
  const errors = find('.battle-errors');
  const edgeError = find('#edge-error');
  const rivalError = find('#rival-error');
  let samples = [];
  let lensPosition;

  function distance(row, target) {
    if (!row || !target) return null;
    return Math.hypot((row[5] - target[0]) * tracks.width, (row[6] - target[1]) * tracks.height);
  }

  function errorCurve(key, maximum) {
    let connected = false;
    return samples.map((sample, index) => {
      const value = sample[key];
      const command = connected ? 'L' : 'M';
      connected = value !== null;
      if (!connected) return '';
      const col = 1000 * index / Math.max(1, samples.length - 1);
      return command + col.toFixed(2) + ' ' + (57 - value / maximum * 54).toFixed(2);
    }).join('');
  }

  function chooseMoment() {
    momentStart = null;
    moment.disabled = true;
    errors.hidden = true;
    zoom.hidden = true;
    if (!frames) return;
    const annotated = collection === 'benchmark';
    const id = selected === 'all' ? tracks.people[0].id : Number(selected);
    samples = tracks.frames.map((frame, index) => {
      const first = frames.edgegaze[index].find(row => row[0] === id);
      const second = frames[rival][index].find(row => row[0] === id);
      const target = frame.people.find(person => person.id === id)?.gaze;
      const ours = distance(first, target);
      const other = distance(second, target);
      const gap = annotated
        ? (ours === null || other === null ? null : Math.abs(ours - other))
        : distance(first, second?.slice(5));
      return { ours, other, gap };
    });
    if (annotated && selected !== 'all' && enabled(marker)) {
      errors.hidden = false;
      const maximum = Math.max(1, ...samples.map(sample => Math.max(sample.ours ?? 0, sample.other ?? 0)));
      find('#edge-curve').setAttribute('d', errorCurve('ours', maximum));
      find('#rival-curve').setAttribute('d', errorCurve('other', maximum));
      zoom.hidden = player.dataset.layout === 'wipe';
      lensPosition = chooseCorner(id);
    }
    const size = Math.round(tracks.fps * .8);
    let best = -1;
    for (let index = 0; index <= samples.length - size; index++) {
      const window = samples.slice(index, index + size).map(sample => sample.gap).filter(value => value !== null);
      if (window.length < size * .9) continue;
      window.sort((first, second) => first - second);
      const median = window[Math.floor(window.length / 2)];
      if (median > best) {
        best = median;
        momentStart = index;
      }
    }
    moment.disabled = momentStart === null;
    moment.title = annotated ? 'Replay the largest sustained difference in target error' : 'Replay the largest sustained prediction separation';
  }

  function chooseCorner(id) {
    const corners = [[12, 12], [460, 12], [12, 236], [460, 236]];
    const scores = corners.map(([left, top]) => {
      const inside = (col, row) => col * 640 >= left - 20 && col * 640 <= left + 188 &&
        row * 360 >= top - 20 && row * 360 <= top + 132;
      let score = 0;
      tracks.frames.forEach((frame, index) => {
        const person = frame.people.find(item => item.id === id);
        if (!person) return;
        const box = person.bbox;
        if (inside((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)) score += 2;
        if (person.gaze && inside(...person.gaze)) score += 3;
        for (const method of ['edgegaze', rival]) {
          const row = frames[method][index].find(item => item[0] === id);
          if (row && inside(row[5], row[6])) score++;
        }
      });
      return score;
    });
    return corners[scores.indexOf(Math.min(...scores))];
  }

  function paintLens(context, target) {
    const [left, top] = lensPosition;
    const col = Math.max(0, Math.min(1112, target[0] * 1280 - 84));
    const row = Math.max(0, Math.min(608, target[1] * 720 - 56));
    context.save();
    context.beginPath();
    context.roundRect(left, top, 168, 112, 10);
    context.clip();
    context.drawImage(context.canvas, col, row, 168, 112, left, top, 168, 112);
    context.strokeStyle = 'white';
    context.lineWidth = 3;
    context.stroke();
    context.restore();
  }

  function path(context, startX, startY, endX, endY) {
    context.beginPath();
    context.moveTo(startX, startY);
    context.lineTo(endX, endY);
    context.stroke();
  }

  function corners(context, box, color) {
    const [left, top, right, bottom] = box;
    const reach = Math.min(12, (right - left) * 175, (bottom - top) * 100);
    context.strokeStyle = color;
    context.lineWidth = 2.4;
    for (const [col, dx] of [[left, 1], [right, -1]]) {
      for (const [row, dy] of [[top, 1], [bottom, -1]]) {
        context.beginPath();
        context.moveTo(col * 640 + dx * reach, row * 360);
        context.lineTo(col * 640, row * 360);
        context.lineTo(col * 640, row * 360 + dy * reach);
        context.stroke();
      }
    }
  }

  function trace(context, series, row, color, target, dashed) {
    const [id, left, top, right, bottom, gazeX, gazeY] = row;
    const endX = gazeX * 640;
    const endY = gazeY * 360;
    context.save();
    context.strokeStyle = context.fillStyle = color;
    context.lineWidth = 1.8;
    context.lineCap = 'round';
    if (enabled(trails) && selected !== 'all') {
      let last = row;
      const steps = Math.round(tracks.fps * .5);
      for (let age = 1; age <= Math.min(currentFrame, steps); age++) {
        const earlier = series[currentFrame - age].find(item => item[0] === id);
        if (!earlier) break;
        context.globalAlpha = .58 * (1 - age / steps);
        context.lineWidth = 3.6 * (1 - age / steps);
        path(context, last[5] * 640, last[6] * 360, earlier[5] * 640, earlier[6] * 360);
        last = earlier;
      }
    }
    context.globalAlpha = 1;
    context.lineWidth = 2.2;
    if (dashed) context.setLineDash([6, 4]);
    path(context, (left + right) * 320, (top + bottom) * 180, endX, endY);
    if (target && selected !== 'all') {
      context.setLineDash([2, 5]);
      context.lineWidth = 2.5;
      path(context, endX, endY, target[0] * 640, target[1] * 360);
    }
    context.setLineDash([]);
    context.shadowBlur = 12;
    context.shadowColor = color;
    context.beginPath();
    context.arc(endX, endY, dashed ? 8.5 : 5.5, 0, 2 * Math.PI);
    if (dashed) context.stroke();
    else {
      context.fill();
      context.lineWidth = 1.4;
      context.strokeStyle = '#101a16';
      context.stroke();
    }
    context.restore();
  }

  function paint(canvas, methods, roster, reference) {
    const context = canvas.getContext('2d');
    context.drawImage(source, 0, 0, canvas.width, canvas.height);
    context.save();
    context.scale(canvas.width / 640, canvas.height / 360);
    context.shadowBlur = 4;
    context.shadowColor = '#000e';
    if (reference.object && enabled(marker)) corners(context, reference.object, colors.object);
    const series = !smooth.hidden && enabled(smooth) ? filtered : frames;
    for (const person of roster) {
      const target = enabled(marker) ? person.gaze : null;
      const overlay = methods.length > 1;
      if (overlay) corners(context, person.bbox, '#ffffffdb');
      for (const name of methods) {
        const prediction = series[name][currentFrame].find(row => row[0] === person.id);
        if (!prediction) continue;
        const color = name === 'edgegaze' ? colors.edge : colors.rival;
        if (!overlay) corners(context, prediction.slice(1, 5), color);
        trace(context, series[name], prediction, color, target, overlay && name !== 'edgegaze');
      }
      if (target) {
        context.strokeStyle = '#0a1513d9';
        context.lineWidth = 4.5;
        context.beginPath();
        context.arc(target[0] * 640, target[1] * 360, 11, 0, Math.PI * 2);
        context.stroke();
        context.strokeStyle = '#fff';
        context.lineWidth = 2.6;
        context.stroke();
        context.beginPath();
        context.arc(target[0] * 640, target[1] * 360, 2, 0, Math.PI * 2);
        context.fillStyle = '#fff';
        context.fill();
        if (!zoom.hidden && (enabled(zoom) || replayEnd !== null)) paintLens(context, target);
      }
    }
    context.restore();
  }

  function draw(time = source.currentTime) {
    if (!frames || source.readyState < 2 || source.seeking) return;
    currentFrame = Math.min(frames.edgegaze.length - 1, Math.floor(time * tracks.fps + .001));
    if (replayEnd !== null && currentFrame >= replayEnd) setSpeed(1);
    timeline.value = currentFrame;
    if (!errors.hidden) {
      const { ours, other } = samples[currentFrame];
      const format = value => value === null ? '—' : Math.round(value) + ' px';
      edgeError.textContent = format(ours);
      rivalError.textContent = format(other);
      errors.style.setProperty('--cursor', 100 * currentFrame / Math.max(1, samples.length - 1) + '%');
      timeline.setAttribute('aria-valuetext', 'Frame ' + (currentFrame + 1) + ', ' + edge.name +
        ': ' + format(ours) + ', ' + rivals[rival].name + ': ' + format(other));
    } else timeline.removeAttribute('aria-valuetext');
    const reference = tracks.frames[currentFrame];
    const roster = reference.people.filter(item => selected === 'all' || String(item.id) === selected);
    const overlay = player.dataset.layout === 'overlay';
    paint(views[0], overlay ? ['edgegaze', rival] : ['edgegaze'], roster, reference);
    if (!overlay) paint(views[1], [rival], roster, reference);
    const messages = [];
    if (selected !== 'all') {
      for (const method of ['edgegaze', rival]) {
        if (!frames[method][currentFrame].some(row => String(row[0]) === selected)) {
          messages.push((method === 'edgegaze' ? edge : rivals[method]).name + ': no match');
        }
      }
      if (collection === 'benchmark' && enabled(marker) && !roster[0]?.gaze) messages.push('No visible GT');
    }
    const message = messages.join(' · ');
    if (message !== status.textContent) status.textContent = message;
  }

  function stopDrawing() {
    if (source.cancelVideoFrameCallback) source.cancelVideoFrameCallback(frameCallback);
    else cancelAnimationFrame(frameCallback);
    frameCallback = undefined;
  }

  function schedule() {
    if (source.paused || !visible) return;
    if (source.requestVideoFrameCallback) {
      frameCallback = source.requestVideoFrameCallback((now, info) => {
        draw(info.mediaTime);
        schedule();
      });
    } else {
      frameCallback = requestAnimationFrame(() => {
        if (Math.floor(source.currentTime * tracks.fps) !== currentFrame) draw();
        schedule();
      });
    }
  }

  async function syncPlayback() {
    if (visible && !document.hidden && clips.length && !request) {
      loadScene(scene);
      return;
    }
    if (!playing || !visible || scrubbing || document.hidden || play.disabled) {
      source.pause();
      return;
    }
    try {
      await source.play();
    } catch (error) {
      if (error.name !== 'AbortError') {
        playing = false;
        icon(play, false, 'comparison');
      }
    }
  }

  function focus(id, manual = true) {
    selected = id;
    setPressed('.battle-people button', 'person', id);
    if (manual) setAuto(false);
    if (replayEnd !== null) setSpeed(1);
    chooseMoment();
    draw();
  }

  // Keep the picker laid out while the gallery and demo load above it.
  const posterObserver = new IntersectionObserver(([entry], observer) => {
    if (!entry.isIntersecting) return;
    observer.disconnect();
    for (const image of thumbnails.querySelectorAll('img[data-src]')) {
      image.src = image.dataset.src;
      delete image.dataset.src;
    }
  }, { rootMargin: '300px 0px' });

  function choice(container, label, imagePath, action) {
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-label', label);
    button.title = label;
    if (imagePath) {
      const image = new Image();
      image.alt = '';
      image.decoding = 'async';
      image.fetchPriority = 'low';
      if (container === thumbnails) image.dataset.src = asset(imagePath);
      else image.src = asset(imagePath);
      button.append(image);
    } else button.textContent = label;
    button.addEventListener('click', action);
    container.append(button);
    return button;
  }

  function renderPeople() {
    const container = find('.battle-people');
    container.replaceChildren();
    if (tracks.people.length > 1) {
      const all = choice(container, 'All', null, () => focus('all'));
      all.dataset.person = 'all';
      all.hidden = player.dataset.layout === 'overlay';
    }
    const center = person => {
      const box = tracks.frames[0].people.find(item => item.id === person.id)?.bbox;
      return box ? (box[0] + box[2]) / 2 : 1;
    };
    const portraits = [...tracks.people].sort((first, second) => center(first) - center(second));
    portraits.forEach(person => {
      const id = String(person.id);
      const button = choice(container, person.label, person.portrait, () => focus(id));
      button.dataset.person = id;
    });
    const showGroup = collection === 'wild' && tracks.people.length > 1 && player.dataset.layout !== 'overlay';
    focus(showGroup ? 'all' : String(tracks.people[0].id), false);
  }

  async function loadScene(index) {
    scene = index;
    scrubbing = false;
    const clip = clips[index];
    player.dataset.kind = clip.kind;
    setPressed('.battle-clips button', 'scene', String(index));
    request?.abort();
    request = null;
    source.pause();
    setSpeed(1);
    moment.disabled = true;
    errors.hidden = zoom.hidden = true;
    smooth.hidden = collection === 'benchmark';
    marker.hidden = true;
    status.textContent = '';
    find('#scene-title').textContent = clip.title;
    const credit = find('#scene-source');
    credit.replaceChildren();
    if (clip.credit) {
      const attribution = document.createElement('a');
      attribution.href = clip.credit;
      attribution.target = '_blank';
      attribution.rel = 'noopener noreferrer';
      attribution.textContent = 'Mixkit ↗';
      credit.append(attribution);
    } else credit.textContent = clip.kind;
    stopDrawing();
    frames = null;
    play.disabled = timeline.disabled = true;
    timeline.value = 0;
    retry.hidden = true;
    stage.setAttribute('aria-busy', 'true');
    find('.battle-people').replaceChildren();
    // A selection or automatic advance can coincide with scrolling away.
    // Remember the scene and wait for syncPlayback to resume it in view.
    if (!visible || document.hidden) return;
    request = new AbortController();
    const { signal } = request;
    const load = async path => {
      const response = await fetch(asset(path), { signal });
      if (!response.ok) throw new Error(response.statusText);
      return response.json();
    };
    try {
      const decoded = new Promise((resolve, reject) => {
        source.addEventListener('loadeddata', resolve, { once: true, signal });
        source.addEventListener('error', reject, { once: true, signal });
        signal.addEventListener('abort', reject, { once: true });
        source.preload = 'auto';
        source.src = asset(clip.video);
      });
      const [data, predictions] = await Promise.all([load(clip.data), load(clip.comparison), decoded]);
      if (signal.aborted) return;
      if (data.width !== source.videoWidth || data.height !== source.videoHeight ||
          ['edgegaze', ...Object.keys(rivals)].some(key => predictions[key].length !== data.frames.length)) {
        throw new Error('Mismatched comparison assets');
      }
      tracks = data;
      frames = predictions;
      const annotated = collection === 'benchmark';
      filtered = annotated ? null : Object.fromEntries(Object.entries(frames).map(([name, series]) => [name, filterSeries(series, tracks.fps)]));
      marker.hidden = !annotated && !data.frames.some(frame => frame.object);
      marker.textContent = annotated ? 'Ground truth' : 'Object';
      marker.title = annotated ? 'White rings: visible annotated targets' : 'Blue corners: detected object, not gaze ground truth';
      marker.setAttribute('aria-pressed', 'true');
      timeline.max = data.frames.length - 1;
      for (const canvas of views) {
        canvas.width = data.width;
        canvas.height = data.height;
      }
      renderPeople();
      stage.setAttribute('aria-busy', 'false');
      play.disabled = timeline.disabled = false;
      syncPlayback();
    } catch {
      if (signal.aborted) return;
      stage.setAttribute('aria-busy', 'false');
      retry.hidden = false;
    }
  }

  function setCollection(value) {
    collection = value;
    setPressed('[data-collection]', 'collection', value);
    clips = library.filter(clip => (clip.kind === 'Mixkit') === (value === 'wild'));
    thumbnails.replaceChildren();
    clips.forEach((clip, index) => {
      const button = choice(thumbnails, clip.title, clip.poster, () => {
        setAuto(false);
        if (scene === index && request && retry.hidden) {
          if (frames) {
            setSpeed(1);
            source.currentTime = 0;
          }
          return;
        }
        loadScene(index);
      });
      button.dataset.scene = index;
    });
    posterObserver.observe(thumbnails);
    scene = 0;
    if (visible || request) loadScene(scene);
  }

  document.addEventListener('demo-scenes', event => {
    library = event.detail;
    if (!library.length) {
      section.hidden = true;
      return;
    }
    setCollection(collection);
  });
  list('[data-collection]').forEach(button => button.addEventListener('click', () => {
    if (!library.length || button.dataset.collection === collection) return;
    setCollection(button.dataset.collection);
  }));
  list('[data-layout-mode]').forEach(button => button.addEventListener('click', () => {
    const layout = button.dataset.layoutMode;
    setPressed('[data-layout-mode]', 'layoutMode', layout);
    player.dataset.layout = layout;
    stage.classList.toggle('is-overlay', layout === 'overlay');
    stage.classList.toggle('is-wipe', layout === 'wipe');
    divider.hidden = layout !== 'wipe';
    const all = find('[data-person="all"]');
    if (all) all.hidden = layout === 'overlay';
    views[0].setAttribute('aria-label', layout === 'overlay' ? 'Both predictions overlaid' : 'EdgeGaze-M predictions');
    if (frames) focus(layout === 'overlay' && selected === 'all' ? String(tracks.people[0].id) : selected, false);
  }));
  for (const button of [trails, smooth, marker, zoom]) {
    button.addEventListener('click', () => {
      button.setAttribute('aria-pressed', String(!enabled(button)));
      if (button === marker) chooseMoment();
      draw();
    });
  }
  rate.addEventListener('click', () => {
    setAuto(false);
    setSpeed(source.playbackRate === 1 ? .25 : source.playbackRate === .25 ? .5 : 1);
  });
  moment.addEventListener('click', () => {
    if (!frames || momentStart === null) return;
    setAuto(false);
    if (selected === 'all') focus(String(tracks.people[0].id));
    setSpeed(.25);
    moment.classList.add('is-replaying');
    replayEnd = momentStart + Math.round(.8 * tracks.fps);
    source.currentTime = (momentStart + .05) / tracks.fps;
    playing = true;
    syncPlayback();
  });
  new IntersectionObserver(([entry]) => {
    visible = entry.intersectionRatio >= .25;
    syncPlayback();
  }, { threshold: [0, .25] }).observe(stage);
  document.addEventListener('visibilitychange', syncPlayback);
  source.addEventListener('playing', () => {
    icon(play, true, 'comparison');
    stopDrawing();
    schedule();
  });
  source.addEventListener('pause', () => {
    stopDrawing();
    icon(play, false, 'comparison');
    draw();
  });
  source.addEventListener('seeked', () => draw());
  source.addEventListener('ended', () => {
    if (!playing) return;
    if (replayEnd !== null) setSpeed(1);
    if (!automatic) {
      source.currentTime = 0;
      syncPlayback();
      return;
    }
    const next = (scene + 1) % clips.length;
    const choices = Object.keys(rivals);
    if (!next) changeRival(choices[(choices.indexOf(rival) + 1) % choices.length]);
    loadScene(next);
  });
  retry.addEventListener('click', () => loadScene(scene));
  play.addEventListener('click', () => {
    playing = source.paused;
    syncPlayback();
  });
  timeline.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    timeline.setPointerCapture(event.pointerId);
    scrubbing = true;
    source.pause();
  });
  timeline.addEventListener('lostpointercapture', () => {
    scrubbing = false;
    syncPlayback();
  });
  timeline.addEventListener('input', () => {
    setAuto(false);
    if (replayEnd !== null) setSpeed(1);
    source.currentTime = (timeline.valueAsNumber + .1) / tracks.fps;
  });
  views.forEach(canvas => canvas.addEventListener('click', event => {
    if (!frames) return;
    const bounds = canvas.getBoundingClientRect();
    const scale = Math.min(bounds.width / canvas.width, bounds.height / canvas.height);
    const col = .5 + (event.offsetX - bounds.width / 2) / (canvas.width * scale);
    const row = .5 + (event.offsetY - bounds.height / 2) / (canvas.height * scale);
    const hit = tracks.frames[currentFrame].people.find(({ bbox }) =>
      col >= bbox[0] && col <= bbox[2] && row >= bbox[1] && row <= bbox[3]);
    if (hit) focus(String(hit.id));
  }));
  find('#battle-auto').addEventListener('click', () => setAuto(!automatic));
  divider.addEventListener('input', () => stage.style.setProperty('--wipe', divider.value + '%'));
  const expand = find('#battle-expand');
  expand.hidden = !document.fullscreenEnabled;
  expand.addEventListener('click', () => document.fullscreenElement ? document.exitFullscreen() : player.requestFullscreen());

  const panel = find('.race-panel');
  const lanes = find('.race-lanes');
  const grid = find('.cloud-grid');
  const speedPause = find('#speed-pause');
  const details = find('#speed-details');
  let reference = edge;
  let baseline = rivals[rival];
  let items = [];
  let running = !reduced.matches;
  let raceVisible = false;
  let rotation = 0;
  let animation;
  let lastTick = 0;

  function compareModels(ours, other) {
    for (const { model, buttons } of items) {
      const active = model === ours || model === other;
      for (const button of buttons) {
        button.classList.toggle('is-emphasized', active);
        button.setAttribute('aria-pressed', String(model === reference || model === baseline));
      }
    }
    const latency = other[hardware];
    const ratio = latency / ours[hardware];
    const savings = metric => ((1 - ours[metric] / other[metric]) * 100).toFixed(1) + '%';
    find('#speed-model').textContent = ours.name;
    find('#speed-model').style.color = ours.color;
    find('#speed-baseline').textContent = other.name;
    find('#speed-baseline').style.color = other.color;
    find('#speed-ratio').parentElement.hidden = !latency;
    find('#saved-time').parentElement.hidden = !latency;
    find('#no-timing').hidden = Boolean(latency);
    find('#speed-ratio').textContent = latency ? ratio.toFixed(ratio < 2 ? 2 : 1) + '×' : '—';
    find('#saved-time').textContent = latency ? savings(hardware) : '—';
    find('#saved-params').textContent = savings('params');
  }

  function makeChoice(model, className) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = className;
    button.style.setProperty('--tone', model.color);
    const preview = () => compareModels(model.variant ? model : reference, model.variant ? baseline : model);
    const restore = () => compareModels(reference, baseline);
    button.addEventListener('pointerenter', event => {
      if (event.pointerType === 'mouse') preview();
    });
    button.addEventListener('pointerleave', restore);
    button.addEventListener('focus', preview);
    button.addEventListener('blur', restore);
    button.addEventListener('click', () => {
      if (model.variant) reference = model;
      else baseline = model;
      restore();
    });
    return button;
  }

  function createSphere(model) {
    const count = Math.round(model.params * 2);
    return Array.from({ length: count }, (_, position) => {
      const vertical = 1 - 2 * (position + .5) / count;
      const radius = Math.sqrt(1 - vertical * vertical);
      const angle = position * 2.399963;
      return [radius * Math.cos(angle), vertical, radius * Math.sin(angle)];
    });
  }

  function drawSpheres() {
    const cosine = Math.cos(rotation);
    const sine = Math.sin(rotation);
    for (const { model, points, canvas, context, extent, size } of items) {
      if (!canvas.width || !extent) continue;
      const center = canvas.width / 2;
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.fillStyle = model.color;
      context.globalAlpha = .17;
      context.beginPath();
      context.arc(center, center, extent, 0, Math.PI * 2);
      context.strokeStyle = model.color;
      context.stroke();
      for (const [horizontal, vertical, depth] of points) {
        const front = (depth * cosine - horizontal * sine + 1) / 2;
        context.globalAlpha = .14 + .86 * front;
        context.beginPath();
        context.arc(center + extent * (horizontal * cosine + depth * sine), center + extent * vertical,
          size * (.43 + .57 * front), 0, Math.PI * 2);
        context.fill();
      }
    }
  }

  function resizeSpheres() {
    const ratio = Math.min(2, devicePixelRatio || 1);
    const side = Math.round(Math.min(...items.map(item => item.canvas.clientWidth)) * ratio);
    if (!side) return;
    const maxParams = Math.max(...items.map(item => item.model.params));
    for (const item of items) {
      item.canvas.width = item.canvas.height = side;
      item.extent = side * .45 * Math.sqrt(item.model.params / maxParams);
      item.size = Math.max(.8 * ratio, side * .009);
    }
    drawSpheres();
  }

  function tick(now) {
    if (now - lastTick >= 40) {
      rotation += Math.min(now - lastTick, 80) * .00028;
      lastTick = now;
      drawSpheres();
    }
    animation = requestAnimationFrame(tick);
  }

  function syncRace() {
    cancelAnimationFrame(animation);
    icon(speedPause, running, 'animation');
    panel.classList.toggle('is-running', running && raceVisible);
    if (running && raceVisible) animation = requestAnimationFrame(tick);
  }

  function replay() {
    if (reduced.matches) return;
    panel.classList.remove('race-in');
    void panel.offsetWidth;
    panel.classList.add('race-in');
  }

  function buildRace() {
    panel.classList.remove('race-in');
    const ranked = [...benchmarkModels].sort((first, second) =>
      (first[hardware] ?? Infinity) - (second[hardware] ?? Infinity) || first.latency - second.latency);
    const fastest = ranked[0][hardware];
    lanes.replaceChildren();
    grid.replaceChildren();
    items = ranked.map((model, index) => {
      const latency = model[hardware];
      const lane = makeChoice(model, 'race-lane');
      const sphere = makeChoice(model, 'model-sphere');
      lane.style.setProperty('--row', index + 2);
      sphere.style.setProperty('--row', index + 2);
      sphere.setAttribute('aria-label', model.name + ', ' + model.params.toFixed(1) + 'M parameters');
      const fps = latency ? Math.round(1000 / latency) : null;
      lane.innerHTML = '<span class="lane-info"><b></b><span></span></span><span class="lane-track"><span class="lane-progress"></span></span><strong></strong>';
      lane.querySelector('b').textContent = model.name;
      lane.querySelector('.lane-info span').textContent = latency ? latency.toFixed(1) + ' ms' : 'Not measured';
      lane.querySelector('strong').textContent = latency ? fps + ' FPS' : '—';
      lane.style.setProperty('--distance', (latency ? fastest / latency * 100 : 0) + '%');
      lane.classList.toggle('unmeasured', !latency);
      sphere.innerHTML = '<canvas aria-hidden="true"></canvas><span></span><strong></strong>';
      sphere.querySelector('span').textContent = model.name;
      sphere.querySelector('strong').textContent = model.params.toFixed(1) + 'M';
      const canvas = sphere.querySelector('canvas');
      lanes.append(lane);
      grid.append(sphere);
      return { model, buttons: [lane, sphere], canvas, context: canvas.getContext('2d'), points: createSphere(model) };
    });
    compareModels(reference, baseline);
    resizeSpheres();
    if (running && raceVisible) replay();
  }

  function updateHud() {
    const other = rivals[rival];
    const ratio = other[hardware] / edge[hardware];
    find('#battle-title span').textContent = ratio
      ? ratio.toFixed(ratio < 2 ? 2 : 1) + '× inference speedup.'
      : (100 - 100 * edge.params / other.params).toFixed(1) + '% fewer parameters.';
    find('#battle-info').textContent = hardware === 'latency' ? 'RTX 2080 Ti' : 'Jetson AGX Orin';
    const cost = model => model.params.toFixed(1) + 'M params · ' +
      (model[hardware] ? model[hardware].toFixed(1) + ' ms' : 'Not measured');
    stage.dataset.edge = edge.name + '  ·  ' + cost(edge);
    stage.dataset.baseline = other.name + '  ·  ' + cost(other);
    find('#edge-cost').textContent = cost(edge);
    find('#rival-cost').textContent = cost(other);
  }

  function changeRival(key) {
    rival = key;
    baseline = rivals[key];
    reference = edge;
    setPressed('[data-rival]', 'rival', key);
    views[1].setAttribute('aria-label', baseline.name + ' predictions');
    find('#rival-name').textContent = baseline.name;
    if (replayEnd !== null) setSpeed(1);
    chooseMoment();
    updateHud();
    compareModels(reference, baseline);
    draw();
  }

  list('[data-rival]').forEach(button => button.addEventListener('click', () => {
    setAuto(false);
    changeRival(button.dataset.rival);
  }));
  list('[data-device]').forEach(button => button.addEventListener('click', () => {
    hardware = button.dataset.device;
    setPressed('[data-device]', 'device', hardware);
    updateHud();
    buildRace();
  }));
  speedPause.addEventListener('click', () => {
    running = !running;
    syncRace();
  });
  find('#speed-replay').hidden = reduced.matches;
  find('#speed-replay').addEventListener('click', () => {
    running = true;
    syncRace();
    replay();
  });
  find('#speed-info').addEventListener('click', () => details.showModal());
  find('#battle-info').addEventListener('click', () => details.showModal());
  details.querySelector('button').addEventListener('click', () => details.close());
  new IntersectionObserver(([entry]) => {
    raceVisible = entry.isIntersecting;
    if (raceVisible && running && !panel.classList.contains('race-in')) replay();
    syncRace();
  }).observe(panel);
  new ResizeObserver(resizeSpheres).observe(panel);
  reduced.addEventListener('change', () => {
    find('#speed-replay').hidden = reduced.matches;
    if (!reduced.matches) return;
    setAuto(false);
    playing = running = false;
    syncPlayback();
    syncRace();
  });
  setAuto(automatic);
  buildRace();
  changeRival(rival);
})();
