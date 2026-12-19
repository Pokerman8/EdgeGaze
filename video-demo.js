'use strict';

(() => {
  const section = document.querySelector('#video-demo');
  if (!section) return;

  const card = section.querySelector('#video-demo-card');
  const stage = section.querySelector('#video-demo-stage');
  const video = section.querySelector('#gaze-video');
  const canvas = section.querySelector('#gaze-video-overlay');
  const context = canvas.getContext('2d');
  const clipPicker = section.querySelector('#video-clip-picker');
  const personPicker = section.querySelector('#video-person-picker');
  const status = section.querySelector('#video-person-status');
  const message = section.querySelector('#video-load-message');
  const messageText = section.querySelector('#video-load-text');
  const retry = section.querySelector('#video-demo-retry');
  const fullscreen = section.querySelector('#video-fullscreen');
  const download = section.querySelector('#video-overlay-download');
  const startButton = section.querySelector('#video-start-playback');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const modeButtons = [...section.querySelectorAll('[data-video-mode]')];
  const manifestURL = new URL(section.dataset.manifest, document.baseURI);
  const assetBase = new URL('./', manifestURL);
  const state = {
    clips: [], clip: null, data: null, people: new Map(), selected: null,
    mode: 'all', tour: false, suspended: false, generation: 0, controller: null, frameCallback: null,
    animation: null, displayedTime: 0, ready: false, failed: false, size: null,
    playbackIntent: !reducedMotion.matches, playPending: false, playRequest: 0
  };

  // Playback is controlled here rather than by a native autoplay attribute so
  // reduced-motion preferences and a user's pause survive scene changes.
  video.muted = true;
  async function requestPlayback() {
    if (!state.ready || state.failed || state.suspended || !state.playbackIntent) return;
    const generation = state.generation;
    const request = ++state.playRequest;
    state.playPending = true;
    try {
      await video.play();
      if (generation !== state.generation || request !== state.playRequest) return;
      if (state.suspended || !state.playbackIntent) video.pause();
      else startButton.hidden = true;
    } catch (_error) {
      if (generation !== state.generation || request !== state.playRequest) return;
      state.playbackIntent = false;
      startButton.hidden = false;
    } finally {
      if (generation === state.generation && request === state.playRequest) state.playPending = false;
    }
  }


  startButton.addEventListener('click', () => {
    startButton.hidden = true;
    state.playbackIntent = true;
    requestPlayback();
  });
  reducedMotion.addEventListener?.('change', event => {
    if (event.matches) {
      state.playbackIntent = false;
      video.pause();
      if (state.ready) startButton.hidden = false;
    }
  });

  function assetURL(path) {
    const url = new URL(path, assetBase);
    if (url.origin !== assetBase.origin || !url.pathname.startsWith(assetBase.pathname)) {
      throw new Error('Invalid video asset path.');
    }
    return url.href;
  }

  async function fetchJSON(url, signal) {
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error(`Unable to load video assets (${response.status}).`);
    return response.json();
  }

  function setStatus(text) {
    // Avoid repeatedly announcing the same message on every decoded frame.
    if (status.textContent !== text) status.textContent = text;
  }

  function loading(text, failed = false) {
    message.hidden = false;
    messageText.textContent = text;
    retry.hidden = !failed;
    card.setAttribute('aria-busy', String(!failed));
  }

  function fail(text) {
    state.failed = true;
    state.ready = false;
    startButton.hidden = true;
    video.pause();
    stopFrames();
    clearCanvas();
    loading(text, true);
    setStatus('Video unavailable. Try again or choose another scene.');
    modeButtons.forEach(button => { button.disabled = true; });
    personPicker.querySelectorAll('button').forEach(button => { button.disabled = true; });
  }

  function validateData(data) {
    if (data.version !== 1 || !Number.isFinite(data.width) || data.width <= 0 ||
        !Number.isFinite(data.height) || data.height <= 0 ||
        !Number.isFinite(data.fps) || data.fps <= 0 ||
        !Array.isArray(data.people) || !data.people.length ||
        !Array.isArray(data.frames) || !data.frames.length) {
      throw new Error('Video predictions are unavailable.');
    }
    const ids = new Set();
    data.people.forEach(person => {
      if (!Number.isInteger(person.id) || ids.has(person.id)) throw new Error('Invalid person identity.');
      ids.add(person.id);
    });
    let previous = -1;
    for (const frame of data.frames) {
      if (!Number.isFinite(frame.t) || frame.t < 0 || frame.t <= previous || !Array.isArray(frame.people)) {
        throw new Error('Invalid video prediction timing.');
      }
      previous = frame.t;
      const frameIds = new Set();
      for (const person of frame.people) {
        if (!Number.isInteger(person.id) || frameIds.has(person.id) ||
            !Array.isArray(person.bbox) || person.bbox.length !== 4 ||
            !person.bbox.every(Number.isFinite) || person.bbox[2] <= person.bbox[0] ||
            person.bbox[3] <= person.bbox[1] || typeof person.in_frame !== 'boolean' ||
            (person.in_frame && (!Array.isArray(person.gaze) || person.gaze.length !== 2 || !person.gaze.every(Number.isFinite)))) {
          throw new Error('Invalid person predictions.');
        }
        frameIds.add(person.id);
      }
      if (frame.shared_attention !== undefined && !Array.isArray(frame.shared_attention)) {
        throw new Error('Invalid shared-attention regions.');
      }
      for (const group of frame.shared_attention || []) {
        if (!Array.isArray(group.center) || group.center.length !== 2 ||
            !group.center.every(value => Number.isFinite(value) && value >= 0 && value <= 1) ||
            !Number.isFinite(group.radius_px) || group.radius_px <= 0 ||
            !Number.isFinite(group.strength) || group.strength < 0 || group.strength > 1 ||
            !Array.isArray(group.people) || new Set(group.people).size < 2 ||
            !group.people.every(id => Number.isInteger(id) && ids.has(id))) {
          throw new Error('Invalid shared-attention region.');
        }
      }
    }
    return data;
  }

  function stopFrames() {
    if (state.frameCallback !== null && video.cancelVideoFrameCallback) {
      video.cancelVideoFrameCallback(state.frameCallback);
    }
    if (state.animation !== null) cancelAnimationFrame(state.animation);
    state.frameCallback = null;
    state.animation = null;
  }

  function startFrames() {
    stopFrames();
    const generation = state.generation;
    if ('requestVideoFrameCallback' in video) {
      const onFrame = (_now, metadata) => {
        if (generation !== state.generation || state.failed) return;
        state.displayedTime = metadata.mediaTime;
        draw(metadata.mediaTime);
        state.frameCallback = video.requestVideoFrameCallback(onFrame);
      };
      state.frameCallback = video.requestVideoFrameCallback(onFrame);
    } else {
      const onAnimation = () => {
        if (generation !== state.generation || state.failed) return;
        state.displayedTime = video.currentTime;
        draw(video.currentTime);
        if (!video.paused) state.animation = requestAnimationFrame(onAnimation);
      };
      state.animation = requestAnimationFrame(onAnimation);
    }
  }

  function resizeCanvas() {
    const width = stage.clientWidth;
    const height = stage.clientHeight;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    const sourceWidth = video.videoWidth || state.data?.width || 16;
    const sourceHeight = video.videoHeight || state.data?.height || 9;
    const scale = Math.min(width / sourceWidth, height / sourceHeight);
    const imageWidth = sourceWidth * scale;
    const imageHeight = sourceHeight * scale;
    state.size = { width, height, imageWidth, imageHeight, left: (width - imageWidth) / 2, top: (height - imageHeight) / 2 };
  }

  function clearCanvas() {
    context.save();
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.restore();
  }

  function frameAt(time) {
    const frames = state.data?.frames;
    if (!frames?.length) return null;
    let low = 0;
    let high = frames.length;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (frames[middle].t <= time + 0.0001) low = middle + 1;
      else high = middle;
    }
    const frame = frames[low - 1];
    // Never carry a stale person's prediction across missing frames or a cut.
    return frame && time - frame.t <= Math.max(1.5 / state.data.fps, 0.08) ? frame : null;
  }

  function paintPerson(prediction) {
    const identity = state.people.get(prediction.id);
    if (!identity) return;
    const { imageWidth: w, imageHeight: h, left, top } = state.size;
    const color = /^#[a-f\d]{6}$/i.test(identity.color) ? identity.color : '#c1f67d';
    const point = (x, y) => [left + Math.max(0, Math.min(1, x)) * w, top + Math.max(0, Math.min(1, y)) * h];
    const [x1, y1] = point(prediction.bbox[0], prediction.bbox[1]);
    const [x2, y2] = point(prediction.bbox[2], prediction.bbox[3]);
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const lineWidth = Math.max(1.8, Math.min(3, w / 430));
    context.lineCap = 'round';
    context.lineJoin = 'round';
    context.strokeStyle = color;
    context.lineWidth = lineWidth;
    context.shadowColor = '#000b';
    context.shadowBlur = 3;
    context.save();
    context.globalAlpha = .55;
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    context.restore();
    const corner = Math.min(x2 - x1, y2 - y1) * .26;
    context.beginPath();
    for (const [x, y, dx, dy] of [[x1, y1, 1, 1], [x2, y1, -1, 1], [x1, y2, 1, -1], [x2, y2, -1, -1]]) {
      context.moveTo(x + corner * dx, y);
      context.lineTo(x, y);
      context.lineTo(x, y + corner * dy);
    }
    context.lineWidth = lineWidth * 1.45;
    context.stroke();
    if (prediction.in_frame) {
      const [gx, gy] = point(...prediction.gaze);
      context.save();
      context.beginPath();
      context.moveTo(cx, cy);
      context.lineTo(gx, gy);
      context.lineWidth = lineWidth;
      context.stroke();
      context.shadowBlur = 12;
      context.shadowColor = color;
      context.beginPath();
      context.arc(gx, gy, lineWidth * 2.5, 0, Math.PI * 2);
      context.fillStyle = color;
      context.fill();
      context.lineWidth = 1.4;
      context.strokeStyle = '#fff';
      context.stroke();
      context.beginPath();
      const pulse = reducedMotion.matches ? 0 : .5 + .5 * Math.sin(state.displayedTime * 4);
      context.arc(gx, gy, lineWidth * (4.3 + 1.8 * pulse), 0, Math.PI * 2);
      context.globalAlpha = .68 - .35 * pulse;
      context.strokeStyle = color;
      context.stroke();
      context.restore();
    } else {
      const labelX = Math.max(left, Math.min(x1, left + w - 44));
      const labelY = y1 - 23 >= top ? y1 - 23 : Math.min(y2 + 2, top + h - 23);
      context.fillStyle = '#bf2438';
      context.fillRect(labelX, labelY, 44, 23);
      context.font = 'bold 14px system-ui, sans-serif';
      context.fillStyle = '#fff';
      context.textBaseline = 'middle';
      context.fillText('OUT', labelX + 6, labelY + 12);
    }
    context.shadowBlur = 0;
  }

  function paintSharedAttention(group, visible) {
    const participating = visible.filter(person => person.in_frame && group.people.includes(person.id));
    if (participating.length < 2 || group.strength <= 0) return;
    if (state.mode === 'person' && !participating.some(person => person.id === state.selected)) return;
    const { imageWidth: w, imageHeight: h, left, top } = state.size;
    const x = left + group.center[0] * w;
    const y = top + group.center[1] * h;
    const radius = Math.max(7, group.radius_px * w / state.data.width);
    const alpha = group.strength;
    const glow = context.createRadialGradient(x, y, 0, x, y, radius * 1.7);
    glow.addColorStop(0, `rgba(255, 229, 150, ${.24 * alpha})`);
    glow.addColorStop(.5, `rgba(255, 229, 150, ${.10 * alpha})`);
    glow.addColorStop(1, 'rgba(255, 229, 150, 0)');
    context.save();
    context.beginPath();
    context.rect(left, top, w, h);
    context.clip();
    context.fillStyle = glow;
    context.fillRect(x - radius * 1.7, y - radius * 1.7, radius * 3.4, radius * 3.4);
    context.strokeStyle = `rgba(255, 239, 187, ${.28 * alpha})`;
    context.lineWidth = 1;
    context.beginPath();
    context.arc(x, y, radius * .72, 0, Math.PI * 2);
    context.stroke();
    context.restore();
  }

  function draw(time = state.displayedTime) {
    resizeCanvas();
    clearCanvas();
    if (!state.ready || state.failed || video.seeking || !state.size) return;
    const frame = frameAt(time);
    const visible = (frame?.people || []).filter(person => state.people.has(person.id));
    personPicker.querySelectorAll('[data-person-id]').forEach(button => {
      button.classList.toggle('is-absent', !visible.some(person => person.id === Number(button.dataset.personId)));
    });
    if (state.mode === 'original') {
      setStatus('Original video · predictions hidden.');
      return;
    }
    if (state.mode === 'all') {
      (frame?.shared_attention || []).forEach(group => paintSharedAttention(group, visible));
      visible.forEach(paintPerson);
      setStatus(visible.length ? `Following all ${state.people.size} people.` : 'No reliable predictions at this moment.');
      return;
    }
    const prediction = visible.find(person => person.id === state.selected);
    const identity = state.people.get(state.selected);
    if (!identity) return;
    if (prediction) {
      if (prediction.in_frame) (frame?.shared_attention || []).forEach(group => paintSharedAttention(group, visible));
      paintPerson(prediction);
      setStatus(`${identity.label} · ${prediction.in_frame ? 'following gaze' : 'gaze outside the image'}.`);
    } else {
      setStatus(`${identity.label} · gaze temporarily unavailable. Your selection is kept.`);
    }
  }

  function updateSelection() {
    personPicker.querySelectorAll('[data-person-id]').forEach(button => {
      const active = state.mode === 'person' && Number(button.dataset.personId) === state.selected;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    modeButtons.forEach(button => {
      const active = state.mode === button.dataset.videoMode;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    draw();
  }

  function selectPerson(id) {
    if (!state.ready || !state.people.has(id)) return;
    video.loop = true;
    state.selected = id;
    state.mode = 'person';
    updateSelection();
  }

  function renderPeople() {
    personPicker.replaceChildren();
    for (const person of state.people.values()) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'video-person';
      button.dataset.personId = person.id;
      button.setAttribute('aria-label', `Follow ${person.label || `Person ${person.id}`}`);
      button.title = person.label || `Person ${person.id}`;
      button.setAttribute('aria-pressed', 'false');
      if (/^#[a-f\d]{6}$/i.test(person.color)) button.style.setProperty('--person-color', person.color);
      const portrait = document.createElement('span');
      portrait.className = 'video-person-portrait';
      portrait.setAttribute('aria-hidden', 'true');
      portrait.textContent = String(person.label || person.id).replace('Person ', '');
      if (person.portrait) {
        const image = document.createElement('img');
        image.src = assetURL(person.portrait);
        image.alt = '';
        image.addEventListener('error', () => image.remove(), { once: true });
        portrait.append(image);
      }
      button.append(portrait);
      button.addEventListener('click', () => selectPerson(person.id));
      personPicker.append(button);
    }
  }

  function changeScene(direction, automatic = false) {
    if (!state.clips.length) return;
    const index = state.clips.indexOf(state.clip);
    chooseScene(state.clips[(index + direction + state.clips.length) % state.clips.length], automatic);
  }

  function chooseScene(clip, automatic = false) {
    state.tour = automatic;
    video.loop = !automatic;
    if (state.clip !== clip || state.failed) loadClip(clip);
  }

  section.querySelectorAll('[data-reel]').forEach(button => {
    button.addEventListener('click', () => changeScene(Number(button.dataset.reel)));
  });

  async function loadClip(clip) {
    const generation = ++state.generation;
    state.controller?.abort();
    state.controller = new AbortController();
    const { signal } = state.controller;
    stopFrames();
    state.ready = false;
    state.playPending = false;
    startButton.hidden = true;
    video.pause();
    state.clip = clip;
    state.data = null;
    state.people.clear();
    state.failed = false;
    state.displayedTime = 0;
    state.selected = null;
    state.mode = 'all';
    video.removeAttribute('src');
    video.removeAttribute('poster');
    video.load();
    clearCanvas();
    personPicker.replaceChildren();
    modeButtons.forEach(button => { button.disabled = true; button.classList.remove('is-active'); button.setAttribute('aria-pressed', 'false'); });
    clipPicker.querySelectorAll('button').forEach(button => {
      const active = button.dataset.clipId === clip.id;
      if (active) clipPicker.scrollLeft = button.offsetLeft - clipPicker.firstElementChild.offsetLeft;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    section.querySelector('#video-clip-title').textContent = clip.title;
    section.querySelector('#video-scene-description').textContent = clip.description || '';
    download.hidden = true;
    loading('Loading this scene…');
    setStatus('Loading people…');
    try {
      if (clip.poster) video.poster = assetURL(clip.poster);
      // Start the MP4 and tracking data together, then reveal a synchronized frame.
      const source = assetURL(clip.video);
      const decoded = new Promise((resolve, reject) => {
        video.addEventListener('loadeddata', resolve, { once: true, signal });
        video.addEventListener('error', reject, { once: true, signal });
        signal.addEventListener('abort', reject, { once: true });
        video.preload = 'auto';
        video.src = source;
      });
      const [data] = await Promise.all([fetchJSON(assetURL(clip.data), signal).then(validateData), decoded]);
      if (generation !== state.generation || signal.aborted) return;
      state.data = data;
      state.people = new Map(data.people.slice(0, 5).map((person, index) => [person.id, { ...person, label: person.label || `Person ${index + 1}` }]));
      state.selected = state.people.keys().next().value;
      // CSS owns the fixed viewport. Source dimensions only affect the contain
      // transform in resizeCanvas, never the page geometry when a clip changes.
      renderPeople();
      video.addEventListener('error', () => {
        if (video.error) fail('This video could not be played. Try again or choose another scene.');
      }, { once: true, signal });
      state.ready = true;
      // A retained poster can conceal paused seeks in some browsers.
      video.removeAttribute('poster');
      state.displayedTime = video.currentTime;
      card.setAttribute('aria-busy', 'false');
      message.hidden = true;
      modeButtons.forEach(button => { button.disabled = false; });
      updateSelection();
      startFrames();
      if (state.playbackIntent) requestPlayback();
      else startButton.hidden = false;
      if (clip.overlay) {
        download.href = assetURL(clip.overlay);
        download.setAttribute('download', `${clip.id}-edgegaze.mp4`);
        download.hidden = false;
      }
    } catch {
      if (generation !== state.generation || signal.aborted) return;
      state.controller.abort();
      video.removeAttribute('src');
      video.load();
      fail(location.protocol === 'file:' ? 'Open this page through a web server to load the video demo.' : 'This scene could not be loaded. Try again or choose another scene.');
    }
  }

  // The reel clips overflow horizontally. Only request posters that can be seen.
  const posters = 'IntersectionObserver' in window ? new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting) continue;
      posters.unobserve(target);
      target.src = target.dataset.src;
      delete target.dataset.src;
    }
  }, { rootMargin: '160px 0px' }) : null;

  async function loadManifest() {
    loading('Loading video scenes…');
    try {
      const manifest = await fetchJSON(manifestURL);
      if (manifest.version !== 1 || !Array.isArray(manifest.videos) || !manifest.videos.length) throw new Error('No video scenes.');
      const ids = new Set();
      for (const clip of manifest.videos) {
        if (typeof clip.id !== 'string' || ids.has(clip.id) || typeof clip.title !== 'string' ||
            typeof clip.video !== 'string' || typeof clip.data !== 'string') throw new Error('Invalid video scene.');
        assetURL(clip.video);
        assetURL(clip.data);
        ids.add(clip.id);
      }
      state.clips = manifest.videos;
      document.dispatchEvent(new CustomEvent('demo-scenes', { detail: manifest.comparisons || [] }));
      clipPicker.replaceChildren();
      for (const clip of state.clips) {
        const button = document.createElement('button');
        button.type = 'button';
        button.dataset.clipId = clip.id;
        button.setAttribute('aria-label', clip.title);
        if (clip.poster) {
          const thumbnail = new Image();
          thumbnail.alt = '';
          thumbnail.decoding = 'async';
          thumbnail.fetchPriority = 'low';
          if (posters) {
            thumbnail.dataset.src = assetURL(clip.poster);
            posters.observe(thumbnail);
          } else thumbnail.src = assetURL(clip.poster);
          thumbnail.addEventListener('error', () => { button.textContent = clip.short_title || clip.title; });
          button.append(thumbnail);
        } else button.textContent = clip.short_title || clip.title;
        button.title = clip.title;
        button.setAttribute('aria-pressed', 'false');
        button.addEventListener('click', () => chooseScene(clip));
        clipPicker.append(button);
      }
      const start = () => {
        if (!state.clip) chooseScene(state.clips[0], state.clips.length > 5 && !reducedMotion.matches);
      };
      if ('IntersectionObserver' in window) {
        const nearby = new IntersectionObserver(([entry]) => {
          if (!entry.isIntersecting) return;
          nearby.disconnect();
          start();
        }, { rootMargin: '160px 0px' });
        nearby.observe(section);
      } else start();
    } catch (_error) {
      fail(location.protocol === 'file:' ? 'Open this page through a web server to load the video demo.' : 'Video scenes could not be loaded. Please try again.');
    }
  }

  modeButtons.forEach(button => button.addEventListener('click', () => {
    if (!state.ready) return;
    state.mode = button.dataset.videoMode;
    video.loop = !state.tour || state.mode !== 'all';
    updateSelection();
  }));
  retry.addEventListener('click', () => state.clip ? loadClip(state.clip) : loadManifest());
  video.addEventListener('seeking', () => { clearCanvas(); });
  video.addEventListener('seeked', () => { state.displayedTime = video.currentTime; draw(); });
  video.addEventListener('pause', () => {
    if (!state.suspended && state.ready && !state.failed && !state.playPending) state.playbackIntent = false;
    state.displayedTime = video.currentTime;
    draw();
  });
  video.addEventListener('ended', () => {
    if (state.tour && state.mode === 'all' && !reducedMotion.matches) {
      state.playbackIntent = true;
      changeScene(1, true);
    } else {
      state.displayedTime = video.currentTime;
      draw();
    }
  });
  video.addEventListener('play', () => {
    state.playbackIntent = true;
    startButton.hidden = true;
    if (state.ready && !state.failed) startFrames();
  });
  video.addEventListener('timeupdate', () => {
    if (!('requestVideoFrameCallback' in video)) {
      state.displayedTime = video.currentTime;
      draw();
    }
  });
  stage.addEventListener('click', event => {
    if (!state.ready || !state.size || event.target !== video) return;
    const bounds = stage.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    // Leave the native transport controls, including the seek bar, untouched.
    if (y > bounds.height - 52) return;
    const { left, top, imageWidth, imageHeight } = state.size;
    const nx = (x - left) / imageWidth;
    const ny = (y - top) / imageHeight;
    const hits = (frameAt(state.displayedTime)?.people || []).filter(person => {
      const [x1, y1, x2, y2] = person.bbox;
      return state.people.has(person.id) && nx >= x1 && nx <= x2 && ny >= y1 && ny <= y2;
    });
    hits.sort((a, b) => (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]) - (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]));
    if (hits.length) { event.preventDefault(); selectPerson(hits[0].id); }
  });
  if (card.requestFullscreen && document.fullscreenEnabled) {
    fullscreen.hidden = false;
    fullscreen.addEventListener('click', async () => {
      try {
        if (document.fullscreenElement === card) await document.exitFullscreen();
        else await card.requestFullscreen();
      } catch (_error) { setStatus('Fullscreen is unavailable in this browser.'); }
    });
    document.addEventListener('fullscreenchange', () => {
      const active = document.fullscreenElement === card;
      fullscreen.title = active ? 'Exit fullscreen' : 'Fullscreen';
      fullscreen.querySelector('path').setAttribute('d', active
        ? 'M9 3v6H3m18 0h-6V3M3 15h6v6m6 0v-6h6'
        : 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6');
      fullscreen.setAttribute('aria-label', active ? 'Exit video demo fullscreen' : 'Enter video demo fullscreen');
      draw();
    });
  }
  if ('ResizeObserver' in window) new ResizeObserver(() => draw()).observe(stage);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      state.suspended = !entry.isIntersecting;
      if (state.suspended) video.pause();
      else if (state.playbackIntent && video.paused) requestPlayback();
    }).observe(card);
  }
  window.addEventListener('resize', () => draw());
  loadManifest();
})();
