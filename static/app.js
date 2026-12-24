const $ = id => document.getElementById(id);
const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

const GENRES = ['Action', 'Platformer', 'Puzzle', 'Shooter', 'RPG', 'Strategy', 'Horror', 'Racing', 'Simulation', 'Roguelike'];
const STYLES = ['2D pixel art', '2D flat/vector', 'Side-scroller', 'Top-down', '3D low-poly', '3D first-person', 'Voxel', 'Text/ASCII'];

let session = null, sessionTimer = null, picked = {genre: null, style: null};
let activeExportSlot = null, activeExportTarget = 'demo';

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  let data;
  try { data = await response.json(); }
  catch { throw new Error(`The server hit a problem (HTTP ${response.status}). Try again in a moment.`); }
  if (!response.ok) throw new Error(data.error || 'Request failed');
  return data;
}
function track(kind, extra = {}) {
  fetch('/api/event', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({kind, session_id: session ? session.id : null, ...extra})}).catch(() => {});
}
function sessionPath(id) { return `/s/${id}`; }
function showSession(s) {
  session = s;
  localStorage.setItem('game-dreamer-frontend-session', s.id);
  if (location.pathname !== sessionPath(s.id)) history.pushState({sid: s.id}, '', sessionPath(s.id));
  watchSession();
}
function error(message) { $('error').hidden = !message; $('error').textContent = message || ''; }

function isPublicUrl(url) {
  if (!url) return false;
  try {
    const u = new URL(url);
    if (u.protocol !== 'https:' && u.protocol !== 'http:') return false;
    const h = u.hostname.toLowerCase();
    if (h === 'localhost' || h === '0.0.0.0' || h.endsWith('.local')) return false;
    if (/^(127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(h)) return false;
    return true;
  } catch {
    return false;
  }
}

function resolvePublicImageUrl(card) {
  if (!card || card.image_status !== 'ready') return null;
  if (card.public_image_url && /^https?:\/\//i.test(card.public_image_url)) return card.public_image_url;
  if (card.image_url) return `${window.location.origin}${card.image_url}`;
  return null;
}

function composePrompt(card, genre, style, publicImageUrl, target) {
  const title = card.title || 'Untitled Game';
  const pitch = card.pitch || '';
  const moment = card.moment || '';
  const mechanics = card.mechanics || [];
  const imagePrompt = card.image_prompt || '';

  const mechLines = mechanics.length
    ? mechanics.map(m => `- ${m}`).join('\n')
    : '- Keep it to one crisp, immediately readable core mechanic.';
  const momentBlock = moment ? `\nSignature player moment to nail:\n"${moment}"\n` : '';

  const artLines = [];
  if (publicImageUrl) artLines.push(`- Key art reference image (public URL): ${publicImageUrl}`);
  if (imagePrompt) artLines.push(`- Visual direction: ${imagePrompt}`);
  if (publicImageUrl) artLines.push('- Match the mood, color palette, and visual style of that key art in your procedural art/UI (mood & style reference, not a literal UI mockup).');
  const artBlock = artLines.length ? `\nVisual & Art Reference:\n${artLines.join('\n')}\n` : '';
  const insp = card.inspiration || {};
  const subjectBlock = insp.subject && insp.subject_url
    ? `\nSubject: ${insp.subject} (${insp.subject_url}). Draw details from how the real thing works and looks.\n` : '';

  const scopeBlock = target === 'agent'
    ? [
        'Build Instructions (Coding Agent / Local Project):',
        '- Create a clean, playable browser game project (plain HTML/CSS/JS or minimal setup with zero broken external dependencies) that opens and plays immediately.',
        '- Center the experience on the core idea above so a player grasps it within 5 seconds without reading a tutorial; keep the rules simple.',
        '- Include crisp procedural art matching the visual reference, responsive controls, juicy visual/audio feedback (Web Audio synth is great), escalating tension, a clear score or win/lose state, and instant one-key restart.',
        '- Verify there are no console or syntax errors before finishing.',
      ].join('\n')
    : [
        'Build Instructions (Single-File Playable Browser Demo):',
        '- Build ONE complete, self-contained HTML file (inline <style> and <script>, no external files, no CDN dependencies, no build step) that runs immediately when opened in a browser or preview canvas.',
        '- Focus on ONE screen and the core idea above so someone understands it in 5 seconds of playing — no bloated menus, lore walls, or multi-level filler.',
        '- Use crisp procedural 2D canvas/SVG/CSS art matching the visual reference, simple 1-2 input controls, clear on-screen objective, juicy feedback, score or win/lose state, and instant restart.',
      ].join('\n');

  const blender = /3d/i.test(style || '')
    ? '\n' + (target === 'agent'
      ? '- 3D assets: where appropriate, make the models in Blender, scripted through its Python API (blender --background --python make_assets.py), export them as .glb, and load them with three.js. Use simple procedural geometry only for things Blender would be overkill for.'
      : '- 3D assets: where appropriate, make the models in Blender (script them with its Python API), export them as .glb and embed them in the HTML as base64 data URIs so the file stays self-contained; three.js from a CDN is fine. If you cannot run Blender, build the models from three.js primitives instead.')
    : '';

  return [
    'Build a playable browser game based on this concept:',
    '',
    `Title: ${title}`,
    `Genre: ${genre}`,
    `Visual Style: ${style}`,
    ...(card.plays_like ? [`Plays like: ${card.plays_like}`] : []),
    `Pitch: ${pitch}`,
    momentBlock,
    subjectBlock,
    'Core Mechanics:',
    mechLines,
    artBlock,
    scopeBlock + blender,
  ].join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

async function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    try { await navigator.clipboard.writeText(text); return true; } catch {}
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  const ok = document.execCommand('copy');
  document.body.removeChild(ta);
  return ok;
}

function pillGroup(container, options, otherInput, key) {
  container.replaceChildren(...options.map(label => {
    const button = document.createElement('button');
    button.type = 'button'; button.className = 'pill'; button.textContent = label;
    button.onclick = () => {
      picked[key] = label;
      container.querySelectorAll('.pill').forEach(b => b.classList.toggle('selected', b === button));
      otherInput.hidden = true; otherInput.value = '';
    };
    return button;
  }), Object.assign(document.createElement('button'), {type: 'button', className: 'pill', textContent: 'Other…', onclick: () => {
    container.querySelectorAll('.pill').forEach(b => b.classList.remove('selected'));
    otherInput.hidden = false; otherInput.focus(); picked[key] = null;
  }}));
}

function initSetup() {
  pillGroup($('genre-pills'), GENRES, $('genre-other'), 'genre');
  $('genre-other').oninput = () => { picked.genre = $('genre-other').value.trim() || null; };
  pillGroup($('style-pills'), STYLES, $('style-other'), 'style');
  $('style-other').oninput = () => { picked.style = $('style-other').value.trim() || null; };
  $('start').onsubmit = async (e) => {
    e.preventDefault();
    error(null);
    if (!picked.genre || !picked.style) return error('Pick (or type) both a genre and a style.');
    try {
      showSession(await api('/api/session', {genre: picked.genre, style: picked.style}));
    } catch (err) { error(err.message); }
  };
}

function stillActive(s) {
  return s.status === 'working' || s.cards.some(c => c.image_status === 'pending');
}

function watchSession() {
  clearInterval(sessionTimer);
  renderSession();
  sessionTimer = setInterval(async () => {
    try {
      session = await api(`/api/session/${session.id}`);
      renderSession();
      if (activeExportSlot !== null) refreshExportModal(false);
      if (!stillActive(session)) clearInterval(sessionTimer);
    } catch (err) { clearInterval(sessionTimer); error(err.message); }
  }, 1200);
}

function inspirationMarkup(insp) {
  if (!insp) return '';
  if (insp.title && insp.pitch) {
    return `<details class="inspiration"><summary>Mutated from</summary><p><strong>${esc(insp.title)}</strong></p><p>${esc(insp.pitch)}</p></details>`;
  }
  return '';
}

const wikiUrl = title => `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, '_'))}`;

function subjectMarkup(insp) {
  if (!insp || !insp.trail || !insp.trail.length) return '';
  const trail = insp.trail.slice(-4);
  const links = trail.map((t, i) => `<a href="${esc(wikiUrl(t))}" target="_blank" rel="noopener"${i === trail.length - 1 ? ' class="here"' : ''}>${esc(t)}</a>`);
  return `<div class="subject" title="Wikipedia subject${trail.length > 1 ? ' and the walk that led to it' : ''}">${links.join('<span>→</span>')}</div>`;
}

function cardMarkup(card, index) {
  if (card.status === 'pending') {
    return `<article class="card skeleton"><div class="card-body"><p>${session.status === 'error' ? 'Paused' : 'Dreaming up idea ' + (index + 1) + '…'}</p></div></article>`;
  }
  if (card.status === 'error') {
    return `<article class="card card-error"><div class="card-body"><p>This idea didn't come together.<br><span style="font-size:12px">${esc(card.error || '')}</span></p></div></article>`;
  }
  const imgClass = card.image_status === 'ready' ? '' : card.image_status === 'error' ? 'error' : card.image_status === 'disabled' ? '' : 'loading';
  const img = card.image_status === 'ready' ? `<img src="${esc(card.image_url)}" alt="${esc(card.title)}">` : '';
  const momentHtml = card.moment ? `<blockquote class="moment">${esc(card.moment)}</blockquote>` : '';
  const mechs = card.mechanics || [];
  return `<article class="card" data-slot="${index}">
    <div class="card-image ${imgClass}">${img}</div>
    <div class="card-body">
      <h3>${esc(card.title)}</h3>
      ${subjectMarkup(card.inspiration)}
      ${card.plays_like ? `<div class="plays-like">Plays like ${esc(card.plays_like)}</div>` : ''}
      <p class="pitch">${esc(card.pitch)}</p>
      ${momentHtml}
      ${mechs.length ? `<details class="mechanics"><summary>How it plays · ${mechs.length}</summary><ul>${mechs.map(m => `<li>${esc(m)}</li>`).join('')}</ul></details>` : ''}
      ${inspirationMarkup(card.inspiration)}
      <div class="card-actions">
        <button class="quiet mutate-btn" data-slot="${index}">Mutate this ↻</button>
        <button class="export-btn" data-slot="${index}">Build Prompt ↗</button>
      </div>
    </div>
  </article>`;
}

let renderedCardsFor = null, lastCardHTML = [];

function renderCards() {
  const container = $('cards');
  const sessionKey = `${session.id}:${session.round_number}`;
  if (renderedCardsFor !== sessionKey) {
    renderedCardsFor = sessionKey;
    lastCardHTML = session.cards.map(() => null);
    container.innerHTML = '';
  }
  session.cards.forEach((card, index) => {
    const html = cardMarkup(card, index);
    if (lastCardHTML[index] === html) return;
    lastCardHTML[index] = html;
    const template = document.createElement('template');
    template.innerHTML = html.trim();
    const node = template.content.firstElementChild;
    node.querySelectorAll('.mutate-btn').forEach(b => b.onclick = () => doMutate(Number(b.dataset.slot)));
    node.querySelectorAll('.export-btn').forEach(b => b.onclick = () => openExportModal(Number(b.dataset.slot)));
    const existing = container.children[index];
    if (existing) container.replaceChild(node, existing);
    else container.appendChild(node);
  });
}

function renderSession() {
  $('setup').hidden = true; $('garden').hidden = false;
  $('round-label').textContent = `${esc(session.genre).toUpperCase()} · ${esc(session.style).toUpperCase()} · ROUND ${session.round_number + 1}`;
  $('round-title').textContent = session.parent ? `${session.branched_from && session.round_number === 0 ? 'Branched from' : 'Variations on'} "${session.parent.title}"` : 'Six possibilities.';
  $('brief').textContent = session.progress || '';
  error(session.status === 'error' ? session.error : null);
  renderCards();
  const busy = session.status === 'working';
  const total = session.cards.length * 2;
  const done = session.cards.reduce((n, c) => n + (c.status !== 'pending') + (c.status === 'error' || ['ready', 'error', 'disabled'].includes(c.image_status)), 0);
  $('progress').hidden = !stillActive(session);
  $('progress-bar').style.width = `${Math.max(4, 100 * done / total)}%`;
  $('reroll').disabled = busy; $('reset').disabled = false;
}

async function doMutate(slot) {
  try { session = await api('/api/mutate', {session_id: session.id, slot}); watchSession(); }
  catch (err) { error(err.message); }
}
async function doReroll() {
  try { session = await api('/api/reroll', {session_id: session.id}); watchSession(); }
  catch (err) { error(err.message); }
}

function updateAgentLinks() {
  const prompt = $('export-prompt').value;
  const encoded = encodeURIComponent(prompt);
  $('open-chatgpt').href = `https://chatgpt.com/?q=${encoded}`;
  $('open-claude').href = `https://claude.ai/new?q=${encoded}`;
}

let lastExportImageUrl = null;

function refreshExportModal(forcePromptReset = true) {
  if (!session || activeExportSlot === null) return;
  const card = session.cards[activeExportSlot];
  if (!card || card.status !== 'text-ready') return;

  $('export-title').textContent = card.title;
  const pubUrl = resolvePublicImageUrl(card);
  const artRow = $('export-art-row');

  if (pubUrl) {
    artRow.hidden = false;
    $('export-thumb').src = card.image_url;
    $('export-image-url').value = pubUrl;
    const dl = $('download-image');
    dl.href = pubUrl;
    const crossOrigin = !pubUrl.startsWith(window.location.origin);
    if (crossOrigin) {
      dl.removeAttribute('download');
      dl.target = '_blank';
      dl.rel = 'noopener';
      dl.textContent = 'Open image ↗';
    } else {
      dl.removeAttribute('target');
      dl.download = `${(card.title || 'key-art').toLowerCase().replace(/[^a-z0-9]+/g, '-')}.webp`;
      dl.textContent = 'Download image';
    }
    const pub = isPublicUrl(pubUrl);
    const badge = $('export-public-badge');
    badge.textContent = session.image_cdn && pub ? 'CLOUDFRONT CDN READY' : (pub ? 'PUBLIC LINK READY' : 'LOCAL ADDRESS');
    badge.className = 'status-tag ' + (pub ? 'ready' : 'local');
    $('export-local-hint').hidden = pub;
  } else {
    artRow.hidden = true;
  }

  // Only overwrite textarea when explicitly opening, switching format, or when key art just landed
  if (forcePromptReset || (pubUrl && pubUrl !== lastExportImageUrl)) {
    lastExportImageUrl = pubUrl;
    $('export-prompt').value = composePrompt(card, session.genre, session.style, pubUrl, activeExportTarget);
    updateAgentLinks();
  }
}

function openExportModal(slot) {
  activeExportSlot = slot;
  track('export_open', {slot});
  lastExportImageUrl = null;
  $('handoff-status').textContent = '';
  $('export-panel').hidden = false;
  refreshExportModal(true);
}

function closeExportModal() {
  activeExportSlot = null;
  $('export-panel').hidden = true;
}

function initExportModal() {
  $('export-close').onclick = closeExportModal;
  $('export-panel').onclick = (e) => { if (e.target === $('export-panel')) closeExportModal(); };
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('export-panel').hidden) closeExportModal(); });

  document.querySelectorAll('.target-pills .pill').forEach(btn => {
    btn.onclick = () => {
      activeExportTarget = btn.dataset.target;
      document.querySelectorAll('.target-pills .pill').forEach(b => b.classList.toggle('selected', b === btn));
      refreshExportModal(true);
    };
  });

  $('export-prompt').oninput = updateAgentLinks;

  $('copy-prompt').onclick = async () => {
    const ok = await copyText($('export-prompt').value);
    track('copy_prompt', {slot: activeExportSlot});
    $('handoff-status').textContent = ok ? 'Full prompt copied to clipboard — paste it into any coding agent!' : 'Could not copy automatically — select the text box and press Ctrl/Cmd+C.';
  };

  $('copy-image-url').onclick = async () => {
    const ok = await copyText($('export-image-url').value);
    track('copy_image_url', {slot: activeExportSlot});
    $('handoff-status').textContent = ok ? 'Image URL copied to clipboard.' : 'Could not copy image URL.';
  };

  // Also copy prompt to clipboard on ChatGPT/Claude click as a seamless backup if a browser/site truncates long ?q= URLs
  $('open-chatgpt').onclick = () => {
    updateAgentLinks();
    track('open_chatgpt', {slot: activeExportSlot});
    copyText($('export-prompt').value);
    $('handoff-status').textContent = 'Opening ChatGPT (also copied prompt to clipboard as backup).';
  };
  $('open-claude').onclick = () => {
    updateAgentLinks();
    track('open_claude', {slot: activeExportSlot});
    copyText($('export-prompt').value);
    $('handoff-status').textContent = 'Opening Claude (also copied prompt to clipboard as backup).';
  };
}

function showSetup() {
  clearInterval(sessionTimer);
  session = null;
  closeExportModal();
  $('garden').hidden = true; $('setup').hidden = false; error(null);
  loadShowcase();
}

function resetToSetup() {
  localStorage.removeItem('game-dreamer-frontend-session');
  if (location.pathname !== '/') history.pushState({}, '', '/');
  showSetup();
}

async function loadShowcase() {
  try {
    const {ideas} = await api('/api/showcase');
    $('showcase').hidden = !ideas.length;
    $('hero-art').innerHTML = ideas.slice(0, 3).map((idea, i) => `<img class="fan fan-${i}" src="${esc(idea.image_url)}" alt="">`).join('');
    $('showcase-cards').innerHTML = ideas.map(idea => `<article class="mini-card">
      <img src="${esc(idea.image_url)}" alt="${esc(idea.title)}" loading="lazy">
      <div class="mini-body">
        <div class="eyebrow">${esc(idea.genre).toUpperCase()} · ${esc(idea.style).toUpperCase()}</div>
        <h3>${esc(idea.title)}</h3>
        <p>${esc(idea.pitch || '')}</p>
        <button class="quiet branch-btn" data-id="${esc(idea.id)}">Branch this ↻</button>
      </div></article>`).join('');
    $('showcase-cards').querySelectorAll('.branch-btn').forEach(b => b.onclick = () => doBranch(b.dataset.id, b));
  } catch { $('showcase').hidden = true; }
}

async function doBranch(ideaId, button) {
  error(null);
  button.disabled = true;
  try { showSession(await api('/api/branch', {idea_id: ideaId})); }
  catch (err) { error(err.message); button.disabled = false; }
}

async function openFromLocation() {
  const m = location.pathname.match(/^\/s\/([0-9a-f]{6,32})$/);
  const sid = m ? m[1] : (location.pathname === '/' ? localStorage.getItem('game-dreamer-frontend-session') : null);
  if (!sid) return showSetup();
  try {
    session = await api(`/api/session/${sid}`);
    localStorage.setItem('game-dreamer-frontend-session', sid);
    if (location.pathname !== sessionPath(sid)) history.replaceState({sid}, '', sessionPath(sid));
    watchSession();
  } catch {
    if (localStorage.getItem('game-dreamer-frontend-session') === sid) localStorage.removeItem('game-dreamer-frontend-session');
    history.replaceState({}, '', '/');
    showSetup();
    if (m) error('That session link was not found.');
  }
}

initSetup();
initExportModal();
$('reroll').onclick = doReroll;
$('reset').onclick = resetToSetup;
$('copy-link').onclick = async () => {
  const ok = await copyText(`${location.origin}${sessionPath(session.id)}`);
  $('copy-link').textContent = ok ? 'Link copied ✓' : 'Copy failed';
  setTimeout(() => { $('copy-link').textContent = 'Copy link 🔗'; }, 1800);
};
window.addEventListener('popstate', openFromLocation);
track('page_view');
openFromLocation();
