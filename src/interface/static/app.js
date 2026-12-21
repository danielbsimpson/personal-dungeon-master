/**
 * Personal Dungeon Master — Web Frontend (Phase 12)
 *
 * Handles:
 *  - Setup screen: campaign + personality selection → POST /session/start
 *  - WebSocket chat loop: token streaming, dice panels, interrupts
 *  - REST commands: /status, /journal, /graph, /roll, /rules
 *  - Three.js avatar: procedural blocky figure per DM personality
 *  - Scene image fade-in (Phase 13 hook — wired once backend sends it)
 */

'use strict';

/* ═══════════════════════════════════════════════════════════════
   STATE
═══════════════════════════════════════════════════════════════ */
const state = {
  sessionId: null,
  ws: null,
  streaming: false,
  pending: false,
  awaitingRoll: false,
  thinkingEl: null,
  currentDmBubble: null,   // the <div> receiving streaming tokens
  turnHistory: [],         // [{ playerEl, dmEls }] for /undo and /retry UI sync
  partyDetails: [],
  activeCharacter: '',
  queuedManualRolls: [],
  personalities: [],
  selectedPersonality: 'The Sage',
  avatar: null,            // DmAvatar or FallbackAvatar instance
};

function escapeHtml(text) {
  return String(text == null ? '' : text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/* ═══════════════════════════════════════════════════════════════
   DOM REFS
═══════════════════════════════════════════════════════════════ */
const _hasDom = typeof document !== 'undefined' && typeof document.getElementById === 'function';
const $ = id => (_hasDom ? document.getElementById(id) : null);
const setupScreen       = $('setup-screen');
const gameScreen        = $('game-screen');
const campaignSelect    = $('campaign-select');
const personalityGrid   = $('personality-grid');
const startBtn          = $('start-btn');
const startBtnText      = $('start-btn-text');
const startSpinner      = $('start-spinner');
const setupError        = $('setup-error');
const chatLog           = $('chat-log');
const playerInput       = $('player-input');
const sendBtn           = $('send-btn');
const interruptBtn      = $('interrupt-btn');
const personalityLabel  = $('personality-label');
const switchBtn         = $('switch-personality-btn');
const sceneImage        = $('scene-image');
const sceneImageWrap    = $('scene-image-wrap');
const imageCaption      = $('image-caption');
const statusPanel       = $('status-panel');
const partySwitcher     = $('party-switcher');
const activeCharSheet   = $('active-char-sheet');
const toggleSidebarBtn  = $('toggle-sidebar-btn');
const queuedRollsBar    = $('queued-rolls-bar');
const rollToChatToggle  = $('roll-to-chat-toggle');
const sidebarDiceExpr   = $('sidebar-dice-expr');
const sidebarDiceBtn    = $('sidebar-dice-roll-btn');
const chatHeader        = $('chat-header');
const modeBadge         = $('mode-badge');
const activeCharBadge   = $('active-character-badge');
const memoryHealthBadge = $('memory-health-badge');
const personalityModal  = $('personality-modal');
const modalGrid         = $('modal-personality-grid');
const modalCancel       = $('modal-cancel');
const inputModal        = $('input-modal');
const inputModalTitle   = $('input-modal-title');
const inputModalField   = $('input-modal-field');
const inputModalCancel  = $('input-modal-cancel');
const inputModalConfirm = $('input-modal-confirm');
const confirmModalEl    = $('confirm-modal');
const confirmTitleEl    = $('confirm-modal-title');
const confirmMessageEl  = $('confirm-modal-message');
const confirmCancelBtn  = $('confirm-modal-cancel');
const confirmOkBtn      = $('confirm-modal-ok');

/* ═══════════════════════════════════════════════════════════════
   INIT — fetch metadata and populate setup screen
═══════════════════════════════════════════════════════════════ */
async function init() {
  const [campaigns, personalities] = await Promise.all([
    fetch('/campaigns').then(r => r.json()),
    fetch('/personalities').then(r => r.json()),
  ]);

  state.personalities = personalities;

  // Populate campaign dropdown
  campaignSelect.innerHTML = campaigns.map(c =>
    `<option value="${c.name}">${c.name}</option>`
  ).join('');
  if (campaigns.length > 0) startBtn.disabled = false;

  // Build personality cards
  buildPersonalityGrid(personalityGrid, personalities, (p) => {
    state.selectedPersonality = p.name;
    document.querySelectorAll('#personality-grid .p-card').forEach(el => {
      el.classList.toggle('selected', el.dataset.name === p.name);
    });
  });

  // Select The Sage by default
  const defaultCard = personalityGrid.querySelector('[data-name="The Sage"]');
  if (defaultCard) defaultCard.classList.add('selected');
}

function buildPersonalityGrid(container, personalities, onSelect) {
  container.innerHTML = personalities.map(p => `
    <div class="p-card" data-name="${p.name}" title="${p.description}">
      <div class="p-name">${p.name}</div>
      <div class="p-meta">${p.tone} · ${p.verbosity}</div>
    </div>
  `).join('');
  container.querySelectorAll('.p-card').forEach(card => {
    card.addEventListener('click', () => {
      const p = personalities.find(p => p.name === card.dataset.name);
      if (p) onSelect(p);
    });
  });
}

/* ═══════════════════════════════════════════════════════════════
   START SESSION
═══════════════════════════════════════════════════════════════ */
if (startBtn) startBtn.addEventListener('click', async () => {
  const campaign = campaignSelect.value;
  if (!campaign) return;

  startBtn.disabled = true;
  startBtnText.textContent = 'Loading…';
  startSpinner.classList.remove('hidden');
  setupError.classList.add('hidden');

  try {
    const res = await fetch('/session/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ campaign, personality: state.selectedPersonality }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Server error');
    }
    const data = await res.json();
    state.sessionId = data.session_id;

    // Show game screen
    setupScreen.classList.add('hidden');
    gameScreen.classList.remove('hidden');
    if (chatHeader) chatHeader.classList.remove('hidden');
    updateSessionHeader(data);
    updateMemoryHealth(data.memory_health, false);

    // Boot avatar with selected personality (graceful fallback when offline)
    const pData = state.personalities.find(p => p.name === data.personality);
    personalityLabel.textContent = data.personality;
    state.avatar = createDmAvatar($('dm-canvas'), pData || state.personalities[0]);

    // Open WebSocket
    connectWs();
  } catch (err) {
    setupError.textContent = `Error: ${err.message}`;
    setupError.classList.remove('hidden');
    startBtn.disabled = false;
    startBtnText.textContent = 'Begin Adventure';
    startSpinner.classList.add('hidden');
  }
});

/* ═══════════════════════════════════════════════════════════════
   WEBSOCKET
═══════════════════════════════════════════════════════════════ */
function connectWs() {
  const wsUrl = `ws://${location.host}/session/${state.sessionId}/chat`;
  const ws = new WebSocket(wsUrl);
  state.ws = ws;

  ws.addEventListener('message', evt => {
    if (state.ws !== ws) return;
    const msg = JSON.parse(evt.data);
    handleServerMsg(msg);
  });

  ws.addEventListener('close', () => {
    if (state.ws !== ws) return;
    if (state.streaming || state.pending || state.awaitingRoll) finishStreaming();
    addSystemMsg('Connection closed.');
  });

  ws.addEventListener('error', () => {
    if (state.ws !== ws) return;
    addSystemMsg('WebSocket error — please reload.');
  });
}

function isWsOpen() {
  return Boolean(state.ws && state.ws.readyState === WebSocket.OPEN);
}

function sendWs(payload) {
  if (isWsOpen()) {
    state.ws.send(JSON.stringify(payload));
    return true;
  }
  return false;
}

function _clearTurnDmEls(turn) {
  if (!turn || !Array.isArray(turn.dmEls)) return;
  turn.dmEls.forEach(el => {
    if (el && el.parentNode) el.parentNode.removeChild(el);
  });
  turn.dmEls = [];
}

function _resetPlayerInput() {
  if (playerInput) playerInput.value = '';
  autoResizeInput();
}

/* ═══════════════════════════════════════════════════════════════
   SERVER MESSAGE DISPATCH
═══════════════════════════════════════════════════════════════ */
function handleServerMsg(msg) {
  switch (msg.type) {
    case 'opening':
      appendDmMessage(msg.content, Boolean(msg.resumed), msg.resumed ? 'Previously on…' : 'Dungeon Master');
      break;

    case 'token':
      hideThinkingIndicator();
      state.pending = false;
      if (!state.streaming) beginStreaming();
      appendToken(msg.content);
      break;

    case 'roll_request':
      handleRollRequest(msg.rolls || []);
      break;

    case 'roll':
      appendRollCard(msg.result);
      break;

    case 'retry_started':
      _clearTurnDmEls(state.turnHistory[state.turnHistory.length - 1]);
      showThinkingIndicator('Regenerating DM reply…');
      break;

    case 'retry_result':
      if (!msg.retried && msg.message) {
        addSystemMsg(msg.message);
      }
      break;

    case 'interrupted':
      hideThinkingIndicator();
      if (state.currentDmBubble) {
        state.currentDmBubble.classList.remove('streaming');
        state.currentDmBubble.classList.add('interrupted');
      } else {
        addSystemMsg('DM response interrupted.');
      }
      break;

    case 'done':
      finishStreaming();
      break;

    case 'reconnected':
      addSystemMsg('Reconnected to session.');
      break;

    case 'error':
      addSystemMsg(`⚠ ${msg.message}`);
      if (!state.awaitingRoll) {
        finishStreaming();
      }
      break;

    case 'scene_image':
      showSceneImage(msg.url, msg.caption || '');
      break;

    case 'memory_status':
      updateMemoryHealth(msg, true);
      break;

    case 'state':
      updateSessionHeader(msg);
      break;
  }
}

function updateSessionHeader(info) {
  if (!info) return;
  if (modeBadge && info.narrative_state) {
    const mode = String(info.narrative_state).toUpperCase();
    modeBadge.textContent = mode;
    modeBadge.classList.toggle('status-badge--combat', mode === 'COMBAT');
  }
  if (info.active_character) {
    state.activeCharacter = info.active_character;
    if (activeCharBadge) {
      activeCharBadge.textContent = info.active_character;
      activeCharBadge.classList.remove('hidden');
    }
  }
  if (Array.isArray(info.party_details) && info.party_details.length > 0) {
    state.partyDetails = info.party_details;
    renderPartySheet(state.partyDetails, state.activeCharacter);
  }
}

function _hpFillClass(cur, max) {
  if (!max || max <= 0) return 'hp-fill';
  const ratio = cur / max;
  if (ratio <= 0.25) return 'hp-fill hp-fill--low';
  if (ratio <= 0.55) return 'hp-fill hp-fill--mid';
  return 'hp-fill';
}

function renderPartySheet(partyDetails, activeName) {
  if (!Array.isArray(partyDetails) || partyDetails.length === 0) return;
  const active = partyDetails.find(c => c.name === activeName) || partyDetails[0];

  if (partySwitcher) {
    partySwitcher.innerHTML = partyDetails.map(char => {
      const cur = char.hit_points != null ? char.hit_points : 0;
      const max = char.max_hit_points != null ? char.max_hit_points : cur;
      const pct = max > 0 ? Math.max(0, Math.min(100, Math.round((cur / max) * 100))) : 100;
      const isActive = char.name === active.name;
      const tempTag = char.temp_hp > 0 ? ` +${char.temp_hp}` : '';
      return `
        <button type="button" class="party-tab${isActive ? ' active' : ''}" data-party-name="${escapeHtml(char.name)}">
          <div class="party-tab-top">
            <span class="party-tab-name">${escapeHtml(char.name)}</span>
            <span class="party-tab-hp">${cur}/${max}${tempTag}</span>
          </div>
          <div class="hp-bar"><div class="${_hpFillClass(cur, max)}" style="width:${pct}%"></div></div>
        </button>
      `;
    }).join('');
    if (typeof partySwitcher.querySelectorAll === 'function') {
      partySwitcher.querySelectorAll('.party-tab').forEach(btn => {
        btn.addEventListener('click', () => {
          const target = btn.dataset.partyName;
          if (target) runCommand({ command: 'party', party: target });
        });
      });
    }
  }

  if (activeCharSheet) {
    const s = active.ability_scores || {};
    const cur = active.hit_points != null ? active.hit_points : 0;
    const max = active.max_hit_points != null ? active.max_hit_points : cur;
    const pct = max > 0 ? Math.max(0, Math.min(100, Math.round((cur / max) * 100))) : 100;
    const tempPart = active.temp_hp > 0 ? ` (+${active.temp_hp} temp)` : '';
    const slotEntries = active.max_spell_slots || active.spell_slots || {};
    const slotKeys = Object.keys(slotEntries);
    const slotsHtml = slotKeys.length > 0
      ? `<div class="sidebar-subheading">Spell Slots</div>` +
        slotKeys.map(k => {
          const sCur = active.spell_slots && active.spell_slots[k] != null ? active.spell_slots[k] : 0;
          const sMax = active.max_spell_slots && active.max_spell_slots[k] != null ? active.max_spell_slots[k] : sCur;
          return `
            <div class="slot-row">
              <span>${escapeHtml(k)}</span>
              <span class="slot-controls">
                <button type="button" class="sheet-mini-btn" data-slot-cmd="${escapeHtml(k)} use">−</button>
                <strong>${sCur}/${sMax}</strong>
                <button type="button" class="sheet-mini-btn" data-slot-cmd="${escapeHtml(k)} restore">+</button>
              </span>
            </div>
          `;
        }).join('')
      : '';

    const conditions = Array.isArray(active.conditions) ? active.conditions : [];
    const condHtml = `
      <div class="sidebar-subheading">Conditions</div>
      <div class="cond-list">
        ${conditions.length > 0
          ? conditions.map(c => `
              <span class="cond-chip">${escapeHtml(c)}<button type="button" data-remove-cond="${escapeHtml(c)}" aria-label="Remove ${escapeHtml(c)}">×</button></span>
            `).join('')
          : '<span class="sheet-empty">None</span>'}
      </div>
      <form class="sheet-inline-form" id="cond-add-form">
        <input id="cond-add-input" type="text" placeholder="Add condition…" aria-label="Add condition" />
        <button type="submit" class="sheet-mini-btn">+</button>
      </form>
    `;

    const equip = Array.isArray(active.equipment) ? active.equipment : [];
    const invItems = equip.map(e => (typeof e === 'string' ? e : (e.item || e.name || ''))).filter(Boolean);
    const invHtml = `
      <div class="sidebar-subheading">Gold &amp; Equipment (${active.gold != null ? active.gold : 0} gp)</div>
      <ul class="inv-list">
        ${invItems.length > 0
          ? invItems.map(item => `
              <li class="inv-item">
                <span>${escapeHtml(item)}</span>
                <button type="button" data-remove-loot="${escapeHtml(item)}" aria-label="Remove ${escapeHtml(item)}">×</button>
              </li>
            `).join('')
          : '<li class="sheet-empty">Empty</li>'}
      </ul>
      <form class="sheet-inline-form" id="loot-add-form">
        <input id="loot-add-input" type="text" placeholder="Add item or 10 gp…" aria-label="Add loot" />
        <button type="submit" class="sheet-mini-btn">+</button>
      </form>
    `;

    activeCharSheet.innerHTML = `
      <div class="sheet-card">
        <div class="sheet-char-title">${escapeHtml(active.name)}</div>
        <div class="sheet-char-sub">${escapeHtml(active.race || '')} ${escapeHtml(active.character_class || '')}${active.subclass ? ' (' + escapeHtml(active.subclass) + ')' : ''} · L${active.level || 1}</div>
        <div class="sidebar-subheading">HP ${cur}/${max}${tempPart}</div>
        <div class="hp-bar hp-bar--lg"><div class="${_hpFillClass(cur, max)}" style="width:${pct}%"></div></div>
        <div class="hp-controls">
          <button type="button" class="sheet-mini-btn" data-hp-cmd="-5">−5</button>
          <button type="button" class="sheet-mini-btn" data-hp-cmd="-1">−1</button>
          <button type="button" class="sheet-mini-btn" data-hp-cmd="+1">+1</button>
          <button type="button" class="sheet-mini-btn" data-hp-cmd="+5">+5</button>
          <button type="button" class="sheet-mini-btn" id="hp-temp-btn">Temp</button>
          <button type="button" class="sheet-mini-btn" data-rest-cmd="short">Short</button>
          <button type="button" class="sheet-mini-btn" data-rest-cmd="long">Long</button>
        </div>
        <div class="sheet-stats-row">
          <div class="sheet-stat-box"><span>AC</span><strong>${active.armor_class != null ? active.armor_class : '—'}</strong></div>
          <div class="sheet-stat-box"><span>SPD</span><strong>${active.speed != null ? active.speed : '—'}</strong></div>
          <div class="sheet-stat-box"><span>PROF</span><strong>+${active.proficiency_bonus != null ? active.proficiency_bonus : 0}</strong></div>
          <div class="sheet-stat-box"><span>PP</span><strong>${active.passive_perception != null ? active.passive_perception : '—'}</strong></div>
        </div>
        <div class="sheet-abilities">
          ${[['STR','strength'],['DEX','dexterity'],['CON','constitution'],['INT','intelligence'],['WIS','wisdom'],['CHA','charisma']].map(([lbl, key]) => `
            <div class="sheet-stat-box"><span>${lbl}</span><strong>${s[key] != null ? s[key] : '—'}</strong></div>
          `).join('')}
        </div>
        ${slotsHtml}
        ${condHtml}
        ${invHtml}
      </div>
    `;

    // Wire interactive sheet controls
    if (typeof activeCharSheet.querySelectorAll === 'function') {
      activeCharSheet.querySelectorAll('[data-hp-cmd]').forEach(btn => {
        btn.addEventListener('click', () => runCommand({ command: 'hp', hp: btn.dataset.hpCmd }));
      });
      activeCharSheet.querySelectorAll('[data-rest-cmd]').forEach(btn => {
        btn.addEventListener('click', () => runCommand({ command: 'rest', rest: btn.dataset.restCmd }));
      });
      activeCharSheet.querySelectorAll('[data-slot-cmd]').forEach(btn => {
        btn.addEventListener('click', () => runCommand({ command: 'slot', slot: btn.dataset.slotCmd }));
      });
      activeCharSheet.querySelectorAll('[data-remove-cond]').forEach(btn => {
        btn.addEventListener('click', () => runCommand({ command: 'condition', condition: `remove ${btn.dataset.removeCond}` }));
      });
      activeCharSheet.querySelectorAll('[data-remove-loot]').forEach(btn => {
        btn.addEventListener('click', () => runCommand({ command: 'loot', loot: `remove ${btn.dataset.removeLoot}` }));
      });
    }
    const tempBtn = activeCharSheet.querySelector ? activeCharSheet.querySelector('#hp-temp-btn') : null;
    if (tempBtn) {
      tempBtn.addEventListener('click', () => {
        promptModal('Set Temporary HP', 'e.g. 5 (or 0 to clear)', val => {
          runCommand({ command: 'hp', hp: `temp ${val}` });
        });
      });
    }
    const condForm = activeCharSheet.querySelector ? activeCharSheet.querySelector('#cond-add-form') : null;
    if (condForm) {
      condForm.addEventListener('submit', e => {
        e.preventDefault();
        const inp = condForm.querySelector('#cond-add-input');
        const val = inp ? inp.value.trim() : '';
        if (val) runCommand({ command: 'condition', condition: `add ${val}` });
      });
    }
    const lootForm = activeCharSheet.querySelector ? activeCharSheet.querySelector('#loot-add-form') : null;
    if (lootForm) {
      lootForm.addEventListener('submit', e => {
        e.preventDefault();
        const inp = lootForm.querySelector('#loot-add-input');
        const val = inp ? inp.value.trim() : '';
        if (val) runCommand({ command: 'loot', loot: `add ${val}` });
      });
    }
  }
}

function updateMemoryHealth(health, showMessages = true) {
  if (!health) return;
  if (memoryHealthBadge) {
    memoryHealthBadge.classList.toggle('hidden', !health.degraded);
    if (health.degraded && Array.isArray(health.warnings) && health.warnings.length > 0) {
      memoryHealthBadge.title = health.warnings.join(' | ');
    }
  }
  if (showMessages && Array.isArray(health.warnings)) {
    health.warnings.forEach(w => addSystemMsg(`⚠ ${w}`));
  }
}

/* ═══════════════════════════════════════════════════════════════
   STREAMING HELPERS
═══════════════════════════════════════════════════════════════ */
function showThinkingIndicator(label = 'DM is thinking…') {
  hideThinkingIndicator();
  if (!chatLog) return;
  const el = document.createElement('div');
  el.className = 'msg-thinking';
  el.setAttribute('role', 'status');
  el.setAttribute('aria-live', 'polite');
  el.innerHTML = `<span class="thinking-text">${escapeHtml(label)}</span><span class="thinking-dots" aria-hidden="true"><span></span><span></span><span></span></span>`;
  chatLog.appendChild(el);
  state.thinkingEl = el;
  scrollToBottom();
}

function hideThinkingIndicator() {
  if (state.thinkingEl && state.thinkingEl.parentNode) {
    state.thinkingEl.parentNode.removeChild(state.thinkingEl);
  }
  state.thinkingEl = null;
}

function disableOpenRollPrompts() {
  if (!chatLog || typeof chatLog.querySelectorAll !== 'function') return;
  chatLog.querySelectorAll('.roll-prompt-card:not(.roll-prompt-card--resolved)').forEach(card => {
    card.classList.add('roll-prompt-card--resolved');
    card.querySelectorAll('button, input').forEach(el => { el.disabled = true; });
  });
}

function beginStreaming() {
  hideThinkingIndicator();
  state.pending = false;
  state.streaming = true;
  setInputEnabled(false);
  if (interruptBtn) interruptBtn.classList.remove('hidden');
  if (sendBtn) sendBtn.classList.add('hidden');

  // Create a new DM bubble that will receive tokens
  const wrap = document.createElement('div');
  wrap.innerHTML = '<div class="msg-label">Dungeon Master</div>';
  const bubble = document.createElement('div');
  bubble.className = 'msg-dm streaming';
  wrap.appendChild(bubble);
  chatLog.appendChild(wrap);
  const lastTurn = state.turnHistory[state.turnHistory.length - 1];
  if (lastTurn && Array.isArray(lastTurn.dmEls)) lastTurn.dmEls.push(wrap);
  state.currentDmBubble = bubble;
  state.currentDmBubble._rawText = '';
  scrollToBottom();
}

function appendToken(token) {
  if (!state.currentDmBubble) beginStreaming();
  state.currentDmBubble._rawText += token;
  state.currentDmBubble.innerHTML = renderMarkdown(state.currentDmBubble._rawText);
  scrollToBottom();
}

function finishStreaming() {
  hideThinkingIndicator();
  disableOpenRollPrompts();
  state.streaming = false;
  state.pending = false;
  state.awaitingRoll = false;
  if (state.currentDmBubble) {
    state.currentDmBubble.classList.remove('streaming');
    state.currentDmBubble = null;
  }
  setInputEnabled(true);
  if (interruptBtn) interruptBtn.classList.add('hidden');
  if (sendBtn) sendBtn.classList.remove('hidden');
}

function handleRollRequest(rolls) {
  hideThinkingIndicator();
  if (state.currentDmBubble) {
    state.currentDmBubble.classList.remove('streaming');
    state.currentDmBubble = null;
  }
  state.streaming = false;
  state.pending = false;
  state.awaitingRoll = true;
  setInputEnabled(false);
  if (interruptBtn) interruptBtn.classList.remove('hidden');
  if (sendBtn) sendBtn.classList.add('hidden');

  const card = document.createElement('div');
  card.className = 'roll-prompt-card';

  const title = document.createElement('div');
  title.className = 'roll-prompt-title';
  title.textContent = rolls.length > 1 ? '🎲 Dice Rolls Requested' : '🎲 Dice Roll Requested';
  card.appendChild(title);

  const inputs = [];
  rolls.forEach((req, idx) => {
    const row = document.createElement('div');
    row.className = 'roll-prompt-row';

    const spec = document.createElement('div');
    spec.className = 'roll-prompt-spec';
    const modeTag = req.advantage
      ? ' <span class="roll-mode-tag">ADV</span>'
      : (req.disadvantage ? ' <span class="roll-mode-tag">DISADV</span>' : '');
    spec.innerHTML = `<strong>${escapeHtml(req.label)}</strong>${modeTag}<span class="roll-expr">${escapeHtml(req.expression || ('d' + req.die))}</span>`;

    const input = document.createElement('input');
    input.type = 'number';
    input.className = 'roll-physical-input';
    input.placeholder = 'Physical total';
    input.setAttribute('aria-label', `Physical roll total for ${req.label}`);
    input.dataset.index = String(idx);
    inputs.push(input);

    row.appendChild(spec);
    row.appendChild(input);
    card.appendChild(row);
  });

  const errEl = document.createElement('div');
  errEl.className = 'error-msg hidden';
  errEl.style.textAlign = 'left';
  errEl.style.marginTop = '0';
  card.appendChild(errEl);

  const actions = document.createElement('div');
  actions.className = 'roll-prompt-actions';

  const digitalBtn = document.createElement('button');
  digitalBtn.type = 'button';
  digitalBtn.className = 'btn-primary';
  digitalBtn.textContent = '🎲 Roll Digitally';

  const submitBtn = document.createElement('button');
  submitBtn.type = 'button';
  submitBtn.className = 'btn-ghost';
  submitBtn.textContent = rolls.length > 1 ? 'Submit Rolls' : 'Submit Physical Total';

  const finalize = (payloadRolls) => {
    errEl.classList.add('hidden');
    card.classList.add('roll-prompt-card--resolved');
    digitalBtn.disabled = true;
    submitBtn.disabled = true;
    inputs.forEach(inp => { inp.disabled = true; });
    state.awaitingRoll = false;
    state.pending = true;
    showThinkingIndicator('DM is narrating outcome…');
    sendWs({ type: 'roll_response', rolls: payloadRolls });
  };

  digitalBtn.addEventListener('click', () => {
    finalize(rolls.map(() => ({ mode: 'digital' })));
  });

  const submitPhysical = () => {
    const payload = [];
    for (const inp of inputs) {
      const raw = inp.value.trim();
      if (raw === '') {
        payload.push({ mode: 'digital' });
        continue;
      }
      if (!/^-?\d+$/.test(raw)) {
        errEl.textContent = 'Enter a whole number or leave blank to roll digitally.';
        errEl.classList.remove('hidden');
        inp.focus();
        return;
      }
      payload.push({ mode: 'physical', total: parseInt(raw, 10) });
    }
    finalize(payload);
  };

  submitBtn.addEventListener('click', submitPhysical);
  inputs.forEach(inp => {
    inp.addEventListener('keydown', e => {
      if (e.key === 'Enter') {
        e.preventDefault();
        submitPhysical();
      }
    });
  });

  actions.appendChild(digitalBtn);
  actions.appendChild(submitBtn);
  card.appendChild(actions);

  chatLog.appendChild(card);
  const lastTurn = state.turnHistory[state.turnHistory.length - 1];
  if (lastTurn && Array.isArray(lastTurn.dmEls)) lastTurn.dmEls.push(card);
  scrollToBottom();
  if (inputs[0]) inputs[0].focus();
}

/* ═══════════════════════════════════════════════════════════════
   CHAT RENDERING
═══════════════════════════════════════════════════════════════ */
function appendDmMessage(text, opening = false, label = 'Dungeon Master') {
  const wrap = document.createElement('div');
  if (opening) wrap.innerHTML = `<div class="msg-label">${label}</div>`;
  const bubble = document.createElement('div');
  bubble.className = 'msg-dm';
  bubble.innerHTML = renderMarkdown(text);
  wrap.appendChild(bubble);
  chatLog.appendChild(wrap);
  scrollToBottom();
  return wrap;
}

function appendPlayerMessage(text) {
  const wrap = document.createElement('div');
  wrap.innerHTML = `<div class="msg-label" style="text-align:right">You</div>`;
  const bubble = document.createElement('div');
  bubble.className = 'msg-player';
  bubble.textContent = text;
  wrap.appendChild(bubble);
  chatLog.appendChild(wrap);
  state.turnHistory.push({ playerEl: wrap, dmEls: [] });
  scrollToBottom();
}

function appendRollCard(result) {
  const modStr = result.modifier > 0 ? `+${result.modifier}` :
                 result.modifier < 0 ? `${result.modifier}` : '';
  const hasMode = result.advantage || result.disadvantage;
  const modeTag = result.advantage
    ? ' <span class="roll-mode-tag">ADV</span>'
    : (result.disadvantage ? ' <span class="roll-mode-tag">DISADV</span>' : '');
  let rollsStr = 'physical roll';
  if (result.rolls && result.rolls.length > 0) {
    rollsStr = result.rolls.join(', ');
    if (hasMode) {
      const keptVal = result.kept != null
        ? result.kept
        : (result.advantage ? Math.max(...result.rolls) : Math.min(...result.rolls));
      rollsStr += ` → kept ${keptVal}`;
    }
  }

  let cardClass = 'roll-card';
  let critTag = '';
  if (result.critical_success) {
    cardClass += ' roll-card--crit';
    critTag = '<span class="roll-crit-tag roll-crit-tag--success">★ NAT 20!</span>';
  } else if (result.critical_failure) {
    cardClass += ' roll-card--fumble';
    critTag = '<span class="roll-crit-tag roll-crit-tag--fumble">💀 NAT 1!</span>';
  }

  const div = document.createElement('div');
  div.className = cardClass;
  div.innerHTML = `
    <span class="roll-badge">d${result.die}</span>
    <div>
      <div class="roll-label">🎲 ${escapeHtml(result.label)}${modeTag}</div>
      <div class="roll-detail">Rolls: ${rollsStr}${modStr ? '  ' + modStr : ''}</div>
    </div>
    <div class="roll-total">${result.total}</div>
    ${critTag}
  `;
  chatLog.appendChild(div);
  if (state.streaming || state.pending || state.awaitingRoll) {
    const lastTurn = state.turnHistory[state.turnHistory.length - 1];
    if (lastTurn && Array.isArray(lastTurn.dmEls)) lastTurn.dmEls.push(div);
  }
  scrollToBottom();
}

function addSystemMsg(text) {
  const div = document.createElement('div');
  div.className = 'msg-system';
  div.textContent = text;
  chatLog.appendChild(div);
  scrollToBottom();
}

function scrollToBottom() {
  chatLog.scrollTop = chatLog.scrollHeight;
}

/* ═══════════════════════════════════════════════════════════════
   PLAYER INPUT
═══════════════════════════════════════════════════════════════ */
function autoResizeInput() {
  if (!playerInput || !playerInput.style) return;
  playerInput.style.height = 'auto';
  const next = Math.min(playerInput.scrollHeight || 40, 160);
  playerInput.style.height = `${next}px`;
}

function renderQueuedRolls() {
  if (!queuedRollsBar) return;
  if (state.queuedManualRolls.length === 0) {
    queuedRollsBar.classList.add('hidden');
    queuedRollsBar.innerHTML = '';
    return;
  }
  queuedRollsBar.classList.remove('hidden');
  queuedRollsBar.innerHTML = state.queuedManualRolls.map((r, idx) => `
    <span class="queued-roll-chip">
      🎲 ${escapeHtml(r.label)} d${r.die}: <strong>${r.total}</strong>
      <button type="button" data-drop-roll="${idx}" aria-label="Remove queued roll">×</button>
    </span>
  `).join('');
  if (typeof queuedRollsBar.querySelectorAll === 'function') {
    queuedRollsBar.querySelectorAll('[data-drop-roll]').forEach(btn => {
      btn.addEventListener('click', () => {
        const i = parseInt(btn.dataset.dropRoll, 10);
        state.queuedManualRolls.splice(i, 1);
        renderQueuedRolls();
      });
    });
  }
}

function sendMessage() {
  if (!playerInput) return;
  const text = playerInput.value.trim();
  if (!text || state.streaming || state.pending || state.awaitingRoll) return;
  if (/^\/undo$/i.test(text)) {
    _resetPlayerInput();
    runCommand({ command: 'undo' });
    return;
  }
  if (/^\/retry$/i.test(text)) {
    _resetPlayerInput();
    triggerRetry();
    return;
  }
  if (/^\/graph\s+(.+)$/i.test(text)) {
    const entity = text.slice(6).trim();
    _resetPlayerInput();
    runCommand({ command: 'graph', entity });
    return;
  }
  if (/^\/party(?:\s+.*)?$/i.test(text)) {
    const arg = text.slice(6).trim();
    _resetPlayerInput();
    runCommand({ command: 'party', party: arg || null });
    return;
  }
  if (/^\/reset$/i.test(text)) {
    _resetPlayerInput();
    confirmReset();
    return;
  }
  if (/^\/fullreset$/i.test(text)) {
    _resetPlayerInput();
    confirmFullReset();
    return;
  }
  if (/^\/combat(?:\s+.*)?$/i.test(text)) {
    const arg = text.slice(7).trim();
    runCommand({ command: 'combat', combat: arg || 'toggle' });
    _resetPlayerInput();
    return;
  }
  const stateCmdMatch = text.match(/^\/(hp|slot|condition|rest|loot)(?:\s+(.*))?$/i);
  if (stateCmdMatch) {
    const cmd = stateCmdMatch[1].toLowerCase();
    const arg = (stateCmdMatch[2] || '').trim();
    runCommand({ command: cmd, [cmd]: arg });
    _resetPlayerInput();
    return;
  }
  if (!isWsOpen()) {
    addSystemMsg('Not connected to session — please wait or reload.');
    return;
  }
  appendPlayerMessage(text);
  state.pending = true;
  setInputEnabled(false);
  if (interruptBtn) interruptBtn.classList.remove('hidden');
  if (sendBtn) sendBtn.classList.add('hidden');
  showThinkingIndicator('DM is thinking…');
  const payload = { type: 'message', content: text };
  if (state.queuedManualRolls.length > 0) {
    payload.manual_rolls = state.queuedManualRolls.slice();
    state.queuedManualRolls = [];
    renderQueuedRolls();
  }
  sendWs(payload);
  _resetPlayerInput();
}

if (sendBtn) sendBtn.addEventListener('click', sendMessage);
if (playerInput) {
  playerInput.addEventListener('input', autoResizeInput);
  playerInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });
}
if (interruptBtn) interruptBtn.addEventListener('click', () => {
  sendWs({ type: 'interrupt' });
});
if (toggleSidebarBtn && gameScreen) {
  toggleSidebarBtn.addEventListener('click', () => {
    gameScreen.classList.toggle('sidebar-collapsed');
  });
}
if (_hasDom && typeof document.querySelectorAll === 'function') {
  document.querySelectorAll('.die-btn').forEach(btn => {
    btn.addEventListener('click', () => handleRoll(btn.dataset.expr));
  });
}
if (sidebarDiceBtn && sidebarDiceExpr) {
  const triggerSidebarRoll = () => {
    const expr = sidebarDiceExpr.value.trim();
    if (!expr) return;
    handleRoll(expr);
    sidebarDiceExpr.value = '';
  };
  sidebarDiceBtn.addEventListener('click', triggerSidebarRoll);
  sidebarDiceExpr.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); triggerSidebarRoll(); }
  });
}

function triggerRetry() {
  if (state.streaming || state.pending || state.awaitingRoll) return;
  if (!isWsOpen()) {
    addSystemMsg('Not connected to session — please wait or reload.');
    return;
  }
  state.pending = true;
  setInputEnabled(false);
  if (interruptBtn) interruptBtn.classList.remove('hidden');
  if (sendBtn) sendBtn.classList.add('hidden');
  showThinkingIndicator('Retrying last turn…');
  sendWs({ type: 'retry' });
}

function setInputEnabled(enabled) {
  if (playerInput) playerInput.disabled = !enabled;
  if (sendBtn) sendBtn.disabled = !enabled;
  if (_hasDom && typeof document.querySelectorAll === 'function') {
    document.querySelectorAll('.quick-btn[data-cmd="retry"], .quick-btn[data-cmd="undo"]').forEach(btn => {
      btn.disabled = !enabled;
    });
  }
  if (enabled && playerInput && typeof playerInput.focus === 'function') playerInput.focus();
}

/* ═══════════════════════════════════════════════════════════════
   QUICK COMMANDS
═══════════════════════════════════════════════════════════════ */
if (_hasDom) document.querySelectorAll('.quick-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const cmd = btn.dataset.cmd;
    if (cmd === 'roll')      return promptModal('Roll Dice', 'e.g. d20+3 or 2d6', handleRoll);
    if (cmd === 'rules')     return promptModal('Rules Lookup', 'e.g. grapple, concentration', handleRules);
    if (cmd === 'graph')     return promptModal('Graph Search', 'Entity name (NPC, item, place)', entity => runCommand({ command: 'graph', entity }));
    if (cmd === 'status')    runCommand({ command: 'status' });
    if (cmd === 'journal')   runCommand({ command: 'journal' });
    if (cmd === 'scene')     runCommand({ command: 'scene' });
    if (cmd === 'combat')    runCommand({ command: 'combat', combat: 'toggle' });
    if (cmd === 'retry')     triggerRetry();
    if (cmd === 'undo')      runCommand({ command: 'undo' });
    if (cmd === 'reset')     confirmReset();
    if (cmd === 'fullreset') confirmFullReset();
  });
});

function confirmReset() {
  openConfirmModal(
    'Reset Session Window',
    'Clear the short-term conversation window? Your knowledge graph, scene progress, and character state are preserved.',
    () => runCommand({ command: 'reset' }),
  );
}

function confirmFullReset() {
  openConfirmModal(
    'Full Campaign Reset',
    'Wipe session history, knowledge graph, summaries, scene progress, and live character state? This restarts the campaign from Scene 1.',
    () => runCommand({ command: 'fullreset' }),
  );
}

async function runCommand(body) {
  try {
    const res = await fetch(`/session/${state.sessionId}/command`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) { addSystemMsg(`⚠ ${data.detail}`); return; }
    renderCommandResult(data);
  } catch (err) {
    addSystemMsg(`⚠ Command error: ${err.message}`);
  }
}

function handleRoll(expr) { runCommand({ command: 'roll', expr }); }
function handleRules(topic) { runCommand({ command: 'rules', topic }); }

function renderCommandResult(data) {
  if (data.ui_state) {
    updateSessionHeader(data.ui_state);
  }
  if (data.command === 'status') {
    if (Array.isArray(data.party) && data.party.length > 0) {
      state.partyDetails = data.party;
      renderPartySheet(data.party, state.activeCharacter);
    }
    appendStatusCard(data.data);
  } else if (data.command === 'journal') {
    appendJournalCard(data.data);
  } else if (data.command === 'graph') {
    appendGraphCard(data.entity, data.data);
  } else if (data.command === 'roll') {
    appendRollCard(data.data);
    if (rollToChatToggle && rollToChatToggle.checked && data.data) {
      state.queuedManualRolls.push(data.data);
      renderQueuedRolls();
    }
  } else if (data.command === 'rules') {
    appendInfoCard(`Rules: ${data.topic}`, renderMarkdown(data.data));
  } else if (data.command === 'reset') {
    state.turnHistory = [];
    addSystemMsg('Session window cleared.');
  } else if (data.command === 'undo') {
    if (data.data && data.data.undone) {
      const removed = state.turnHistory.pop();
      if (removed) {
        if (removed.playerEl && removed.playerEl.parentNode) removed.playerEl.parentNode.removeChild(removed.playerEl);
        _clearTurnDmEls(removed);
      }
    }
    addSystemMsg((data.data && data.data.message) || 'Undo complete.');
  } else if (data.command === 'retry') {
    if (data.data && data.data.retried) {
      const last = state.turnHistory[state.turnHistory.length - 1];
      _clearTurnDmEls(last);
      if (Array.isArray(data.data.rolls)) data.data.rolls.forEach(appendRollCard);
      const wrap = appendDmMessage(data.data.response);
      if (last && Array.isArray(last.dmEls) && wrap) last.dmEls.push(wrap);
    } else {
      addSystemMsg((data.data && data.data.message) || 'Nothing to retry.');
    }
  } else if (data.command === 'fullreset') {
    state.turnHistory = [];
    state.queuedManualRolls = [];
    renderQueuedRolls();
    if (chatLog) chatLog.innerHTML = '';
    addSystemMsg('Full reset complete. Knowledge graph wiped.');
    if (state.ws) {
      const oldWs = state.ws;
      state.ws = null;
      oldWs.close();
      connectWs();
    }
  } else if (data.command === 'personality') {
    const p = data.data;
    personalityLabel.textContent = p.name;
    addSystemMsg(`DM personality switched to ${p.name}.`);
    const pData = state.personalities.find(x => x.name === p.name);
    if (pData && state.avatar) state.avatar.switchPersonality(pData);
  } else if (data.command === 'scene') {
    appendSceneCard(data.data);
  } else if (data.command === 'combat') {
    updateSessionHeader({
      narrative_state: data.data.state,
      in_combat: data.data.in_combat,
    });
    addSystemMsg(
      data.data.in_combat
        ? 'Combat mode active — combat and condition rules stay loaded.'
        : 'Combat mode ended — returned to exploration.'
    );
  } else if (data.command === 'party') {
    updateSessionHeader({ active_character: data.data.active_character });
    addSystemMsg(`Active character: ${data.data.active_character}`);
  } else if (['hp', 'slot', 'condition', 'rest', 'loot'].includes(data.command)) {
    addSystemMsg(data.data.message);
  }
}

function appendSceneCard(info) {
  if (!info || !info.total) {
    addSystemMsg('No scene markers found for this campaign.');
    return;
  }
  const heading = `🗺 Scene ${info.number} of ${info.total}: ${info.title}`;
  const items = (info.unlocked_scenes || []).map(s => {
    const mark = s.number === info.number ? ' ◀ current' : '';
    return `<li>${s.number}. ${s.title}${mark}</li>`;
  }).join('');
  const div = document.createElement('div');
  div.className = 'info-card';
  div.innerHTML = `<h3>${heading}</h3><ul style="padding-left:1.2rem;margin-bottom:.6rem">${items}</ul>`;
  if (info.number < info.total) {
    const nextBtn = document.createElement('button');
    nextBtn.className = 'quick-btn';
    nextBtn.textContent = 'Next Scene →';
    nextBtn.addEventListener('click', () => runCommand({ command: 'scene', scene: 'next' }));
    div.appendChild(nextBtn);
  }
  chatLog.appendChild(div);
  scrollToBottom();
}

function appendStatusCard(char) {
  const s = char.ability_scores;
  const maxHp = char.max_hit_points != null ? char.max_hit_points : char.hit_points;
  const tempPart = char.temp_hp > 0 ? ` (+${char.temp_hp} temp)` : '';
  const hpDisplay = char.max_hit_points != null
    ? `${char.hit_points}/${maxHp}${tempPart}`
    : `${char.hit_points}`;
  const slotEntries = char.max_spell_slots || char.spell_slots || {};
  const slotKeys = Object.keys(slotEntries);
  const slotRow = slotKeys.length > 0
    ? `<tr><th>Slots</th><td class="stat-val" colspan="3">${slotKeys.map(k => {
        const cur = (char.spell_slots && char.spell_slots[k] != null) ? char.spell_slots[k] : 0;
        const mx = (char.max_spell_slots && char.max_spell_slots[k] != null) ? char.max_spell_slots[k] : cur;
        return `${k}: ${cur}/${mx}`;
      }).join(', ')}</td></tr>`
    : '';
  const condRow = Array.isArray(char.conditions)
    ? `<tr><th>Conditions</th><td class="stat-val">${char.conditions.length ? char.conditions.join(', ') : 'None'}</td>
           <th>Gold</th><td class="stat-val">${char.gold != null ? char.gold : 0} gp</td></tr>`
    : '';
  const items = Array.isArray(char.inventory) && char.inventory.length
    ? char.inventory
    : (Array.isArray(char.equipment) ? char.equipment.map(e => e.item || e.name || '').filter(Boolean) : []);
  const invBlock = items.length
    ? `<div style="margin-top:.5rem;font-size:.85rem;color:var(--text-dim)"><strong>Inventory:</strong> ${items.join(', ')}</div>`
    : '';
  const notesBlock = Array.isArray(char.notes) && char.notes.length
    ? `<div style="margin-top:.35rem;font-size:.85rem;color:var(--text-dim)"><strong>Notes:</strong> ${char.notes.join(' | ')}</div>`
    : '';
  const div = document.createElement('div');
  div.className = 'info-card';
  div.innerHTML = `
    <h3>⚔ ${char.name}</h3>
    <table>
      <tr><th>Race</th><td class="stat-val">${char.race}</td>
          <th>Class</th><td class="stat-val">${char.character_class}${char.subclass ? ' (' + char.subclass + ')' : ''} ${char.level}</td></tr>
      <tr><th>HP</th><td class="stat-val">${hpDisplay}</td>
          <th>AC</th><td class="stat-val">${char.armor_class}</td></tr>
      <tr><th>Speed</th><td class="stat-val">${char.speed} ft</td>
          <th>Prof</th><td class="stat-val">+${char.proficiency_bonus}</td></tr>
      ${slotRow}
      ${condRow}
    </table>
    <div style="margin-top:.5rem;display:flex;gap:.6rem;flex-wrap:wrap">
      ${['STR','DEX','CON','INT','WIS','CHA'].map((ab, i) => {
        const val = [s.strength,s.dexterity,s.constitution,s.intelligence,s.wisdom,s.charisma][i];
        return `<div style="text-align:center">
          <div style="font-size:.7rem;color:var(--text-dim)">${ab}</div>
          <div style="font-size:1rem;color:var(--text-heading);font-weight:600">${val}</div>
        </div>`;
      }).join('')}
    </div>
    ${invBlock}
    ${notesBlock}
  `;
  chatLog.appendChild(div);
  scrollToBottom();
}

function appendJournalCard(entities) {
  if (!entities || entities.length === 0) {
    addSystemMsg('No entities in the knowledge graph yet.');
    return;
  }
  const rows = entities.map(e =>
    `<tr><td style="color:var(--text-heading);font-weight:600">${e.name}</td>
         <td style="color:var(--text-dim)">${e.summary || '—'}</td></tr>`
  ).join('');
  appendInfoCard('📜 Journal', `<table style="width:100%">${rows}</table>`);
}

function appendGraphCard(entity, results) {
  if (!results || results.length === 0) {
    addSystemMsg(`No facts found for "${entity}".`);
    return;
  }
  const facts = results.map(r => `<li>${r.fact}</li>`).join('');
  appendInfoCard(`Graph: ${entity}`, `<ul style="padding-left:1.2rem">${facts}</ul>`);
}

function appendInfoCard(title, htmlContent) {
  const div = document.createElement('div');
  div.className = 'info-card';
  div.innerHTML = `<h3>${title}</h3>${htmlContent}`;
  chatLog.appendChild(div);
  scrollToBottom();
}

/* ═══════════════════════════════════════════════════════════════
   PERSONALITY SWITCH MODAL
═══════════════════════════════════════════════════════════════ */
if (switchBtn) switchBtn.addEventListener('click', () => {
  buildPersonalityGrid(modalGrid, state.personalities, (p) => {
    modalGrid.querySelectorAll('.p-card').forEach(el =>
      el.classList.toggle('selected', el.dataset.name === p.name)
    );
    runCommand({ command: 'personality', personality: p.name });
    personalityModal.classList.add('hidden');
  });
  const cur = modalGrid.querySelector(`[data-name="${personalityLabel.textContent}"]`);
  if (cur) cur.classList.add('selected');
  personalityModal.classList.remove('hidden');
});
if (modalCancel) modalCancel.addEventListener('click', () => personalityModal.classList.add('hidden'));
if (personalityModal) personalityModal.addEventListener('click', e => {
  if (e.target === personalityModal) personalityModal.classList.add('hidden');
});

/* ═══════════════════════════════════════════════════════════════
   INPUT MODAL (roll / rules prompt)
═══════════════════════════════════════════════════════════════ */
let _inputModalCallback = null;

function promptModal(title, placeholder, callback) {
  inputModalTitle.textContent = title;
  inputModalField.value = '';
  inputModalField.placeholder = placeholder;
  _inputModalCallback = callback;
  inputModal.classList.remove('hidden');
  inputModalField.focus();
}

function submitInputModal() {
  const val = inputModalField.value.trim();
  if (val && _inputModalCallback) _inputModalCallback(val);
  inputModal.classList.add('hidden');
  _inputModalCallback = null;
}

if (inputModalConfirm) inputModalConfirm.addEventListener('click', submitInputModal);
if (inputModalCancel) inputModalCancel.addEventListener('click', () => { inputModal.classList.add('hidden'); _inputModalCallback = null; });
if (inputModalField) inputModalField.addEventListener('keydown', e => { if (e.key === 'Enter') submitInputModal(); });
if (inputModal) inputModal.addEventListener('click', e => { if (e.target === inputModal) { inputModal.classList.add('hidden'); _inputModalCallback = null; } });

let _confirmCallback = null;

function openConfirmModal(title, message, onConfirm) {
  if (!confirmModalEl) {
    if (onConfirm) onConfirm();
    return;
  }
  confirmTitleEl.textContent = title;
  confirmMessageEl.textContent = message;
  _confirmCallback = onConfirm;
  confirmModalEl.classList.remove('hidden');
}

function closeConfirmModal() {
  if (confirmModalEl) confirmModalEl.classList.add('hidden');
  _confirmCallback = null;
}

if (confirmCancelBtn) confirmCancelBtn.addEventListener('click', closeConfirmModal);
if (confirmOkBtn) confirmOkBtn.addEventListener('click', () => {
  const cb = _confirmCallback;
  closeConfirmModal();
  if (cb) cb();
});
if (confirmModalEl) confirmModalEl.addEventListener('click', e => {
  if (e.target === confirmModalEl) closeConfirmModal();
});

/* ═══════════════════════════════════════════════════════════════
   SCENE IMAGE (Phase 13 hook)
═══════════════════════════════════════════════════════════════ */
function showSceneImage(url, caption) {
  if (sceneImageWrap) sceneImageWrap.classList.remove('hidden');
  sceneImage.classList.remove('visible');
  sceneImage.onload = () => sceneImage.classList.add('visible');
  sceneImage.src = url;
  imageCaption.textContent = caption;
}

/* ═══════════════════════════════════════════════════════════════
   MINIMAL MARKDOWN RENDERER
   Handles the subset produced by the DM: bold, italic, headers,
   unordered lists, horizontal rules, paragraphs.
═══════════════════════════════════════════════════════════════ */
function formatInlineMarkdown(line) {
  return line
    .replace(/\*\*\*(.+?)\*\*\*/g, '<strong><em>$1</em></strong>')
    .replace(/\*\*(.+?)\*\*/g,     '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g,         '<em>$1</em>')
    .replace(/_(.+?)_/g,           '<em>$1</em>')
    .replace(/`([^`]+)`/g,         '<code>$1</code>');
}

function renderMarkdown(text) {
  const escaped = String(text == null ? '' : text)
    .replace(/\r\n/g, '\n')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');

  const lines = escaped.split('\n');
  const out = [];
  let mode = null; // 'p' | 'ul' | 'ol' | null
  let buf = [];

  const flush = () => {
    if (!mode || buf.length === 0) {
      mode = null;
      buf = [];
      return;
    }
    if (mode === 'p') {
      out.push('<p>' + buf.map(formatInlineMarkdown).join('<br>') + '</p>');
    } else if (mode === 'ul') {
      out.push('<ul>' + buf.map(item => '<li>' + formatInlineMarkdown(item) + '</li>').join('') + '</ul>');
    } else if (mode === 'ol') {
      out.push('<ol>' + buf.map(item => '<li>' + formatInlineMarkdown(item) + '</li>').join('') + '</ol>');
    }
    mode = null;
    buf = [];
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flush();
      continue;
    }
    const hMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (hMatch) {
      flush();
      const lvl = hMatch[1].length;
      out.push(`<h${lvl}>${formatInlineMarkdown(hMatch[2])}</h${lvl}>`);
      continue;
    }
    if (/^---+$/.test(trimmed)) {
      flush();
      out.push('<hr>');
      continue;
    }
    const ulMatch = trimmed.match(/^[*-]\s+(.+)$/);
    if (ulMatch) {
      if (mode !== 'ul') flush();
      mode = 'ul';
      buf.push(ulMatch[1]);
      continue;
    }
    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (mode !== 'ol') flush();
      mode = 'ol';
      buf.push(olMatch[1]);
      continue;
    }
    if (mode !== 'p') flush();
    mode = 'p';
    buf.push(rawLine);
  }
  flush();

  return out.join('\n');
}

/* ═══════════════════════════════════════════════════════════════
   THREE.JS DM AVATAR
   A small procedural blocky figure whose colour scheme reflects
   the active DM personality.  Slow idle bounce via GSAP.
═══════════════════════════════════════════════════════════════ */

// Personality → [headHue, bodyHue] in HSL degrees
const PERSONALITY_COLORS = {
  'The Sage':        [45,  200],   // amber head, cool blue body
  'The Chronicler':  [210, 230],   // navy head, deep blue body
  'The Bard':        [280, 300],   // violet head, purple body
  'The Tactician':   [200, 210],   // steel blue head + body
  'The Warden':      [0,   15],    // crimson head, dark red body
  'The Mentor':      [150, 160],   // teal head, green body
};

function hsl(h, s, l) {
  return new THREE.Color(`hsl(${h}, ${s}%, ${l}%)`);
}

class DmAvatar {
  constructor(canvas, personalityData) {
    this._canvas = canvas;
    this._params = { y: 0, ry: 0, armRot: 0 };
    this._arms = [];
    this._gsapTween = null;

    this._initScene();
    this._buildFigure(personalityData);
    this._startAnimation();
  }

  _initScene() {
    const w = this._canvas.offsetWidth  || 180;
    const h = this._canvas.offsetHeight || 200;

    this._scene = new THREE.Scene();
    this._scene.background = new THREE.Color('#0d0d14');

    this._camera = new THREE.PerspectiveCamera(50, w / h, 0.1, 100);
    this._camera.position.set(0, 0.5, 5.5);

    this._renderer = new THREE.WebGLRenderer({ canvas: this._canvas, antialias: true });
    this._renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this._renderer.setSize(w, h);

    // Lights
    const ambient = new THREE.AmbientLight(0x9090c0, 0.6);
    this._scene.add(ambient);
    const sun = new THREE.DirectionalLight(0xffffff, 1.2);
    sun.position.set(3, 5, 4);
    this._scene.add(sun);
  }

  _buildFigure(personalityData) {
    // Remove old figure if switching
    if (this._group) this._scene.remove(this._group);
    this._arms = [];
    this._group = new THREE.Group();
    this._scene.add(this._group);

    const name = personalityData ? personalityData.name : 'The Sage';
    const [hh, bh] = PERSONALITY_COLORS[name] || [45, 200];

    const headMat = new THREE.MeshLambertMaterial({ color: hsl(hh, 55, 45) });
    const bodyMat = new THREE.MeshLambertMaterial({ color: hsl(bh, 60, 38) });
    const eyeMat  = new THREE.MeshLambertMaterial({ color: hsl(hh, 20, 15) });

    const deg = d => d * Math.PI / 180;

    // Body
    const bodyGroup = new THREE.Group();
    const body = new THREE.Mesh(new THREE.BoxGeometry(1, 1.4, 0.75), bodyMat);
    bodyGroup.add(body);
    this._group.add(bodyGroup);

    // Head
    this._headGroup = new THREE.Group();
    const head = new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.1, 1.0), headMat);
    this._headGroup.add(head);
    this._headGroup.position.y = 1.35;
    this._group.add(this._headGroup);

    // Eyes
    const eyeGeo = new THREE.SphereGeometry(0.1, 8, 6);
    const eyesGroup = new THREE.Group();
    eyesGroup.position.z = 0.5;
    eyesGroup.position.y = 0.08;
    for (let i = 0; i < 2; i++) {
      const eye = new THREE.Mesh(eyeGeo, eyeMat);
      eye.position.x = (i === 0 ? 1 : -1) * 0.27;
      eyesGroup.add(eye);
    }
    this._headGroup.add(eyesGroup);

    // Arms
    const armH = 0.9;
    const armGeo = new THREE.BoxGeometry(0.22, armH, 0.22);
    for (let i = 0; i < 2; i++) {
      const m = i === 0 ? 1 : -1;
      const ag = new THREE.Group();
      const arm = new THREE.Mesh(armGeo, bodyMat);
      arm.position.y = -armH * 0.5;
      ag.add(arm);
      ag.position.set(m * 0.7, 0.55, 0);
      ag.rotation.z = deg(18 * m);
      bodyGroup.add(ag);
      this._arms.push(ag);
    }

    // Legs
    const legGeo = new THREE.BoxGeometry(0.28, 0.55, 0.3);
    for (let i = 0; i < 2; i++) {
      const m = i === 0 ? 1 : -1;
      const leg = new THREE.Mesh(legGeo, bodyMat);
      leg.position.set(m * 0.25, -1.1, 0);
      bodyGroup.add(leg);
    }

    // Center figure
    this._group.position.y = -0.3;
  }

  _startAnimation() {
    if (this._gsapTween) this._gsapTween.kill();

    const hasGsap = typeof gsap !== 'undefined' && gsap && typeof gsap.timeline === 'function';
    if (hasGsap) {
      // Gentle idle: bob up/down + slow y-rotation + arm sway
      this._gsapTween = gsap.timeline({ repeat: -1, yoyo: true });
      this._gsapTween.to(this._params, {
        y: 0.18,
        armRot: 0.22,
        duration: 1.4,
        ease: 'sine.inOut',
      });

      gsap.to(this._params, {
        ry: Math.PI * 2,
        duration: 22,
        repeat: -1,
        ease: 'none',
      });
    }

    const startTime = typeof performance !== 'undefined' ? performance.now() : Date.now();
    // Render loop
    const tick = () => {
      this._rafId = requestAnimationFrame(tick);
      if (!hasGsap) {
        const t = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - startTime) / 1000;
        this._params.y = Math.sin(t * 2.2) * 0.09 + 0.09;
        this._params.armRot = (Math.sin(t * 2.2) * 0.5 + 0.5) * 0.22;
        this._params.ry = (t * Math.PI * 2) / 22;
      }
      this._group.position.y = this._params.y - 0.3;
      this._group.rotation.y = this._params.ry;
      for (let i = 0; i < this._arms.length; i++) {
        const m = i === 0 ? 1 : -1;
        this._arms[i].rotation.z = (0.314 + this._params.armRot) * m;
      }
      this._renderer.render(this._scene, this._camera);
    };
    tick();
  }

  switchPersonality(personalityData) {
    this._buildFigure(personalityData);
  }

  destroy() {
    if (this._rafId != null) cancelAnimationFrame(this._rafId);
    if (this._gsapTween) this._gsapTween.kill();
    if (this._renderer && typeof this._renderer.dispose === 'function') this._renderer.dispose();
  }
}

class FallbackAvatar {
  constructor(canvas, personalityData) {
    this._canvas = canvas;
    this._fallbackEl = $('avatar-fallback');
    this.switchPersonality(personalityData);
  }

  switchPersonality(personalityData) {
    const name = personalityData && personalityData.name ? personalityData.name : 'The Sage';
    const [hh, bh] = PERSONALITY_COLORS[name] || [45, 200];
    const initials = name.replace(/^The\s+/i, '').slice(0, 2).toUpperCase() || 'DM';
    const ctx = this._canvas && typeof this._canvas.getContext === 'function'
      ? this._canvas.getContext('2d')
      : null;

    if (ctx) {
      if (this._canvas.classList) this._canvas.classList.remove('hidden');
      if (this._fallbackEl && this._fallbackEl.classList) this._fallbackEl.classList.add('hidden');
      const w = this._canvas.offsetWidth || 180;
      const h = this._canvas.offsetHeight || 200;
      this._canvas.width = w;
      this._canvas.height = h;
      ctx.clearRect(0, 0, w, h);
      const grad = ctx.createRadialGradient(w / 2, h / 2 - 10, 12, w / 2, h / 2, w * 0.65);
      grad.addColorStop(0, `hsl(${hh}, 50%, 36%)`);
      grad.addColorStop(1, `hsl(${bh}, 45%, 10%)`);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
      ctx.beginPath();
      ctx.arc(w / 2, h / 2, 48, 0, Math.PI * 2);
      ctx.fillStyle = `hsl(${bh}, 45%, 18%)`;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = `hsl(${hh}, 65%, 55%)`;
      ctx.stroke();
      ctx.fillStyle = `hsl(${hh}, 80%, 78%)`;
      ctx.font = '600 32px Georgia, serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(initials, w / 2, h / 2);
    } else if (this._fallbackEl) {
      if (this._canvas && this._canvas.classList) this._canvas.classList.add('hidden');
      if (this._fallbackEl.classList) this._fallbackEl.classList.remove('hidden');
      this._fallbackEl.textContent = initials;
      this._fallbackEl.title = name;
      this._fallbackEl.style.background = `radial-gradient(circle at 50% 40%, hsl(${hh}, 45%, 32%), hsl(${bh}, 45%, 10%))`;
    }
  }

  destroy() {}
}

function createDmAvatar(canvas, personalityData) {
  if (typeof THREE !== 'undefined' && THREE && canvas) {
    try {
      return new DmAvatar(canvas, personalityData);
    } catch (_err) {
      // Fall through cleanly when WebGL or CDN animation libraries are unavailable.
    }
  }
  return new FallbackAvatar(canvas, personalityData);
}

/* ═══════════════════════════════════════════════════════════════
   BOOT
═══════════════════════════════════════════════════════════════ */
if (_hasDom && setupScreen) {
  init().catch(err => {
    if (setupError) {
      setupError.textContent = `Failed to load: ${err.message}`;
      setupError.classList.remove('hidden');
    }
  });
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    state,
    escapeHtml,
    renderMarkdown,
    renderPartySheet,
    createDmAvatar,
    FallbackAvatar,
    DmAvatar,
    sendMessage,
    finishStreaming,
    handleRollRequest,
    showThinkingIndicator,
    hideThinkingIndicator,
  };
}
