/**
 * Personal Dungeon Master — Web Frontend Entrypoint (ES module).
 *
 * Composes local modules under ./js/ with zero external dependencies:
 *  - markdown.js     — HTML escaping & minimal Markdown rendering
 *  - avatar.js       — local 2D canvas DM crest & fallback avatar
 *  - party_sheet.js  — live Character/Party sheet & controls
 *  - chat.js         — WebSocket chat, streaming, roll prompts, slash commands
 *  - commands.js     — REST commands, info cards, modals, quick controls
 */

import { DmAvatar, FallbackAvatar, createDmAvatar } from './js/avatar.js';
import { createChatController } from './js/chat.js';
import { createCommandController } from './js/commands.js';
import { escapeHtml, renderMarkdown } from './js/markdown.js';
import { renderPartySheet as renderPartySheetView } from './js/party_sheet.js';

/* ═══════════════════════════════════════════════════════════════
   STATE & DOM REFS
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

const _hasDom = typeof document !== 'undefined' && typeof document.getElementById === 'function';
const $ = id => (_hasDom ? document.getElementById(id) : null);

const dom = {
  setupScreen:       $('setup-screen'),
  gameScreen:        $('game-screen'),
  campaignSelect:    $('campaign-select'),
  personalityGrid:   $('personality-grid'),
  startBtn:          $('start-btn'),
  startBtnText:      $('start-btn-text'),
  startSpinner:      $('start-spinner'),
  setupError:        $('setup-error'),
  chatLog:           $('chat-log'),
  playerInput:       $('player-input'),
  sendBtn:           $('send-btn'),
  interruptBtn:      $('interrupt-btn'),
  personalityLabel:  $('personality-label'),
  switchBtn:         $('switch-personality-btn'),
  sceneImage:        $('scene-image'),
  sceneImageWrap:    $('scene-image-wrap'),
  imageCaption:      $('image-caption'),
  partySwitcher:     $('party-switcher'),
  activeCharSheet:   $('active-char-sheet'),
  toggleSidebarBtn:  $('toggle-sidebar-btn'),
  queuedRollsBar:    $('queued-rolls-bar'),
  rollToChatToggle:  $('roll-to-chat-toggle'),
  sidebarDiceExpr:   $('sidebar-dice-expr'),
  sidebarDiceBtn:    $('sidebar-dice-roll-btn'),
  chatHeader:        $('chat-header'),
  modeBadge:         $('mode-badge'),
  activeCharBadge:   $('active-character-badge'),
  memoryHealthBadge: $('memory-health-badge'),
  personalityModal:  $('personality-modal'),
  modalGrid:         $('modal-personality-grid'),
  modalCancel:       $('modal-cancel'),
  inputModal:        $('input-modal'),
  inputModalTitle:   $('input-modal-title'),
  inputModalField:   $('input-modal-field'),
  inputModalCancel:  $('input-modal-cancel'),
  inputModalConfirm: $('input-modal-confirm'),
  confirmModalEl:    $('confirm-modal'),
  confirmTitleEl:    $('confirm-modal-title'),
  confirmMessageEl:  $('confirm-modal-message'),
  confirmCancelBtn:  $('confirm-modal-cancel'),
  confirmOkBtn:      $('confirm-modal-ok'),
};

/* ═══════════════════════════════════════════════════════════════
   CONTROLLERS & SHARED UI HELPERS
═══════════════════════════════════════════════════════════════ */
let commands;
let chat;

function showSceneImage(url, caption) {
  if (dom.sceneImageWrap) dom.sceneImageWrap.classList.remove('hidden');
  dom.sceneImage.classList.remove('visible');
  dom.sceneImage.onload = () => dom.sceneImage.classList.add('visible');
  dom.sceneImage.src = url;
  dom.imageCaption.textContent = caption;
}

function updateMemoryHealth(health, showMessages = true) {
  if (!health) return;
  if (dom.memoryHealthBadge) {
    dom.memoryHealthBadge.classList.toggle('hidden', !health.degraded);
    if (health.degraded && Array.isArray(health.warnings) && health.warnings.length > 0) {
      dom.memoryHealthBadge.title = health.warnings.join(' | ');
    }
  }
  if (showMessages && Array.isArray(health.warnings)) {
    health.warnings.forEach(w => chat.addSystemMsg(`⚠ ${w}`));
  }
}

function renderPartySheet(partyDetails, activeName) {
  renderPartySheetView(partyDetails, activeName, {
    partySwitcher: dom.partySwitcher,
    activeCharSheet: dom.activeCharSheet,
    onCommand: body => commands.runCommand(body),
    onPromptModal: (title, placeholder, cb) => commands.promptModal(title, placeholder, cb),
  });
}

function updateSessionHeader(info) {
  if (!info) return;
  if (dom.modeBadge && info.narrative_state) {
    const mode = String(info.narrative_state).toUpperCase();
    dom.modeBadge.textContent = mode;
    dom.modeBadge.classList.toggle('status-badge--combat', mode === 'COMBAT');
  }
  if (info.active_character) {
    state.activeCharacter = info.active_character;
    if (dom.activeCharBadge) {
      dom.activeCharBadge.textContent = info.active_character;
      dom.activeCharBadge.classList.remove('hidden');
    }
  }
  if (Array.isArray(info.party_details) && info.party_details.length > 0) {
    state.partyDetails = info.party_details;
    renderPartySheet(state.partyDetails, state.activeCharacter);
  }
}

function handleSwitchPersonality(personality) {
  if (dom.personalityLabel) dom.personalityLabel.textContent = personality.name;
  chat.addSystemMsg(`DM personality switched to ${personality.name}.`);
  const pData = state.personalities.find(x => x.name === personality.name);
  if (pData && state.avatar) state.avatar.switchPersonality(pData);
}

chat = createChatController({
  state,
  dom,
  onCommand: body => commands.runCommand(body),
  onSessionHeader: updateSessionHeader,
  onMemoryHealth: updateMemoryHealth,
  onSceneImage: showSceneImage,
  onConfirmReset: () => commands.confirmReset(),
  onConfirmFullReset: () => commands.confirmFullReset(),
});

commands = createCommandController({
  state,
  dom,
  chat,
  onSessionHeader: updateSessionHeader,
  onMemoryHealth: updateMemoryHealth,
  onRenderPartySheet: renderPartySheet,
  onSwitchPersonality: handleSwitchPersonality,
});

chat.bindEvents();
commands.bindEvents();

/* ═══════════════════════════════════════════════════════════════
   SETUP SCREEN & PERSONALITY MODAL
═══════════════════════════════════════════════════════════════ */
function buildPersonalityGrid(container, personalities, onSelect) {
  container.innerHTML = personalities.map(p => `
    <div class="p-card" data-name="${p.name}" title="${p.description}">
      <div class="p-name">${p.name}</div>
      <div class="p-meta">${p.tone} · ${p.verbosity}</div>
    </div>
  `).join('');
  container.querySelectorAll('.p-card').forEach(card => {
    card.addEventListener('click', () => {
      const p = personalities.find(x => x.name === card.dataset.name);
      if (p) onSelect(p);
    });
  });
}

async function init() {
  const [campaigns, personalities] = await Promise.all([
    fetch('/campaigns').then(r => r.json()),
    fetch('/personalities').then(r => r.json()),
  ]);

  state.personalities = personalities;

  dom.campaignSelect.innerHTML = campaigns.map(c =>
    `<option value="${c.name}">${c.name}</option>`
  ).join('');
  if (campaigns.length > 0) dom.startBtn.disabled = false;

  buildPersonalityGrid(dom.personalityGrid, personalities, (p) => {
    state.selectedPersonality = p.name;
    document.querySelectorAll('#personality-grid .p-card').forEach(el => {
      el.classList.toggle('selected', el.dataset.name === p.name);
    });
  });

  const defaultCard = dom.personalityGrid.querySelector('[data-name="The Sage"]');
  if (defaultCard) defaultCard.classList.add('selected');
}

if (dom.startBtn) {
  dom.startBtn.addEventListener('click', async () => {
    const campaign = dom.campaignSelect.value;
    if (!campaign) return;

    dom.startBtn.disabled = true;
    dom.startBtnText.textContent = 'Loading…';
    dom.startSpinner.classList.remove('hidden');
    dom.setupError.classList.add('hidden');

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

      dom.setupScreen.classList.add('hidden');
      dom.gameScreen.classList.remove('hidden');
      if (dom.chatHeader) dom.chatHeader.classList.remove('hidden');
      updateSessionHeader(data);
      updateMemoryHealth(data.memory_health, false);

      const pData = state.personalities.find(p => p.name === data.personality);
      dom.personalityLabel.textContent = data.personality;
      state.avatar = createDmAvatar($('dm-canvas'), pData || state.personalities[0], $('avatar-fallback'));

      chat.connectWs();
    } catch (err) {
      dom.setupError.textContent = `Error: ${err.message}`;
      dom.setupError.classList.remove('hidden');
      dom.startBtn.disabled = false;
      dom.startBtnText.textContent = 'Begin Adventure';
      dom.startSpinner.classList.add('hidden');
    }
  });
}

if (dom.toggleSidebarBtn && dom.gameScreen) {
  dom.toggleSidebarBtn.addEventListener('click', () => {
    dom.gameScreen.classList.toggle('sidebar-collapsed');
  });
}

if (dom.switchBtn) {
  dom.switchBtn.addEventListener('click', () => {
    buildPersonalityGrid(dom.modalGrid, state.personalities, (p) => {
      dom.modalGrid.querySelectorAll('.p-card').forEach(el =>
        el.classList.toggle('selected', el.dataset.name === p.name)
      );
      commands.runCommand({ command: 'personality', personality: p.name });
      dom.personalityModal.classList.add('hidden');
    });
    const cur = dom.modalGrid.querySelector(`[data-name="${dom.personalityLabel.textContent}"]`);
    if (cur) cur.classList.add('selected');
    dom.personalityModal.classList.remove('hidden');
  });
}
if (dom.modalCancel) {
  dom.modalCancel.addEventListener('click', () => dom.personalityModal.classList.add('hidden'));
}
if (dom.personalityModal) {
  dom.personalityModal.addEventListener('click', e => {
    if (e.target === dom.personalityModal) dom.personalityModal.classList.add('hidden');
  });
}

/* ═══════════════════════════════════════════════════════════════
   BOOT
═══════════════════════════════════════════════════════════════ */
if (_hasDom && dom.setupScreen) {
  init().catch(err => {
    if (dom.setupError) {
      dom.setupError.textContent = `Failed to load: ${err.message}`;
      dom.setupError.classList.remove('hidden');
    }
  });
}

const {
  sendMessage,
  finishStreaming,
  handleRollRequest,
  showThinkingIndicator,
  hideThinkingIndicator,
  handleServerMsg,
} = chat;

const { renderCommandResult } = commands;

export {
  state,
  escapeHtml,
  renderMarkdown,
  renderPartySheet,
  renderCommandResult,
  createDmAvatar,
  FallbackAvatar,
  DmAvatar,
  sendMessage,
  finishStreaming,
  handleRollRequest,
  showThinkingIndicator,
  hideThinkingIndicator,
  handleServerMsg,
  updateSessionHeader,
  updateMemoryHealth,
};
