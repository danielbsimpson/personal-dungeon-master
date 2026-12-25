/**
 * WebSocket chat lifecycle, token streaming, two-phase dice prompt cards,
 * chat log rendering, player input handling, slash commands, and queued rolls.
 */

import { escapeHtml, renderMarkdown } from './markdown.js';

export function createChatController({
  state,
  dom,
  onCommand,
  onSessionHeader,
  onMemoryHealth,
  onSceneImage,
  onConfirmReset,
  onConfirmFullReset,
}) {
  const { chatLog, playerInput, sendBtn, interruptBtn, queuedRollsBar } = dom;

  function scrollToBottom() {
    if (chatLog) chatLog.scrollTop = chatLog.scrollHeight;
  }

  function clearTurnDmEls(turn) {
    if (!turn || !Array.isArray(turn.dmEls)) return;
    turn.dmEls.forEach(el => {
      if (el && el.parentNode) el.parentNode.removeChild(el);
    });
    turn.dmEls = [];
  }

  function autoResizeInput() {
    if (!playerInput || !playerInput.style) return;
    playerInput.style.height = 'auto';
    const next = Math.min(playerInput.scrollHeight || 40, 160);
    playerInput.style.height = `${next}px`;
  }

  function resetPlayerInput() {
    if (playerInput) playerInput.value = '';
    autoResizeInput();
  }

  function setInputEnabled(enabled) {
    if (playerInput) playerInput.disabled = !enabled;
    if (sendBtn) sendBtn.disabled = !enabled;
    if (typeof document !== 'undefined' && typeof document.querySelectorAll === 'function') {
      document.querySelectorAll('.quick-btn[data-cmd="retry"], .quick-btn[data-cmd="undo"]').forEach(btn => {
        btn.disabled = !enabled;
      });
    }
    if (enabled && playerInput && typeof playerInput.focus === 'function') playerInput.focus();
  }

  function addSystemMsg(text) {
    if (!chatLog) return;
    const div = document.createElement('div');
    div.className = 'msg-system';
    div.textContent = text;
    chatLog.appendChild(div);
    scrollToBottom();
  }

  function appendDmMessage(text, opening = false, label = 'Dungeon Master') {
    if (!chatLog) return null;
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
    if (!chatLog) return;
    const wrap = document.createElement('div');
    wrap.innerHTML = '<div class="msg-label" style="text-align:right">You</div>';
    const bubble = document.createElement('div');
    bubble.className = 'msg-player';
    bubble.textContent = text;
    wrap.appendChild(bubble);
    chatLog.appendChild(wrap);
    state.turnHistory.push({ playerEl: wrap, dmEls: [] });
    scrollToBottom();
  }

  function appendRollCard(result) {
    if (!chatLog) return;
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
        clearTurnDmEls(state.turnHistory[state.turnHistory.length - 1]);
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
        onSceneImage(msg.url, msg.caption || '');
        break;

      case 'memory_status':
        onMemoryHealth(msg, true);
        break;

      case 'state':
        onSessionHeader(msg);
        break;
    }
  }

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

  function reconnectWs() {
    if (state.ws) {
      const oldWs = state.ws;
      state.ws = null;
      oldWs.close();
      connectWs();
    }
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

  function sendMessage() {
    if (!playerInput) return;
    const text = playerInput.value.trim();
    if (!text || state.streaming || state.pending || state.awaitingRoll) return;
    if (/^\/undo$/i.test(text)) {
      resetPlayerInput();
      onCommand({ command: 'undo' });
      return;
    }
    if (/^\/retry$/i.test(text)) {
      resetPlayerInput();
      triggerRetry();
      return;
    }
    if (/^\/graph\s+(.+)$/i.test(text)) {
      const entity = text.slice(6).trim();
      resetPlayerInput();
      onCommand({ command: 'graph', entity });
      return;
    }
    if (/^\/party(?:\s+.*)?$/i.test(text)) {
      const arg = text.slice(6).trim();
      resetPlayerInput();
      onCommand({ command: 'party', party: arg || null });
      return;
    }
    if (/^\/reset$/i.test(text)) {
      resetPlayerInput();
      onConfirmReset();
      return;
    }
    if (/^\/fullreset$/i.test(text)) {
      resetPlayerInput();
      onConfirmFullReset();
      return;
    }
    if (/^\/combat(?:\s+.*)?$/i.test(text)) {
      const arg = text.slice(7).trim();
      onCommand({ command: 'combat', combat: arg || 'toggle' });
      resetPlayerInput();
      return;
    }
    const stateCmdMatch = text.match(/^\/(hp|slot|condition|rest|loot)(?:\s+(.*))?$/i);
    if (stateCmdMatch) {
      const cmd = stateCmdMatch[1].toLowerCase();
      const arg = (stateCmdMatch[2] || '').trim();
      onCommand({ command: cmd, [cmd]: arg });
      resetPlayerInput();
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
    resetPlayerInput();
  }

  function bindEvents() {
    if (sendBtn) sendBtn.addEventListener('click', sendMessage);
    if (playerInput) {
      playerInput.addEventListener('input', autoResizeInput);
      playerInput.addEventListener('keydown', e => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          sendMessage();
        }
      });
    }
    if (interruptBtn) {
      interruptBtn.addEventListener('click', () => {
        sendWs({ type: 'interrupt' });
      });
    }
  }

  return {
    connectWs,
    reconnectWs,
    isWsOpen,
    sendWs,
    handleServerMsg,
    clearTurnDmEls,
    showThinkingIndicator,
    hideThinkingIndicator,
    disableOpenRollPrompts,
    beginStreaming,
    appendToken,
    finishStreaming,
    handleRollRequest,
    appendDmMessage,
    appendPlayerMessage,
    appendRollCard,
    addSystemMsg,
    scrollToBottom,
    autoResizeInput,
    renderQueuedRolls,
    sendMessage,
    triggerRetry,
    setInputEnabled,
    bindEvents,
  };
}
