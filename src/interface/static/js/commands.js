/**
 * REST command execution, command-result info cards, modals, and quick buttons.
 */

import { renderMarkdown } from './markdown.js';

export function createCommandController({
  state,
  dom,
  chat,
  onSessionHeader,
  onMemoryHealth,
  onRenderPartySheet,
  onSwitchPersonality,
}) {
  const {
    chatLog,
    rollToChatToggle,
    sidebarDiceExpr,
    sidebarDiceBtn,
    inputModal,
    inputModalTitle,
    inputModalField,
    inputModalCancel,
    inputModalConfirm,
    confirmModalEl,
    confirmTitleEl,
    confirmMessageEl,
    confirmCancelBtn,
    confirmOkBtn,
  } = dom;

  let _inputModalCallback = null;
  let _confirmCallback = null;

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
      if (!res.ok) {
        chat.addSystemMsg(`⚠ ${data.detail}`);
        return;
      }
      renderCommandResult(data);
    } catch (err) {
      chat.addSystemMsg(`⚠ Command error: ${err.message}`);
    }
  }

  function handleRoll(expr) {
    runCommand({ command: 'roll', expr });
  }

  function handleRules(topic) {
    runCommand({ command: 'rules', topic });
  }

  function appendInfoCard(title, htmlContent) {
    if (!chatLog) return;
    const div = document.createElement('div');
    div.className = 'info-card';
    div.innerHTML = `<h3>${title}</h3>${htmlContent}`;
    chatLog.appendChild(div);
    chat.scrollToBottom();
  }

  function appendSceneCard(info) {
    if (!info || !info.total) {
      chat.addSystemMsg('No scene markers found for this campaign.');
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
    chat.scrollToBottom();
  }

  function appendStatusCard(char) {
    if (!chatLog) return;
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
    chat.scrollToBottom();
  }

  function appendJournalCard(entities) {
    if (!entities || entities.length === 0) {
      chat.addSystemMsg('No entities in the knowledge graph yet.');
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
      chat.addSystemMsg(`No facts found for "${entity}".`);
      return;
    }
    const facts = results.map(r => `<li>${r.fact}</li>`).join('');
    appendInfoCard(`Graph: ${entity}`, `<ul style="padding-left:1.2rem">${facts}</ul>`);
  }

  function renderCommandResult(data) {
    if (data.ui_state) {
      onSessionHeader(data.ui_state);
    }
    if (data.memory_health) {
      onMemoryHealth(data.memory_health, true);
    }
    if (data.command === 'status') {
      if (Array.isArray(data.party) && data.party.length > 0) {
        state.partyDetails = data.party;
        onRenderPartySheet(data.party, state.activeCharacter);
      }
      appendStatusCard(data.data);
    } else if (data.command === 'journal') {
      appendJournalCard(data.data);
    } else if (data.command === 'graph') {
      appendGraphCard(data.entity, data.data);
    } else if (data.command === 'roll') {
      chat.appendRollCard(data.data);
      if (rollToChatToggle && rollToChatToggle.checked && data.data) {
        state.queuedManualRolls.push(data.data);
        chat.renderQueuedRolls();
      }
    } else if (data.command === 'rules') {
      appendInfoCard(`Rules: ${data.topic}`, renderMarkdown(data.data));
    } else if (data.command === 'reset') {
      state.turnHistory = [];
      chat.addSystemMsg('Session window cleared.');
    } else if (data.command === 'undo') {
      if (data.data && data.data.undone) {
        const removed = state.turnHistory.pop();
        if (removed) {
          if (removed.playerEl && removed.playerEl.parentNode) removed.playerEl.parentNode.removeChild(removed.playerEl);
          chat.clearTurnDmEls(removed);
        }
      }
      chat.addSystemMsg((data.data && data.data.message) || 'Undo complete.');
    } else if (data.command === 'retry') {
      if (data.data && data.data.retried) {
        const last = state.turnHistory[state.turnHistory.length - 1];
        chat.clearTurnDmEls(last);
        if (Array.isArray(data.data.rolls)) data.data.rolls.forEach(chat.appendRollCard);
        const wrap = chat.appendDmMessage(data.data.response);
        if (last && Array.isArray(last.dmEls) && wrap) last.dmEls.push(wrap);
      } else {
        chat.addSystemMsg((data.data && data.data.message) || 'Nothing to retry.');
      }
    } else if (data.command === 'fullreset') {
      state.turnHistory = [];
      state.queuedManualRolls = [];
      chat.renderQueuedRolls();
      if (chatLog) chatLog.innerHTML = '';
      chat.addSystemMsg('Full reset complete. Knowledge graph wiped.');
      chat.reconnectWs();
    } else if (data.command === 'personality') {
      onSwitchPersonality(data.data);
    } else if (data.command === 'scene') {
      appendSceneCard(data.data);
    } else if (data.command === 'combat') {
      onSessionHeader({
        narrative_state: data.data.state,
        in_combat: data.data.in_combat,
      });
      chat.addSystemMsg(
        data.data.in_combat
          ? 'Combat mode active — combat and condition rules stay loaded.'
          : 'Combat mode ended — returned to exploration.'
      );
    } else if (data.command === 'party') {
      onSessionHeader({ active_character: data.data.active_character });
      chat.addSystemMsg(`Active character: ${data.data.active_character}`);
    } else if (['hp', 'slot', 'condition', 'rest', 'loot'].includes(data.command)) {
      chat.addSystemMsg(data.data.message);
    }
  }

  function bindEvents() {
    const hasDom = typeof document !== 'undefined' && typeof document.querySelectorAll === 'function';
    if (hasDom) {
      document.querySelectorAll('.die-btn').forEach(btn => {
        btn.addEventListener('click', () => handleRoll(btn.dataset.expr));
      });
      document.querySelectorAll('.quick-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          const cmd = btn.dataset.cmd;
          if (cmd === 'roll')      return promptModal('Roll Dice', 'e.g. d20+3 or 2d6', handleRoll);
          if (cmd === 'rules')     return promptModal('Rules Lookup', 'e.g. grapple, concentration', handleRules);
          if (cmd === 'graph')     return promptModal('Graph Search', 'Entity name (NPC, item, place)', entity => runCommand({ command: 'graph', entity }));
          if (cmd === 'status')    runCommand({ command: 'status' });
          if (cmd === 'journal')   runCommand({ command: 'journal' });
          if (cmd === 'scene')     runCommand({ command: 'scene' });
          if (cmd === 'combat')    runCommand({ command: 'combat', combat: 'toggle' });
          if (cmd === 'retry')     chat.triggerRetry();
          if (cmd === 'undo')      runCommand({ command: 'undo' });
          if (cmd === 'reset')     confirmReset();
          if (cmd === 'fullreset') confirmFullReset();
        });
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
        if (e.key === 'Enter') {
          e.preventDefault();
          triggerSidebarRoll();
        }
      });
    }

    if (inputModalConfirm) inputModalConfirm.addEventListener('click', submitInputModal);
    if (inputModalCancel) {
      inputModalCancel.addEventListener('click', () => {
        inputModal.classList.add('hidden');
        _inputModalCallback = null;
      });
    }
    if (inputModalField) {
      inputModalField.addEventListener('keydown', e => {
        if (e.key === 'Enter') submitInputModal();
      });
    }
    if (inputModal) {
      inputModal.addEventListener('click', e => {
        if (e.target === inputModal) {
          inputModal.classList.add('hidden');
          _inputModalCallback = null;
        }
      });
    }

    if (confirmCancelBtn) confirmCancelBtn.addEventListener('click', closeConfirmModal);
    if (confirmOkBtn) {
      confirmOkBtn.addEventListener('click', () => {
        const cb = _confirmCallback;
        closeConfirmModal();
        if (cb) cb();
      });
    }
    if (confirmModalEl) {
      confirmModalEl.addEventListener('click', e => {
        if (e.target === confirmModalEl) closeConfirmModal();
      });
    }
  }

  return {
    promptModal,
    submitInputModal,
    openConfirmModal,
    closeConfirmModal,
    confirmReset,
    confirmFullReset,
    runCommand,
    handleRoll,
    handleRules,
    renderCommandResult,
    appendSceneCard,
    appendStatusCard,
    appendJournalCard,
    appendGraphCard,
    appendInfoCard,
    bindEvents,
  };
}
