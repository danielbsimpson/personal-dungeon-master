/**
 * Live Character / Party sidebar sheet rendering and interactive controls.
 */

import { escapeHtml } from './markdown.js';

export function hpFillClass(cur, max) {
  if (!max || max <= 0) return 'hp-fill';
  const ratio = cur / max;
  if (ratio <= 0.25) return 'hp-fill hp-fill--low';
  if (ratio <= 0.55) return 'hp-fill hp-fill--mid';
  return 'hp-fill';
}

function _getEl(provided, id) {
  if (provided !== undefined) return provided;
  if (typeof document !== 'undefined' && typeof document.getElementById === 'function') {
    return document.getElementById(id);
  }
  return null;
}

export function renderPartySheet(partyDetails, activeName, options = {}) {
  if (!Array.isArray(partyDetails) || partyDetails.length === 0) return;
  const partySwitcher = _getEl(options.partySwitcher, 'party-switcher');
  const activeCharSheet = _getEl(options.activeCharSheet, 'active-char-sheet');
  const onCommand = options.onCommand || (() => {});
  const onPromptModal = options.onPromptModal || (() => {});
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
          <div class="hp-bar"><div class="${hpFillClass(cur, max)}" style="width:${pct}%"></div></div>
        </button>
      `;
    }).join('');
    if (typeof partySwitcher.querySelectorAll === 'function') {
      partySwitcher.querySelectorAll('.party-tab').forEach(btn => {
        btn.addEventListener('click', () => {
          const target = btn.dataset.partyName;
          if (target) onCommand({ command: 'party', party: target });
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
        <div class="hp-bar hp-bar--lg"><div class="${hpFillClass(cur, max)}" style="width:${pct}%"></div></div>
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
        btn.addEventListener('click', () => onCommand({ command: 'hp', hp: btn.dataset.hpCmd }));
      });
      activeCharSheet.querySelectorAll('[data-rest-cmd]').forEach(btn => {
        btn.addEventListener('click', () => onCommand({ command: 'rest', rest: btn.dataset.restCmd }));
      });
      activeCharSheet.querySelectorAll('[data-slot-cmd]').forEach(btn => {
        btn.addEventListener('click', () => onCommand({ command: 'slot', slot: btn.dataset.slotCmd }));
      });
      activeCharSheet.querySelectorAll('[data-remove-cond]').forEach(btn => {
        btn.addEventListener('click', () => onCommand({ command: 'condition', condition: `remove ${btn.dataset.removeCond}` }));
      });
      activeCharSheet.querySelectorAll('[data-remove-loot]').forEach(btn => {
        btn.addEventListener('click', () => onCommand({ command: 'loot', loot: `remove ${btn.dataset.removeLoot}` }));
      });
    }
    const tempBtn = activeCharSheet.querySelector ? activeCharSheet.querySelector('#hp-temp-btn') : null;
    if (tempBtn) {
      tempBtn.addEventListener('click', () => {
        onPromptModal('Set Temporary HP', 'e.g. 5 (or 0 to clear)', val => {
          onCommand({ command: 'hp', hp: `temp ${val}` });
        });
      });
    }
    const condForm = activeCharSheet.querySelector ? activeCharSheet.querySelector('#cond-add-form') : null;
    if (condForm) {
      condForm.addEventListener('submit', e => {
        e.preventDefault();
        const inp = condForm.querySelector('#cond-add-input');
        const val = inp ? inp.value.trim() : '';
        if (val) onCommand({ command: 'condition', condition: `add ${val}` });
      });
    }
    const lootForm = activeCharSheet.querySelector ? activeCharSheet.querySelector('#loot-add-form') : null;
    if (lootForm) {
      lootForm.addEventListener('submit', e => {
        e.preventDefault();
        const inp = lootForm.querySelector('#loot-add-input');
        const val = inp ? inp.value.trim() : '';
        if (val) onCommand({ command: 'loot', loot: `add ${val}` });
      });
    }
  }
}
