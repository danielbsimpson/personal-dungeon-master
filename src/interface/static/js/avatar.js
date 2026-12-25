/**
 * Local 2D canvas DM avatar crest whose color scheme reflects the active
 * DM personality — zero external libraries or network calls.
 */

// Personality -> [accentHue, baseHue] in HSL degrees
export const PERSONALITY_COLORS = {
  'The Sage':        [45,  200],
  'The Chronicler':  [210, 230],
  'The Bard':        [280, 300],
  'The Tactician':   [200, 210],
  'The Warden':      [0,   15],
  'The Mentor':      [150, 160],
};

function _resolveFallbackEl(fallbackEl) {
  if (fallbackEl !== undefined) return fallbackEl;
  if (typeof document !== 'undefined' && typeof document.getElementById === 'function') {
    return document.getElementById('avatar-fallback');
  }
  return null;
}

function _personalityVisual(personalityData) {
  const name = personalityData && personalityData.name ? personalityData.name : 'The Sage';
  const [accentHue, baseHue] = PERSONALITY_COLORS[name] || [45, 200];
  const initials = name.replace(/^The\s+/i, '').slice(0, 2).toUpperCase() || 'DM';
  return { name, accentHue, baseHue, initials };
}

function _drawCrest(ctx, w, h, accentHue, baseHue, initials, pulse) {
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2;
  const cy = h / 2;

  const grad = ctx.createRadialGradient(cx, cy - 10, 10, cx, cy, w * 0.65);
  grad.addColorStop(0, `hsl(${accentHue}, 50%, ${Math.round(32 + pulse * 6)}%)`);
  grad.addColorStop(1, `hsl(${baseHue}, 45%, 10%)`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Subtle breathing outer ring
  ctx.beginPath();
  ctx.arc(cx, cy, 56 + pulse * 4, 0, Math.PI * 2);
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = `hsla(${accentHue}, 70%, 62%, ${(0.25 + pulse * 0.25).toFixed(2)})`;
  ctx.stroke();

  // Inner medallion
  ctx.beginPath();
  ctx.arc(cx, cy, 46, 0, Math.PI * 2);
  ctx.fillStyle = `hsl(${baseHue}, 45%, 16%)`;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = `hsl(${accentHue}, 65%, 55%)`;
  ctx.stroke();

  ctx.fillStyle = `hsl(${accentHue}, 80%, 80%)`;
  ctx.font = '600 32px Georgia, serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(initials, cx, cy);
}

export class DmAvatar {
  constructor(canvas, personalityData, fallbackEl) {
    this._canvas = canvas;
    this._ctx = canvas && typeof canvas.getContext === 'function'
      ? canvas.getContext('2d')
      : null;
    this._fallbackEl = _resolveFallbackEl(fallbackEl);
    this._rafId = null;
    this._destroyed = false;
    this._startTime = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this._visual = _personalityVisual(personalityData);

    this.switchPersonality(personalityData);
    this._startAnimation();
  }

  _renderFrame(pulse) {
    if (!this._ctx || !this._canvas) return;
    if (this._canvas.classList) this._canvas.classList.remove('hidden');
    if (this._fallbackEl && this._fallbackEl.classList) this._fallbackEl.classList.add('hidden');
    const w = this._canvas.offsetWidth || 180;
    const h = this._canvas.offsetHeight || 200;
    this._canvas.width = w;
    this._canvas.height = h;
    const { accentHue, baseHue, initials } = this._visual;
    _drawCrest(this._ctx, w, h, accentHue, baseHue, initials, pulse);
  }

  _startAnimation() {
    if (!this._ctx || typeof requestAnimationFrame !== 'function') return;
    const tick = () => {
      if (this._destroyed) return;
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const t = (now - this._startTime) / 1000;
      const pulse = Math.sin(t * 2.0) * 0.5 + 0.5;
      this._renderFrame(pulse);
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  switchPersonality(personalityData) {
    this._visual = _personalityVisual(personalityData);
    this._renderFrame(0.5);
  }

  destroy() {
    this._destroyed = true;
    if (this._rafId != null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }
}

export class FallbackAvatar {
  constructor(canvas, personalityData, fallbackEl) {
    this._canvas = canvas;
    this._fallbackEl = _resolveFallbackEl(fallbackEl);
    this.switchPersonality(personalityData);
  }

  switchPersonality(personalityData) {
    const { name, accentHue, baseHue, initials } = _personalityVisual(personalityData);
    if (!this._fallbackEl) return;
    if (this._canvas && this._canvas.classList) this._canvas.classList.add('hidden');
    if (this._fallbackEl.classList) this._fallbackEl.classList.remove('hidden');
    this._fallbackEl.textContent = initials;
    this._fallbackEl.title = name;
    this._fallbackEl.style.background = `radial-gradient(circle at 50% 40%, hsl(${accentHue}, 45%, 32%), hsl(${baseHue}, 45%, 10%))`;
  }

  destroy() {}
}

export function createDmAvatar(canvas, personalityData, fallbackEl) {
  if (canvas && typeof canvas.getContext === 'function' && canvas.getContext('2d')) {
    return new DmAvatar(canvas, personalityData, fallbackEl);
  }
  return new FallbackAvatar(canvas, personalityData, fallbackEl);
}
