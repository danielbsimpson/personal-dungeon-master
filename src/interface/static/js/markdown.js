/**
 * HTML escaping and minimal Markdown renderer for DM narration and rules cards.
 * Zero external dependencies.
 */

export function escapeHtml(text) {
  return String(text == null ? '' : text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function formatInlineMarkdown(line) {
  return line
    .replace(/\*\*\*(.+?)\*\*\*/g, '<strong><em>$1</em></strong>')
    .replace(/\*\*(.+?)\*\*/g,     '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g,         '<em>$1</em>')
    .replace(/_(.+?)_/g,           '<em>$1</em>')
    .replace(/`([^`]+)`/g,         '<code>$1</code>');
}

export function renderMarkdown(text) {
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
