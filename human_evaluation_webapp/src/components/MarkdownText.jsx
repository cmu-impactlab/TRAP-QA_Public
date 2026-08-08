function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[char]));
}

function isSafeHref(value) {
  return /^(https?:\/\/|mailto:)/i.test(String(value || "").trim());
}

function trimTrailingUrlPunctuation(value) {
  let url = value;
  let trailing = "";
  while (/[.,;:!?)]$/.test(url)) {
    trailing = url.slice(-1) + trailing;
    url = url.slice(0, -1);
  }
  return { url, trailing };
}

function applyBasicInlineMarkdown(value) {
  return value
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>")
    .replace(/~~([^~]+)~~/g, "<del>$1</del>");
}

function renderInlineMarkdown(value) {
  const tokens = [];
  const stash = (html) => {
    const token = `@@INLINE_TOKEN_${tokens.length}@@`;
    tokens.push(html);
    return token;
  };

  let output = String(value ?? "");

  output = output.replace(/`([^`]+)`/g, (_, code) => stash(`<code>${code}</code>`));

  output = output.replace(/!\[([^\]]*)\]\(([^\s)]+)(?:\s+&quot;[^&]*&quot;)?\)/g, (_, alt, href) => {
    if (!isSafeHref(href)) return alt ? `Image: ${alt}` : "Image";
    return stash(`<a href="${href}" target="_blank" rel="noopener noreferrer">Image: ${alt || href}</a>`);
  });

  output = output.replace(/\[([^\]]+)\]\(([^\s)]+)(?:\s+&quot;[^&]*&quot;)?\)/g, (_, label, href) => {
    if (!isSafeHref(href)) return label;
    return stash(`<a href="${href}" target="_blank" rel="noopener noreferrer">${applyBasicInlineMarkdown(label)}</a>`);
  });

  output = applyBasicInlineMarkdown(output);

  output = output.replace(/(^|[\s(])((?:https?:\/\/|mailto:)[^\s<]+)/gi, (match, prefix, rawUrl) => {
    const { url, trailing } = trimTrailingUrlPunctuation(rawUrl);
    if (!isSafeHref(url)) return match;
    return `${prefix}<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>${trailing}`;
  });

  return output.replace(/@@INLINE_TOKEN_(\d+)@@/g, (_, index) => tokens[Number(index)] || "");
}

function isTableSeparator(line) {
  const cells = splitTableRow(line);
  return cells.length > 1 && cells.every((cell) => /^:?-{3,}:?$/.test(cell.trim()));
}

function splitTableRow(line) {
  let normalized = String(line ?? "").trim();
  if (normalized.startsWith("|")) normalized = normalized.slice(1);
  if (normalized.endsWith("|")) normalized = normalized.slice(0, -1);
  return normalized.split("|").map((cell) => cell.trim());
}

function renderTable(headerLine, separatorLine, rowLines) {
  const headers = splitTableRow(headerLine);
  const alignments = splitTableRow(separatorLine).map((cell) => {
    const trimmed = cell.trim();
    if (trimmed.startsWith(":") && trimmed.endsWith(":")) return "center";
    if (trimmed.endsWith(":")) return "right";
    return "left";
  });
  const width = headers.length;
  const rows = rowLines.map((line) => splitTableRow(line));
  const alignAttr = (index) => ` style="text-align: ${alignments[index] || "left"}"`;
  const thead = headers.map((cell, index) => `<th${alignAttr(index)}>${renderInlineMarkdown(cell)}</th>`).join("");
  const tbody = rows.map((row) => {
    const cells = Array.from({ length: width }, (_, index) => row[index] || "");
    return `<tr>${cells.map((cell, index) => `<td${alignAttr(index)}>${renderInlineMarkdown(cell)}</td>`).join("")}</tr>`;
  }).join("");
  return `<div class="markdownTableWrap"><table><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table></div>`;
}

export function renderMarkdown(value) {
  const escaped = escapeHtml(value || "").replace(/\r\n/g, "\n");
  const blocks = [];
  const withCodeBlocks = escaped.replace(/```([\s\S]*?)```/g, (_, code) => {
    const token = `@@CODE_BLOCK_${blocks.length}@@`;
    blocks.push(`<pre><code>${code.trim()}</code></pre>`);
    return token;
  });

  const lines = withCodeBlocks.split("\n");
  const html = [];
  let paragraph = [];
  let list = [];
  let orderedList = [];
  let taskList = [];
  let quote = [];

  function flushParagraph() {
    if (!paragraph.length) return;
    html.push(`<p>${renderInlineMarkdown(paragraph.join("<br>"))}</p>`);
    paragraph = [];
  }

  function flushList() {
    if (!list.length) return;
    html.push(`<ul>${list.map((item) => `<li>${renderInlineMarkdown(item)}</li>`).join("")}</ul>`);
    list = [];
  }

  function flushOrderedList() {
    if (!orderedList.length) return;
    html.push(`<ol>${orderedList.map((item) => `<li>${renderInlineMarkdown(item)}</li>`).join("")}</ol>`);
    orderedList = [];
  }

  function flushTaskList() {
    if (!taskList.length) return;
    html.push(`<ul class="taskChecklist">${taskList.map((item) => `<li><span class="taskCheck ${item.checked ? "checked" : ""}">${item.checked ? "✓" : ""}</span><span>${renderInlineMarkdown(item.text)}</span></li>`).join("")}</ul>`);
    taskList = [];
  }

  function flushQuote() {
    if (!quote.length) return;
    const content = quote.map((line) => renderInlineMarkdown(line)).join("<br>");
    html.push(`<blockquote><p>${content}</p></blockquote>`);
    quote = [];
  }

  function flushBlocks() {
    flushParagraph();
    flushList();
    flushOrderedList();
    flushTaskList();
    flushQuote();
  }

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];

    if (/^@@CODE_BLOCK_\d+@@$/.test(line.trim())) {
      flushBlocks();
      html.push(line.trim());
      continue;
    }

    if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      flushBlocks();
      html.push("<hr>");
      continue;
    }

    if (line.includes("|") && index + 1 < lines.length && isTableSeparator(lines[index + 1])) {
      flushBlocks();
      const rowLines = [];
      index += 2;
      while (index < lines.length && lines[index].trim() && lines[index].includes("|")) {
        rowLines.push(lines[index]);
        index += 1;
      }
      index -= 1;
      html.push(renderTable(line, lines[index - rowLines.length], rowLines));
      continue;
    }

    const quoteMatch = line.match(/^\s*&gt;\s?(.*)$/);
    if (quoteMatch) {
      flushParagraph();
      flushList();
      flushOrderedList();
      flushTaskList();
      quote.push(quoteMatch[1]);
      continue;
    }

    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      flushBlocks();
      const level = headingMatch[1].length;
      html.push(`<h${level}>${renderInlineMarkdown(headingMatch[2])}</h${level}>`);
      continue;
    }

    const taskListMatch = line.match(/^\s*[-*]\s+\[([ xX])\]\s+(.+)$/);
    if (taskListMatch) {
      flushParagraph();
      flushList();
      flushOrderedList();
      flushQuote();
      taskList.push({ checked: taskListMatch[1].toLowerCase() === "x", text: taskListMatch[2] });
      continue;
    }

    const listMatch = line.match(/^\s*[-*]\s+(.+)$/);
    if (listMatch) {
      flushParagraph();
      flushOrderedList();
      flushTaskList();
      flushQuote();
      list.push(listMatch[1]);
      continue;
    }

    const orderedListMatch = line.match(/^\s*\d+[.)]\s+(.+)$/);
    if (orderedListMatch) {
      flushParagraph();
      flushList();
      flushTaskList();
      flushQuote();
      orderedList.push(orderedListMatch[1]);
      continue;
    }

    if (!line.trim()) {
      flushBlocks();
      continue;
    }

    flushList();
    flushOrderedList();
    flushTaskList();
    flushQuote();
    paragraph.push(line);
  }

  flushBlocks();

  return html.join("\n").replace(/@@CODE_BLOCK_(\d+)@@/g, (_, index) => blocks[Number(index)] || "");
}

export default function MarkdownText({ text, className = "" }) {
  return <div className={className} dangerouslySetInnerHTML={{ __html: renderMarkdown(text) }} />;
}
