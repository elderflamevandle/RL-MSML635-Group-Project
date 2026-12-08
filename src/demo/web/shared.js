const $ = id => document.getElementById(id);
let labels = {Baseline: 'Vanilla Qwen (baseline)'};
let catalog = {};
async function loadModels() {
  const response = await fetch('/api/models');
  if (!response.ok) throw new Error('Could not load GRPO/DAPO catalog');
  const data = await response.json();
  labels = {Baseline: 'Vanilla Qwen (baseline)',
    ...Object.fromEntries(Object.entries(data.models).map(([key, row]) => [key, row.label]))};
  catalog = data.models;
  $('model').replaceChildren();
  for (const key of Object.keys(catalog)) {
    const option = element('option', labels[key]);
    option.value = key;
    $('model').append(option);
  }
  const all = element('option', 'All models');
  all.value = 'all';
  $('model').append(all);
  $('model').value = 'GRPO_R1';
}
function selectedKeys() {
  return ['Baseline', ...($('model').value === 'all' ? Object.keys(catalog) : [$('model').value])];
}
function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}
function renderAnswers(target, results) {
  target.replaceChildren();
  for (const [name, row] of Object.entries(results)) {
    const section = element('article', '', 'answer');
    section.append(element('h3', labels[name] || name));
    if (!row) {
      section.append(element('p', 'Saved result unavailable.'));
      target.append(section);
      continue;
    }
    section.append(element('pre', answerText(row)));
    const metrics = [];
    if (Number.isFinite(row.elapsed_s)) metrics.push(`${row.elapsed_s.toFixed(2)} s`);
    if (Number.isFinite(row.completion_tokens)) metrics.push(`${row.completion_tokens} output tokens`);
    metrics.push(`Path: ${row.path === 'llm' ? 'abstention' : row.path}`);
    metrics.push(`Format: ${(row.format_valid ?? (row.path !== 'invalid')) ? 'valid' : 'invalid'}`);
    section.append(element('p', metrics.join(' · '), 'metadata'));
    if (row.truncated) section.append(element('p', 'Response cut short.', 'error'));
    const details = document.createElement('details');
    details.append(element('summary', 'Raw response'), element('pre', row.raw_response));
    section.append(details);
    target.append(section);
  }
}

function answerText(row) {
  if (row.path === 'llm') return 'I cannot answer from the provided evidence.';
  if (row.answer) return row.answer;
  const match = (row.raw_response || '').match(/<answer>([\s\S]*?)<\/answer>/);
  return (match && match[1].trim()) || row.raw_response || '(No answer generated)';
}
