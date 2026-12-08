let token;
let uploading = false;
function status(message, error = false) {
  $('status').textContent = message;
  $('status').className = error ? 'error' : '';
}
async function connect() {
  if (!Object.keys(catalog).length) await loadModels();
  const response = await fetch('/api/status');
  if (!response.ok) throw new Error('Local server is unavailable');
  const data = await response.json();
  token = data.token;
  status('');
}
$('file').addEventListener('change', async () => {
  const file = $('file').files[0];
  if (!file) return;
  if (!file.name.toLowerCase().endsWith('.txt') || file.size > 512000) {
    $('file-status').textContent = 'Choose a .txt file smaller than 500 KB.';
    $('file').value = '';
    return;
  }
  uploading = true;
  $('run').disabled = true;
  try {
    const bytes = await file.arrayBuffer();
    $('reference').value = new TextDecoder('utf-8', {fatal: true}).decode(bytes);
    $('file-status').textContent = `Loaded ${file.name}`;
  } catch {
    $('file-status').textContent = 'Could not read this file. Please save it as UTF-8 text.';
  } finally {
    uploading = false;
    $('run').disabled = false;
  }
});
$('demo').addEventListener('submit', async event => {
  event.preventDefault();
  if (uploading) return;
  $('run').disabled = true;
  $('file').disabled = true;
  $('answers').replaceChildren();
  const model = $('model').value;
  status('Generating…');
  try {
    if (!token) await connect();
    const response = await fetch('/api/generate', {
      method: 'POST', headers: {'Content-Type': 'application/json', 'X-Demo-Token': token},
      body: JSON.stringify({model, question: $('question').value, reference: $('reference').value})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Generation failed');
    renderAnswers($('answers'), data.results);
    status(`${data.prompt_tokens} prompt tokens`);
  } catch (error) {
    status(error.message, true);
  } finally {
    $('run').disabled = false;
    $('file').disabled = false;
  }
});
connect().catch(error => status(error.message, true));
