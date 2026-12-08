let token;
let examples = [];
let running = false;
function renderExamples() {
  $('examples').replaceChildren();
  for (const example of examples) {
    const card = element('article', '', 'example');
    card.append(element('h2', example.question));
    card.append(element('p', example.is_answerable
      ? `Label: Answerable · Correct answer: ${example.gold_answer}`
      : 'Label: Unanswerable', 'metadata'));
    const references = document.createElement('details');
    references.append(element('summary', `References (${example.retrieved_passages.length})`));
    for (const passage of example.retrieved_passages) references.append(element('p', passage));
    card.append(references);
    const button = element('button', 'Run live');
    button.type = 'button';
    const state = element('p', '', 'muted');
    state.setAttribute('role', 'status');
    const live = element('div', '', 'comparison');
    button.addEventListener('click', async () => {
      if (running) return;
      running = true;
      document.querySelectorAll('button').forEach(node => node.disabled = true);
      $('model').disabled = true;
      live.replaceChildren();
      state.textContent = 'Generating…';
      try {
        const response = await fetch('/api/generate', {
          method: 'POST', headers: {'Content-Type': 'application/json', 'X-Demo-Token': token},
          body: JSON.stringify({model: $('model').value, question: example.question,
            reference: example.retrieved_passages.join('\n\n---\n\n')})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Generation failed');
        renderAnswers(live, data.results);
        state.textContent = `Live results · ${data.prompt_tokens} prompt tokens`;
      } catch (error) { state.textContent = error.message; }
      finally {
        running = false;
        document.querySelectorAll('button').forEach(node => node.disabled = false);
        $('model').disabled = false;
      }
    });
    card.append(button, state, live);
    $('examples').append(card);
  }
}
$('model').addEventListener('change', renderExamples);
async function load() {
  await loadModels();
  const responses = await Promise.all([fetch('/api/examples'), fetch('/api/status')]);
  if (responses.some(response => !response.ok)) throw new Error('Could not load local validation examples');
  examples = await responses[0].json();
  token = (await responses[1].json()).token;
  renderExamples();
  $('status').textContent = '';
}
load().catch(error => { $('status').textContent = error.message; $('status').className = 'error'; });
