import {PRESENTATION_WORDS} from './word_output.js';
/** Live validation measures actual sentence commits, including abstentions. */
export const TARGETS = {
  LETTERS: [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'],
  NUMBERS: [...'0123456789'],
  WORDS: [...PRESENTATION_WORDS],
};

export function summarize(trials) {
  const perClass = {};
  for (const [category, labels] of Object.entries(TARGETS)) {
    for (const label of labels) {
      const rows = trials.filter(t => t.category === category && t.expected === label);
      const emitted = rows.flatMap(t => t.outputs);
      const correct = rows.filter(t => t.outputs.length === 1 && t.outputs[0] === label).length;
      perClass[`${category}:${label}`] = {
        attempts: rows.length, correct_attempts: correct,
        accuracy: rows.length ? correct / rows.length : null,
        accepted_attempts: rows.filter(t => t.outputs.length).length,
        incorrect_outputs: emitted.filter(w => w !== label).length,
        extra_outputs: rows.reduce((n,t) => n + Math.max(0,t.outputs.length-1),0),
      };
    }
  }
  const emitted = trials.flatMap(t => t.outputs.map(word => ({word, expected:t.expected})));
  return {attempts:trials.length, per_class:perClass,
    accuracy: trials.length ? trials.filter(t=>t.outputs.length===1 && t.outputs[0]===t.expected).length/trials.length : null,
    coverage: trials.length ? trials.filter(t=>t.outputs.length).length/trials.length : null,
    displayed_precision: emitted.length ? emitted.filter(o=>o.word===o.expected).length/emitted.length : null,
    missing_classes:Object.keys(perClass).filter(k=>!perClass[k].attempts)};
}

export function installValidation({setMode, reset, capture}) {
  const host = document.createElement('section'); host.className = 'card';
  host.innerHTML = `<h2>Live validation · ${Object.values(TARGETS).reduce((n, labels) => n + labels.length, 0)} targets</h2>
    <p>Test one sign per attempt. Finish also records no-output attempts. Lower hands before starting.</p>
    <label>Category <select id="validationCategory"><option>LETTERS</option><option>NUMBERS</option><option>WORDS</option></select></label>
    <label>Expected <select id="validationExpected"></select></label>
    <label>Signer/session <input id="validationSigner" placeholder="anonymous signer + session"></label>
    <label><input type="checkbox" id="validationDiagnostics"> Include movement diagnostics (landmark coordinates and model guesses; no video or audio)</label>
    <div class="btn-grid"><button id="validationStart">Start attempt</button><button id="validationFinish">Finish attempt</button><button id="validationExport">Export results</button></div>
    <p id="validationStatus">No measurements yet.</p>`;
  document.querySelector('.insight-column').append(host);
  const find = id => host.querySelector('#'+id);
  const category=find('validationCategory'), expected=find('validationExpected');
  const start=find('validationStart'), finish=find('validationFinish');
  const status=find('validationStatus');
  const trials=[]; let active=null;
  finish.disabled=true;
  const fill=()=>expected.replaceChildren(...TARGETS[category.value].map(label=>new Option(label,label)));
  category.addEventListener('change',fill); fill();
  start.onclick=()=>{
    if (!find('validationSigner').value.trim()) {status.textContent='Enter an anonymous signer/session identifier.'; return;}
    if (capture) {
      if (find('validationDiagnostics').checked) capture.configure({consent:true,
        signer:find('validationSigner').value.trim(),session:find('validationSigner').value.trim(),
        split:'validation',purpose:'diagnosis-only',rights_confirmed:false});
      else capture.disable();
    }
    reset();
    setMode(category.value);
    active={category:category.value,expected:expected.value,signer_session:find('validationSigner').value.trim(),
      started_at:new Date().toISOString(),outputs:[]};
    capture?.begin(active.category, active.expected);
    start.disabled=true; finish.disabled=false; category.disabled=expected.disabled=true;
    find('validationDiagnostics').disabled=true;
    status.textContent='Recording actual output. Perform the sign, then finish.';
  };
  document.addEventListener('signlang:commit',event=>{
    if (active && (active.category==='WORDS' ? event.detail.source==='word' : event.detail.source==='gesture')) {
      active.outputs.push(event.detail.label);
      status.textContent='Observed: '+active.outputs.join(', ');
    }
  });
  finish.onclick=()=>{
    if (!active) return;
    active.finished_at=new Date().toISOString();
    const recording=capture?.finish();
    if (recording) active.recording=recording;
    trials.push(active); active=null;
    reset(); start.disabled=false; finish.disabled=true; category.disabled=expected.disabled=false;
    find('validationDiagnostics').disabled=false;
    const result=summarize(trials);
    status.textContent=`${result.attempts} attempts · accuracy ${(result.accuracy*100).toFixed(1)}% · coverage ${(result.coverage*100).toFixed(1)}% · ${result.missing_classes.length} classes untested`;
    if(recording) status.textContent+=` · Diagnostics: ${recording.frames.length} frames, ${recording.windows.length} model windows, ${recording.responses.length} responses`;
  };
  find('validationExport').onclick=()=>{
    if (active) {status.textContent='Finish the active attempt before exporting.'; return;}
    if (!trials.length) {status.textContent='Nothing recorded yet. Choose a target, enter a session name, press Start attempt, perform the sign, then press Finish attempt.'; return;}
    const blob=new Blob([JSON.stringify({version:1,scope:'live actual commits; manually labeled attempts',
      recorded_at:new Date().toISOString(),trials,summary:summarize(trials)},null,2)],{type:'application/json'});
    const url=URL.createObjectURL(blob), link=document.createElement('a');
    link.href=url; link.download='signlang-live-validation.json'; link.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
}
