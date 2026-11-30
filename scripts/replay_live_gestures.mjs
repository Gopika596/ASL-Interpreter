// Replay the actual rule engine on recorded browser landmarks; no model or test access.
import fs from 'node:fs';
import {ASLEngine} from '../frontend/js/asl_engine.js';
import {summarize} from '../frontend/js/validation.js';
const trials=[];
const paths=[];
const settings={window:12,votes:9,warmup:12,cooldown:16};
for (const arg of process.argv.slice(2)) {
  if (!arg.startsWith('--')) {paths.push(arg); continue;}
  const [key,value]=arg.slice(2).split('=');
  if (!(key in settings) || !Number.isInteger(Number(value)) || Number(value)<0) throw new Error('Invalid replay setting: '+arg);
  settings[key]=Number(value);
}
if (settings.window<1 || settings.votes<1 || settings.votes>settings.window) throw new Error('Invalid vote window.');
const makeEngine=mode=>{
  const engine=new ASLEngine(mode);
  engine.stab=new engine.stab.constructor(settings.window,settings.votes,settings.cooldown,settings.warmup);
  return engine;
};
for (const path of paths) {
  for (const trial of JSON.parse(fs.readFileSync(path,'utf8')).trials || []) {
    const r=trial.recording;
    if (!r || r.split !== 'validation' || r.category === 'WORDS') continue;
    if (r.truncated) throw new Error('Truncated attempt cannot be evaluated.');
    let engine=makeEngine(r.category === 'NUMBERS' ? 'NUMBERS' : 'LETTERS');
    const outputs=[];
    for (const f of r.frames) {
      if (!f.hands.length) { engine=makeEngine(engine.mode); continue; }
      outputs.push(...engine.update(f.ts,f.hands).commits);
    }
    trials.push({...trial,outputs});
  }
}
if (!trials.length) throw new Error('No recorded LETTERS/NUMBERS validation attempts.');
console.log(JSON.stringify({scope:'recorded validation frames; rule engine replay',settings, ...summarize(trials)},null,2));
