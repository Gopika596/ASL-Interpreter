import * as wordOutput from './word_output.js';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const nodes=new Map();
const $=id=>{if(!nodes.has(id))nodes.set(id,{style:{}});return nodes.get(id);};
let pendingResolve=null,commits=[];
const fetch=async url=>url.endsWith('upgrade_status')?{ok:true,json:async()=>({holistic_ready:true,threshold:.6,top10_threshold:.65,labels:['BOOK'],top10:['BOOK']})}:
  new Promise(resolve=>{pendingResolve=resolve;});
const context=vm.createContext({console,fetch,CustomEvent:class {constructor(type,init){this.type=type;this.detail=init.detail;}},document:{dispatchEvent(){},createElement:()=>({querySelector:$}),querySelector:()=>({prepend(){}})}});
const imports={
  './word_output.js':wordOutput,
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14':{
    FilesetResolver:{forVisionTasks:async()=>({})},PoseLandmarker:{createFromOptions:async()=>({detectForVideo:()=>({landmarks:[]})})}},
  './state.js':{WASM_URL:'',video:{},$},
};
const gate=new vm.SourceTextModule(fs.readFileSync(new URL('./temporal_gate.js',import.meta.url),'utf8'),{context});
await gate.link(()=>{});await gate.evaluate();
const main=new vm.SourceTextModule(fs.readFileSync(new URL('./holistic_live.js',import.meta.url),'utf8'),{context});
await main.link(spec=>spec==='./temporal_gate.js'?gate:new vm.SyntheticModule(Object.keys(imports[spec]),function(){for(const [k,v] of Object.entries(imports[spec]))this.setExport(k,v);},{context}));
await main.evaluate();await main.namespace.initHolistic();
const hands=[{handedness:'Right',rawLm:Array.from({length:21},()=>[.1,.2,0])}];
for(let ts=0;ts<=2000;ts+=100)main.namespace.processHolistic(ts,hands,label=>commits.push(label));
assert.ok(pendingResolve);
main.namespace.resetHolistic();
pendingResolve({ok:true,json:async()=>({label:'BOOK',confidence:.9})});
await new Promise(resolve=>setImmediate(resolve));
assert.deepEqual(commits,[]);
assert.notEqual($('currentSign').textContent,'BOOK');
main.namespace.processHolistic(2200,[],label=>commits.push(label));
assert.deepEqual(commits,[]);
console.log('Holistic live: stale response after reset discarded; no-hand does not commit.');

for(let ts=2300;ts<=4300;ts+=100)main.namespace.processHolistic(ts,hands,label=>commits.push(label));
pendingResolve({ok:true,json:async()=>({label:null,candidate:'BAD',confidence:.42,reason:'low_confidence'})});
await new Promise(resolve=>setImmediate(resolve));
assert.equal($('currentSign').textContent,'Word not recognized confidently');
assert.equal($('confText').textContent,'Unconfirmed: BAD · 42%');
assert.deepEqual(commits,[]);
main.namespace.processHolistic(4900,hands,label=>commits.push(label));
pendingResolve({ok:true,json:async()=>({label:'BOOK',candidate:'BOOK',confidence:.9,reason:'accepted'})});
await new Promise(resolve=>setImmediate(resolve));
assert.equal($('currentSign').textContent,'Hold to confirm');
main.namespace.processHolistic(5500,hands,label=>commits.push(label));
pendingResolve({ok:true,json:async()=>({label:'BOOK',candidate:'BOOK',confidence:.9,reason:'accepted'})});
await new Promise(resolve=>setImmediate(resolve));
assert.deepEqual(commits,['BOOK']);
assert.equal($('currentSign').textContent,'BOOK');
console.log('Rejected guesses remain diagnostic only; consensus commits to shared display.');
