import * as wordOutput from './word_output.js';
// Exercise the real loop with a camera hand-loss transition, without a webcam.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
let invalidations=0, engineUpdates=0;
class Engine {
  constructor(mode) {this.mode=mode;}
  setMode(mode) {this.mode=mode;}
  update() {engineUpdates++; return {live:[],dominant:null,motion:{},stab:{progress:0},commits:[]};}
}
const state={engine:new Engine('LETTERS'),signMode:'LETTERS',trail:[],landmarker:{},lastVideoTime:-1,frames:0,fpsT:0,cfg:null};
const video={readyState:2,currentTime:0,videoWidth:640,videoHeight:480};
const emaMap=new Map([['Right',123]]), emaWorld=new Map([['Right',456]]);
const nodes=new Map();
const $=key=>{if(!nodes.has(key))nodes.set(key,{style:{},classList:{add(){},toggle(){}}});return nodes.get(key);};
const detections=[[{handedness:'Right'}],[],[{handedness:'Right'}]];
const events=[];
const context=vm.createContext({console,performance:{now:()=>100},setTimeout,clearTimeout,
  requestAnimationFrame(){},document:{dispatchEvent:e=>events.push(e)},CustomEvent:class {constructor(type,options){this.type=type;this.detail=options.detail;}}});
const mocks={
  './holistic_live.js':{holisticReady:()=>false,processHolistic(){},resetHolistic(){}},
  './state.js':{$,state,video,emaMap,emaWorld},
  './hand_tracking.js':{detectHands:()=>detections.shift(),drawHands(){}},
  './speech.js':{speak(){}},
  './websocket.js':{connect(){},sendWordPrediction(){},disconnect(){},invalidatePendingWordResult(){invalidations++;}},
  './voting.js':{voteWord(){},resetVoteState:()=>({votes:[],cooldown:0,lastCommitted:null}),shouldResetAfterHandLoss:(present,previous)=>previous&&!present},
  './word_output.js':wordOutput,
  './sequence_guard.js':{validWordSequence(){return false;}},
};
const module=new vm.SourceTextModule(fs.readFileSync(new URL('./translator.js',import.meta.url),'utf8'),{context});
await module.link(spec=>new vm.SyntheticModule(Object.keys(mocks[spec]),function(){
  for(const [key,value] of Object.entries(mocks[spec]))this.setExport(key,value);
},{context}));
await module.evaluate();
await module.namespace.loop();
const previous=state.engine;
video.currentTime=1; await module.namespace.loop();
assert.notEqual(state.engine,previous);
assert.equal(invalidations,1);
assert.equal(emaMap.size,0); assert.equal(emaWorld.size,0);
assert.equal(engineUpdates,1); // No recognition or commits from a no-hand frame.
assert.equal(events.filter(e=>e.type==='signlang:commit').length,0);
video.currentTime=2; await module.namespace.loop();
assert.equal(engineUpdates,2);
assert.equal(events.filter(e=>e.type==='signlang:frame').length,3);
console.log('Real translator loop: hand-loss reset, pending result invalidation, no-hand silence passed.');
