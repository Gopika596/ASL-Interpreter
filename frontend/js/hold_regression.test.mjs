import assert from 'node:assert/strict';
import {Stabilizer, MotionEngine, HandGeom} from './asl_engine.js';
// Nine confident votes in twelve frames, despite short confidence dips.
const s=new Stabilizer(12,9,16,0);
const outputs=[];
for(const label of ['G','G',null,'G','G',null,'G','G',null,'G','G','G']) {
  const result=s.update(label); if(result) outputs.push(result);
}
assert.deepEqual(outputs,['G']);
for(let i=0;i<40;i++) assert.equal(s.update(i%5===0?null:'G'),null);
const uncertain=new Stabilizer(12,9,0,0);
for(let i=0;i<100;i++) assert.equal(uncertain.update(i%2?'G':null),null);
const stale=new Stabilizer(12,9,0,0);
for(let i=0;i<8;i++) stale.update('G');
for(let i=0;i<12;i++) stale.update(null);
assert.equal(stale.update('G'),null);
// Character modes must not enter pair-word detection or pair-zone gating.
const points=Array.from({length:21},(_,i)=>[.2+i*.01,.3+i*.01,0]);
for(const mode of ['LETTERS','NUMBERS']) {
  const m=new MotionEngine(); let singleCalls=0;
  m._single=(ts,key,sx,actualMode)=>{assert.equal(actualMode,mode);singleCalls++;return [];};
  m._pair=()=>{throw new Error('Word detector entered character mode');};
  m.update(100,[new HandGeom(points,'Right'),new HandGeom(points.map(p=>[p[0]+.05,p[1],p[2]]),'Left')],mode);
  assert.equal(m.pairZone,false);
  assert.equal(singleCalls,mode==='LETTERS'?1:0);
}
console.log('Hold regression: dropout tolerance, no duplicate, weak/stale evidence rejection, character isolation passed.');
