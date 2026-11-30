import assert from 'node:assert/strict';
import {ASLEngine} from './asl_engine.js';
const hand={handedness:'Right',lm:Array.from({length:21},(_,i)=>[i*.01,i*.02,0])};
for(const mode of ['LETTERS','NUMBERS']) {
  const engine=new ASLEngine(mode);
  engine.motion.update=()=>({events:['YES','SORRY','J','Z','HELLO'],suppress:new Set()});
  const result=engine.update(100,[hand]);
  assert.deepEqual(result.commits,mode==='LETTERS'?['J','Z']:[]);
  assert.deepEqual(result.motion.events,mode==='LETTERS'?['J','Z']:[]);
  assert.deepEqual(engine.update(200,[]).commits,[]);
}
console.log('Character modes reject word motions; J/Z preserved; no-hand stays silent.');
