import assert from 'node:assert/strict';
import {TemporalGate} from './temporal_gate.js';
import {Stabilizer} from './asl_engine.js';
const g=new TemporalGate();
assert.equal(g.update('BOOK'),null);assert.equal(g.progress,.5);
assert.equal(g.update('BOOK'),'BOOK');assert.equal(g.update('BOOK'),null);
assert.equal(g.update('BIRD'),null);assert.equal(g.update('BIRD'),'BIRD');
g.update(null);g.update(null);assert.equal(g.locked,'BIRD');
assert.equal(g.update('BIRD'),null);assert.equal(g.update('BIRD'),null);
assert.equal(g.update('BOOK'),null);assert.equal(g.update('BOOK'),'BOOK');
g.reset();assert.equal(g.locked,null);assert.equal(g.progress,0);
g.update('BOOK');g.update(null);assert.equal(g.update('BOOK'),'BOOK');
g.reset();g.update('BOOK');g.update(null);g.update(null);assert.equal(g.update('BOOK'),null);
g.reset();g.update('BAD');g.update('BIRD');assert.equal(g.update('BLUE'),null);
console.log('Temporal gate: consensus, transition, release, no-repeat and missed-vote tolerance and stale evidence expiry passed.');
const s=new Stabilizer();const output=[];
for(let i=0;i<50;i++){const c=s.update('B');if(c)output.push(c);}
s.update(null);
for(let i=0;i<50;i++){const c=s.update('B');if(c)output.push(c);}
assert.deepEqual(output,['B']);
s.reset();
for(let i=0;i<50;i++){const c=s.update('B');if(c)output.push(c);}
assert.deepEqual(output,['B','B']);
console.log('Static latch: confidence dropout does not duplicate; explicit release re-arms.');
