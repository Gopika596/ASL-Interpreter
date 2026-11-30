import assert from 'node:assert/strict';
import {HandGeom, classifyStatic, numbersStatic, lettersStatic, closedHandStatic, Stabilizer} from './asl_engine.js';

// Synthetic geometry regression fixtures, NOT evidence of webcam accuracy.
function hand(extended, thumb=false, spread=false) {
  const p=Array.from({length:21},()=>[0,0,0]);
  p[1]=[-.3,-.3,0]; p[2]=[-.55,-.43,0]; p[3]=[-.8,-.56,0];
  p[4]=thumb?[-1,-.65,0]:[-.25,-.9,0];
  const roots=[[-.35,-.9,0],[0,-1,0],[.3,-.9,0],[.55,-.75,0]];
  for(let f=0;f<4;f++) {
    const m=5+f*4, base=roots[f]; p[m]=base;
    const dx=spread?(f-1.5)*.18:0;
    const offsets=extended.includes(f)?[[dx*.4,-.4,0],[dx*.7,-.7,0],[dx,-1,0]]:
      [[0,-.4,0],[0,0,-.15],[0,.2,-.1]];
    offsets.forEach((d,i)=>p[m+i+1]=base.map((v,j)=>v+d[j]));
  }
  return p;
}
function transform(points, degrees=0, mirror=false, scale=1) {
  const a=degrees*Math.PI/180;
  return points.map(([x,y,z])=>{
    const u=x*Math.cos(a)-y*Math.sin(a),v=x*Math.sin(a)+y*Math.cos(a);
    return [(mirror?-u:u)*scale+.3,v*scale+.4,z*scale];
  });
}
let checks=0;
const letterFixtures=[
  ['B',hand([0,1,2,3])],['I',hand([3])],['L',hand([0],true)],
  ['V',hand([0,1],false,true)],['W',hand([0,1,2],false,true)],['Y',hand([3],true)],
];
const fHand=hand([1,2,3]); fHand[8]=fHand[4].map((v,i)=>v+(i===2?.1:0));
letterFixtures.push(['F',fHand]);
const uHand=hand([0,1]);
for(const [root,tip] of [[5,[-.1,-1.95,0]],[9,[.1,-2,0]]]) {
  for(let j=1;j<=3;j++) uHand[root+j]=uHand[root].map((v,k)=>v+(tip[k]-v)*j/3);
}
letterFixtures.push(['U',uHand]);
let seed=42;
function noise() {seed=(1664525*seed+1013904223)>>>0;return (seed/2**32-.5)*.01;}
for(const [label,points] of letterFixtures) {
  for(const side of ['Right','Left']) for(const angle of [-20,0,20]) for(let n=0;n<10;n++) {
    const noisy=transform(points,angle,side==='Left').map(p=>p.map(v=>v+noise()));
    assert.equal(classifyStatic(new HandGeom(noisy,side),'LETTERS')?.label,label,`${label} ${side} ${angle}`);
    checks++;
  }
}
for(const [ext,thumb,spread,label] of [
  [[0],false,false,'1'],[[0,1],false,true,'2'],[[0,1],true,true,'3'],
  [[0,1,2,3],false,true,'4'],[[0,1,2,3],true,true,'5']]) {
  for(const side of ['Right','Left']) for(const angle of [-25,0,25]) for(const scale of [.5,1,2]) {
    const g=new HandGeom(transform(hand(ext,thumb,spread),angle,side==='Left',scale),side);
    assert.equal(classifyStatic(g,'NUMBERS')?.label,label,`${label} ${side} ${angle} ${scale}`); checks++;
  }
}
// Dot products in a palm frame must survive reflection AND camera roll.
const base=hand([],false); const ref=new HandGeom(base,'Right');
for(const angle of [-40,0,40]) {
  const g=new HandGeom(transform(base,angle,true),'Left');
  assert.ok(Math.abs(g.tProj-ref.tProj)<1e-10); checks++;
}
// Regression: a relaxed extended pair used to be stolen by number 1.
const pair=new HandGeom(hand([0,1],false,true),'Right');
pair.reach=[.92,.92,.4,.4];
assert.equal(numbersStatic(pair)?.label,'2'); checks++;
assert.equal(lettersStatic(pair)?.label,'V'); checks++;
// Pinch tolerance is isolated, never allowed to assign two pinching fingers.
for(let finger=0;finger<4;finger++) {
  const g=new HandGeom(hand([0,1,2,3].filter(i=>i!==finger)),'Right');
  g.pinch=[1,1,1,1]; g.pinch[finger]=.37;
  assert.equal(numbersStatic(g)?.label,String(9-finger)); checks++;
  g.pinch[(finger+1)%4]=.4;
  assert.notEqual(numbersStatic(g)?.label,String(9-finger)); checks++;
}
// All fingers extended cannot become 9 from a spuriously close thumb.
const open=new HandGeom(hand([0,1,2,3]),'Right'); open.pinch=[.2,1,1,1];
assert.equal(numbersStatic(open)?.label,'4'); checks++;
// Matched small C / relaxed O have scores that pass the unchanged .66 gate.
for(const [pinch,label] of [[[.6,.8,.9,1],'C'],[[.4,.5,.5,.5],'O']]) {
  const g=new HandGeom(hand([]),'Right');
  g.pinch=pinch; g.tipRaise=[.2,.2,.2,.2];
  const result=closedHandStatic(g);
  assert.equal(result?.label,label); assert.ok(result.conf>=.66);
  const stab=new Stabilizer(); let commits=[];
  for(let i=0;i<40;i++) {const c=stab.update(result.label);if(c)commits.push(c);}
  assert.deepEqual(commits,[label]); checks++;
}
// Distinct pair boundaries remain: horizontal H, crossed R, downward P.
const h=new HandGeom(hand([0,1]),'Right'); h.idxSide=.95; h.gapIM=.25;
assert.equal(lettersStatic(h)?.label,'H');
assert.equal(numbersStatic(h),null);
h.crossedIM=true; assert.equal(lettersStatic(h)?.label,'R');
h.crossedIM=false; h.idxUp=-.7; h.thumbOut=true;
assert.equal(lettersStatic(h)?.label,'P'); checks+=4;
console.log(`${checks} synthetic rule regression cases passed; no live accuracy claim.`);
