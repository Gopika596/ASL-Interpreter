/** 81-feature random forest, exported from sklearn. No guessed/fabricated weights. */
export function handFeatures(points, handedness) {
  if (!Array.isArray(points)||points.length!==21||points.some(p=>p.length!==3||p.some(v=>!Number.isFinite(v)))) return null;
  const sub=(a,b)=>a.map((x,i)=>x-b[i]),norm=a=>Math.hypot(...a);
  const scale=norm(sub(points[9],points[0])); if(scale<1e-6)return null;
  const p=points.map(q=>sub(q,points[0]).map((v,i)=>v/scale*(i===0&&handedness==='Left'?-1:1)));
  const out=p.flat();
  for(const f of [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]) {
    for(let j=0;j<2;j++) {
      const u=sub(p[f[j+1]],p[f[j]]),v=sub(p[f[j+2]],p[f[j+1]]);
      out.push(Math.max(-1,Math.min(1,u.reduce((s,x,i)=>s+x*v[i],0)/Math.max(norm(u)*norm(v),1e-9))));
    }
  }
  const tips=[4,8,12,16,20];
  tips.forEach((a,i)=>tips.slice(i+1).forEach(b=>out.push(norm(sub(p[a],p[b])))));
  return out;
}
let models=null;
const thresholds={};
export function staticThreshold(mode) {return thresholds[mode] ?? models?.[mode]?.threshold ?? .65;}
export function setStaticThreshold(mode,value) {
  if(!['LETTERS','NUMBERS'].includes(mode)||!Number.isFinite(value)||value<0||value>1)throw new RangeError('Invalid static threshold');
  thresholds[mode]=value;
}
export const staticClassifierReady=()=>models!==null;
export async function loadStaticClassifier() {
  const response=await fetch('/models/static_classifier.json');
  if(!response.ok)return false;
  const data=await response.json();
  if(data.version!=='worldhand81-v2'||!data.models?.LETTERS||!data.models?.NUMBERS)throw new Error('Static model contract mismatch');
  models=data.models; return true;
}
export function predictStatic(points,handedness,mode) {
  return predictFeatures(handFeatures(points,handedness),mode);
}
export function predictFeatures(x,mode) {
  const model=models?.[mode];
  if(!model||!x)return null;
  const scores=Array(model.labels.length).fill(0);
  for(const t of model.trees) {
    let n=0;
    while(t.left[n]!==-1)n=x[t.feature[n]]<=t.threshold[n]?t.left[n]:t.right[n];
    t.value[n].forEach((v,i)=>scores[i]+=v/model.trees.length);
  }
  const index=scores.indexOf(Math.max(...scores));
  return {label:model.labels[index],conf:scores[index],threshold:staticThreshold(mode),source:'classifier'};
}
