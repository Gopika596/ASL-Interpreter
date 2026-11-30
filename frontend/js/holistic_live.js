import {PRESENTATION_WORDS,isPresentationWord} from './word_output.js';
import {FilesetResolver,PoseLandmarker} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
import {WASM_URL,video,$} from './state.js';
import {TemporalGate} from './temporal_gate.js';
let detector=null,frames=[],generation=0,pending=false,lastSend=0;
const gate=new TemporalGate();
let vocabulary='TOP10',threshold=.65;
export const holisticReady=()=>detector!==null;
export function resetHolistic(){frames=[];generation++;gate.reset();}
export async function initHolistic(){
  const r=await fetch('/api/upgrade_status');if(!r.ok)return;
  const info=await r.json();if(!info.holistic_ready)return;
  threshold=info.top10_threshold;
  detector=await PoseLandmarker.createFromOptions(await FilesetResolver.forVisionTasks(WASM_URL),{
    baseOptions:{modelAssetPath:'/pose_landmarker.task',delegate:'GPU'},runningMode:'VIDEO',
    numPoses:1,minPoseDetectionConfidence:.5,minPosePresenceConfidence:.5,minTrackingConfidence:.5});
  $('wordBadge').textContent=`WORDS: ${PRESENTATION_WORDS.filter(w=>info.labels.includes(w)).length}`;

}
export function processHolistic(ts,hands,commit){
  if(!detector)return;
  if(!hands.length){resetHolistic();return;}
  const result=detector.detectForVideo(video,ts),pose=result.landmarks?.[0];
  const f={ts,aspect:video.videoWidth/video.videoHeight};
  for(const h of hands)f[h.handedness.toLowerCase()]=h.rawLm||h.lm;
  if(pose && [0,11,12].every(i=>pose[i].visibility>=.5))f.pose=[0,11,12].map(i=>[pose[i].x,pose[i].y,pose[i].z]);
  frames.push(f);frames=frames.filter(f=>f.ts>=ts-2100).slice(-300);
  if(pending||ts-lastSend<500||frames.at(-1).ts-frames[0].ts<1800)return;
  pending=true;lastSend=ts;const epoch=generation;
  document.dispatchEvent(new CustomEvent('signlang:word-window',{detail:{
    ts,source:'holistic',pipeline:'holistic146-v2',frames,mode:vocabulary,threshold}}));
  fetch('/api/predict_holistic',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({frames,mode:vocabulary,threshold})})
    .then(async r=>{if(!r.ok)throw new Error('Word inference unavailable');return r.json();})
    .then(r=>{
      if(epoch!==generation)return;
      if (!isPresentationWord(r.label)) r={...r,label:null};
      const accepted=gate.update(r.label);
      if(accepted)commit(accepted);
      const confirmed=!!r.label && gate.locked===r.label;
      $('currentSign').textContent=confirmed?r.label:r.label?'Hold to confirm':
        r.reason==='outside_vocabulary'?'Not a supported word':'Word not recognized confidently';
      $('confFill').style.width=`${Math.max(0,Math.min(1,r.confidence||0))*100}%`;
      $('confText').textContent=confirmed?`${Math.round(r.confidence*100)}%`:
        `Unconfirmed: ${r.candidate||r.label||'—'} · ${Math.round((r.confidence||0)*100)}%`;
      // The validation recorder can inspect rejected guesses without committing them.
      document.dispatchEvent(new CustomEvent('signlang:word-result',{detail:{
        ts,label:r.label,confidence:r.confidence,candidate:r.candidate,
        candidates:r.candidates,reason:r.reason,threshold:r.threshold,source:'holistic'}}));
    }).catch(()=>{if(epoch===generation){gate.reset();$('currentSign').textContent='Word inference unavailable';}})
    .finally(()=>{pending=false;});
}
