import fs from 'node:fs';
import assert from 'node:assert/strict';
import {loadStaticClassifier,predictFeatures} from '../frontend/js/static_classifier.js';
globalThis.fetch=async()=>({ok:true,json:async()=>JSON.parse(fs.readFileSync('frontend/models/static_classifier.json','utf8'))});
await loadStaticClassifier();
const rows=JSON.parse(fs.readFileSync('ml_pipeline/models/static_upgrade/parity.json','utf8'));
for(const row of rows){
  const result=predictFeatures(row.features,row.mode);
  assert.equal(result.label,row.label);
  assert.ok(Math.abs(result.conf-row.confidence)<1e-6);
}
console.log(`${rows.length} real validation predictions match the browser JSON forest.`);
