import assert from 'node:assert/strict';
import {TARGETS,summarize} from './validation.js';
assert.equal(TARGETS.LETTERS.length,26);
assert.equal(TARGETS.NUMBERS.length,10);
assert.deepEqual(TARGETS.WORDS,[...TARGETS.WORDS].sort());
const result=summarize([
  {category:'LETTERS',expected:'A',outputs:['A']},
  {category:'LETTERS',expected:'A',outputs:[]},
  {category:'LETTERS',expected:'J',outputs:['I','J']},
  {category:'WORDS',expected:'BIG',outputs:['GOOD']},
]);
assert.equal(result.accuracy,.25);
assert.equal(result.coverage,.75);
assert.equal(result.displayed_precision,.5);
assert.equal(result.per_class['LETTERS:J'].extra_outputs,1);
assert.equal(result.per_class['LETTERS:Z'].accuracy,null);
assert.equal(result.missing_classes.length,37);
assert.equal(summarize([]).accuracy,null);
console.log('Validation scoring checks passed: abstention, wrong output, duplicate commits, missing classes.');
