/** Check the nested WebSocket shape, finite values, and actual hand presence. */
export function validWordSequence(left, right) {
  const valid = seq => Array.isArray(seq) && seq.length === 30 && seq.every(frame =>
    Array.isArray(frame) && frame.length === 21 && frame.every(point =>
      Array.isArray(point) && point.length === 3 && point.every(Number.isFinite)));
  return valid(left) && valid(right) &&
    [left,right].some(seq => seq.some(frame => frame.some(p => p.some(v => v !== 0))));
}
