/** Opt-in landmark capture in the existing validation panel. No images or uploads. */
import {TARGETS} from './validation.js';

export class LiveCapture {
  constructor() { this.options = null; this.active = null; }
  configure(options) {
    if (this.active) throw new Error('Finish the current attempt first.');
    if (options.consent !== true || !options.signer?.trim() || !options.session?.trim() ||
        !['train','validation','test'].includes(options.split)) {
      throw new Error('Require consent:true, anonymous signer, session, and train/validation/test split.');
    }
    this.options = {...options, signer:options.signer.trim(), session:options.session.trim()};
  }
  begin(category, label) {
    if (!this.options) return;
    if (!TARGETS[category]?.includes(label)) throw new Error('Unknown target.');
    this.active = {version:1, provenance:'consented-local-webcam', ...this.options,
      category, label, pipeline:'browser-ema045-left-first-30-v1', frames:[], windows:[], responses:[]};
  }
  add(kind, detail) {
    if (!this.active) return;
    // Bound memory. A truncated attempt must never silently become training data.
    if (this.active.frames.length >= 3600) {this.active.truncated=true; return;}
    this.active[kind].push(JSON.parse(JSON.stringify(detail)));
  }
  finish() { const value=this.active; this.active=null; return value; }
  disable() { if (this.active) throw new Error('Finish the current attempt first.'); this.options=null; }
}

export const liveCapture = new LiveCapture();
if (typeof window !== 'undefined') {
  window.signlangCapture = liveCapture;
  for (const [event,kind] of [['frame','frames'],['word-window','windows'],['word-result','responses']]) {
    document.addEventListener('signlang:'+event, e=>liveCapture.add(kind,e.detail));
  }
}
