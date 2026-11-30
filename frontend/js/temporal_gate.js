/** Short-window majority; uncertainty is a missed vote, not a physical release. */
export class TemporalGate {
  constructor(required=2,window=3) {this.required=required;this.window=window;this.reset();}
  reset(){this.votes=[];this.locked=null;this.misses=0;this.progress=0;}
  update(label){
    if(!label){
      this.votes.push(null);if(this.votes.length>this.window)this.votes.shift();
      this.progress=0;this.misses++;return null;
    }
    this.misses=0;
    this.votes.push(label);if(this.votes.length>this.window)this.votes.shift();
    const n=this.votes.filter(l=>l===label).length;this.progress=Math.min(1,n/this.required);
    if(n<this.required || label===this.locked)return null;
    this.locked=label;this.votes=[];return label;
  }
}
