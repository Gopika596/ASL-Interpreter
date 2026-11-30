/** Verify a model label reaches sentence construction and speech unchanged. */

const output = await import("./word_output.js").catch(() => ({}));
let passed = 0;
let failed = 0;

function assert(condition, message) {
    if (condition) passed++;
    else {
        failed++;
        console.error(`FAIL: ${message}`);
    }
}

assert(typeof output.commitWord === "function",
    "word output exposes the production commit-and-speak path");
if (typeof output.commitWord === "function") {
    const state = { sentence: "I LEARN " };
    const rendered = [];
    const spoken = [];
    output.commitWord("BOOK", {
        state,
        updateSentenceUI: () => rendered.push(state.sentence),
        speak: (text) => spoken.push(text),
    });
    assert(state.sentence === "I LEARN BOOK ",
        "model spelling is appended exactly to sentence text");
    assert(rendered[0] === "I LEARN BOOK ",
        "sentence UI receives the exact committed spelling");
    assert(spoken[0] === "BOOK",
        "speech receives the exact committed spelling");
}

console.log(`Results: ${passed} passed, ${failed} failed`);
if (failed) process.exit(1);

const unchanged={sentence:'BOOK '};let called=false;
output.commitWord('BIRD',{state:unchanged,updateSentenceUI:()=>called=true,speak:()=>called=true});
if(called||unchanged.sentence!=='BOOK ')throw new Error('Removed word reached output');
