export const PRESENTATION_WORDS = Object.freeze(['BIG', 'BLACK', 'BOOK', 'BORED']);
export const isPresentationWord = word => PRESENTATION_WORDS.includes(word);

/** Sentence and speech output for an accepted model word. */

export function appendWord(sentence, word) {
    const prefix = String(sentence || "").trimEnd();
    return `${prefix}${prefix ? " " : ""}${word} `;
}

/**
 * Commit one accepted label to state, render it, then speak the same text.
 * Dependencies are supplied by translator.js so this path stays testable.
 */
export function commitWord(word, { state, updateSentenceUI, speak }) {
    if (!isPresentationWord(word)) return;
    state.sentence = appendWord(state.sentence, word);
    updateSentenceUI();
    speak(word);
}
