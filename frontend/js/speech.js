/**
 * Speech synthesis — uses the Web Speech API.
 * The browser speaks the text aloud in the selected language.
 */
import { $ } from "./state.js";

export function speak(text) {
    if (!text.trim()) return;
    const u = new SpeechSynthesisUtterance(text);
    u.lang = $("langSelect").value || "en-US";
    speechSynthesis.cancel();
    speechSynthesis.speak(u);
}