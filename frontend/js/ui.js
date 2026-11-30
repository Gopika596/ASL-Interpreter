/**
 * UI rendering: sign-reference guide, sign dictionary panel,
 * and dataset pipeline status display.
 */
import { $ } from "./state.js";
import { PRESENTATION_WORDS } from './word_output.js';
import { ASLEngine, GUIDE_GROUPS } from "./asl_engine.js";

const dictPanel = $("dictPanel");
const dictList = $("dictList");
const dictSearch = $("dictSearch");

let dictData = null;

export function renderGuide() {
    const host = $("guideGroups");
    host.innerHTML = GUIDE_GROUPS.map((grp) => `
        <div class="guide-group">
            <h3>${grp.name}</h3>
            <ul class="gesture-list">
                ${grp.items.map((g) =>
                    `<li><b>${g[0]}</b><span>${g[1]}</span></li>`).join("")}
            </ul>
        </div>`).join("");
}

export async function loadDatasetStatus() {
    try {
        const ds = await (await fetch("/api/dataset_status")).json();
        $("dsPlanned").textContent = ds.planned;
        $("dsClips").textContent = `${ds.downloaded} / ${ds.planned}`;
        $("dsWords").textContent = ds.words;
        $("dsSeqs").textContent = ds.sequences;
        $("dsClipBar").style.width =
            (ds.planned ? Math.min(100, 100 * ds.downloaded / ds.planned) : 0) + "%";
        $("dsPlanBar").style.width = "100%";
    } catch { /* dashboard is non-critical */ }
}

function renderDict() {
    const q = (dictSearch.value || "").trim().toLowerCase();
    const items = (dictData || []).filter((s) =>
        !q || s.label.toLowerCase().includes(q) ||
        s.how.toLowerCase().includes(q) || s.category.toLowerCase().includes(q));
    if (!items.length) {
        dictList.innerHTML = '<p class="hint">No sign matches that search.</p>';
        return;
    }
    let html = "";
    let lastCat = null;
    for (const s of items) {
        if (s.category !== lastCat) {
            html += `<div class="dict-cat">${s.category}</div>`;
            lastCat = s.category;
        }
        html += `<div class="dict-item"><b>${s.label}</b><span>${s.how}</span></div>`;
    }
    dictList.innerHTML = html;
}

export async function openDict() {
    dictPanel.classList.add("open");
    if (!dictData) {
        try {
            const res = await (await fetch("/api/dictionary")).json();
            const allowed = new Set([...'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', ...PRESENTATION_WORDS]);
            dictData = (res.signs || []).filter(s => allowed.has(s.label));
        } catch {
            dictData = [];
        }
    }
    renderDict();
}

export { renderDict };
