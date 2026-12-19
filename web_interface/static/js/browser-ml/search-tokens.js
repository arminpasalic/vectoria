/**
 * Word tokens for keyword search, shared by BM25, the search bar and the
 * post-fusion coverage score.
 *
 * Unicode-aware: a word is a run of letters, marks and digits in any script,
 * so "København", "Отчёт" and "تحلية" stay whole. Scripts written without
 * spaces (Chinese, Japanese, Thai, Lao, Khmer, Myanmar) are split into
 * overlapping pairs of characters, the usual approach for keyword search in
 * those scripts: "研发预算" becomes 研发, 发预, 预算.
 */

const UNSPACED = '\\p{Script=Han}\\p{Script=Hiragana}\\p{Script=Katakana}\\p{Script=Thai}\\p{Script=Lao}\\p{Script=Khmer}\\p{Script=Myanmar}';
const UNSPACED_CHAR = new RegExp(`[${UNSPACED}]`, 'u');
// A run of unspaced-script characters (with their combining marks), or a run of anything else
const SCRIPT_PIECE = new RegExp(`(?:[${UNSPACED}]\\p{M}*)+|(?:(?![${UNSPACED}])[\\p{L}\\p{M}\\p{N}])+`, 'gu');
const WORD = /[\p{L}\p{M}\p{N}]+/gu;
// Keeps "e-mail", "don't" and "INV-7725" together, as the search bar always has
const JOINED_WORD = /[\p{L}\p{M}\p{N}]+(?:['’-][\p{L}\p{M}\p{N}]+)*/gu;

export function isUnspacedScript(token) {
    return UNSPACED_CHAR.test(String(token || ''));
}

function characterPairs(piece) {
    // A "character" keeps its combining marks (Thai vowel signs, tone marks)
    const units = piece.match(/\P{M}\p{M}*/gu) || [];
    if (units.length < 2) return units;
    const pairs = [];
    for (let i = 0; i < units.length - 1; i++) pairs.push(units[i] + units[i + 1]);
    return pairs;
}

/**
 * @param {string} text
 * @param {{ keepJoined?: boolean }} options keepJoined keeps words joined by
 *   a hyphen or apostrophe as one token
 * @returns {string[]} lower-cased tokens in order, duplicates kept (for term frequency)
 */
export function searchTokens(text, { keepJoined = false } = {}) {
    const normalized = String(text ?? '').normalize('NFKC').toLocaleLowerCase();
    const words = normalized.match(keepJoined ? JOINED_WORD : WORD) || [];
    const tokens = [];
    for (const word of words) {
        if (!UNSPACED_CHAR.test(word)) {
            tokens.push(word);
            continue;
        }
        for (const piece of word.match(SCRIPT_PIECE) || []) {
            if (UNSPACED_CHAR.test(piece)) tokens.push(...characterPairs(piece));
            else tokens.push(piece);
        }
    }
    return tokens;
}

// fast-search.js is a classic script and reads the tokenizer from here
if (typeof globalThis !== 'undefined') {
    globalThis.VectoriaSearchTokens = { searchTokens, isUnspacedScript };
}
