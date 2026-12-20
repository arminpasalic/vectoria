/** Pure post-fusion coverage scoring and diversity selection. */

import { isUnspacedScript, searchTokens } from './search-tokens.js?v=2026-12-20-8484561';

function normalize(value) {
    return String(value ?? '').normalize('NFKC').toLocaleLowerCase().replace(/\s+/gu, ' ').trim();
}

// Chinese, Japanese and Thai have no spaces, so they count as character pairs
function tokens(value) {
    return searchTokens(normalize(value), { keepJoined: true });
}

// Short words carry little meaning, except numbers and character pairs
function isMeaningful(token) {
    return token.length > 2 || /\d/u.test(token) || isUnspacedScript(token);
}

function meaningfulQueryTerms(query) {
    return [...new Set(tokens(query).filter(isMeaningful))];
}

function resultText(result) {
    const chunks = Array.isArray(result?.chunks)
        ? result.chunks.map(chunk => chunk?.text || chunk?.metadata?.text || '').filter(Boolean)
        : [];
    return chunks.length ? chunks.join(' ') : String(result?.text || result?.metadata?.text || '');
}

export function queryCoverageScore(query, result) {
    const queryText = normalize(query);
    const text = normalize(resultText(result));
    if (!queryText || !text) return 0;
    const terms = meaningfulQueryTerms(queryText);
    const textTokens = new Set(tokens(text));
    const termCoverage = terms.length ? terms.filter(term => textTokens.has(term)).length / terms.length : 0;
    const protectedTerms = queryText.match(/(?:[$€£¥]\s*)?\b\d[\d.,:/-]*(?:\s*%)?|\b(?=[\p{L}\p{N}_-]*\p{L})(?=[\p{L}\p{N}_-]*\p{N})[\p{L}\p{N}_-]{3,}\b/gu) || [];
    const protectedCoverage = protectedTerms.length
        ? protectedTerms.filter(term => text.includes(normalize(term))).length / protectedTerms.length
        : termCoverage;
    const phrases = queryText.match(/["“][^"”]{2,}["”]/gu) || [];
    const phraseCoverage = phrases.length
        ? phrases.filter(phrase => text.includes(normalize(phrase).replace(/^['"“]|['"”]$/gu, ''))).length / phrases.length
        : termCoverage;
    return Math.max(0, Math.min(1, (termCoverage * 0.6) + (protectedCoverage * 0.25) + (phraseCoverage * 0.15)));
}

// Identifiers are what embeddings blur together: INV-7713 and INV-7714 sit
// side by side in vector space. Letters mixed with digits, or long numbers
// (order and account numbers); plain years like 2026 are not identifiers.
function identifierKey(token) {
    return token.replace(/['’-]/gu, '');
}

export function queryIdentifiers(query) {
    return [...new Set(tokens(query)
        .map(identifierKey)
        .filter(token => (/\p{L}/u.test(token) && /\p{N}/u.test(token) && token.length >= 3) || /^\p{N}{5,}$/u.test(token)))];
}

export function identifierCoverage(identifiers, result) {
    if (!identifiers.length) return 0;
    const present = new Set(tokens(resultText(result)).map(identifierKey));
    return identifiers.filter(identifier => present.has(identifier)).length / identifiers.length;
}

export function lexicalSimilarity(left, right) {
    const a = new Set(tokens(resultText(left)).filter(isMeaningful));
    const b = new Set(tokens(resultText(right)).filter(isMeaningful));
    if (!a.size || !b.size) return 0;
    let intersection = 0;
    for (const token of a) if (b.has(token)) intersection++;
    return intersection / (a.size + b.size - intersection);
}

function normalizedRankScore(result, index, results) {
    const numeric = Number(result?.score);
    const scores = results.map(entry => Number(entry?.score)).filter(Number.isFinite);
    if (Number.isFinite(numeric) && scores.length > 1) {
        const min = Math.min(...scores);
        const max = Math.max(...scores);
        if (max > min) return (numeric - min) / (max - min);
    }
    return 1 - (index / Math.max(1, results.length));
}

export function rerankAndDiversify(results, query, {
    maxResults = 5,
    relevanceWeight = 0.82,
    weakTailRatio = 0.35,
    duplicateThreshold = 0.9
} = {}) {
    const source = Array.isArray(results) ? results.filter(Boolean) : [];
    if (!source.length) return [];
    const identifiers = queryIdentifiers(query);
    const scored = source.map((result, index) => {
        const coverage = queryCoverageScore(query, result);
        const rankScore = normalizedRankScore(result, index, source);
        // An exact identifier match outranks any candidate without it
        const identifierMatch = identifierCoverage(identifiers, result);
        const relevance = (rankScore * 0.75) + (coverage * 0.25) + identifierMatch;
        return { result, coverage, rankScore, relevance, identifierMatch, originalRank: index };
    }).sort((a, b) => b.relevance - a.relevance || a.originalRank - b.originalRank);

    const strongest = scored[0]?.relevance || 0;
    const eligible = scored.filter((entry, index) => index === 0
        || entry.coverage > 0
        || entry.relevance >= strongest * weakTailRatio);
    const selected = [];
    while (eligible.length && selected.length < Math.max(1, maxResults)) {
        let bestIndex = -1;
        let bestScore = -Infinity;
        eligible.forEach((entry, index) => {
            const maxSimilarity = selected.length
                ? Math.max(...selected.map(chosen => lexicalSimilarity(entry.result, chosen.result)))
                : 0;
            if (maxSimilarity >= duplicateThreshold && selected.length) return;
            const mmr = (relevanceWeight * entry.relevance) - ((1 - relevanceWeight) * maxSimilarity);
            if (mmr > bestScore) {
                bestScore = mmr;
                bestIndex = index;
            }
        });
        if (bestIndex < 0) break;
        const [chosen] = eligible.splice(bestIndex, 1);
        if (!chosen) break;
        chosen.result.retrieval_quality = {
            coverage: chosen.coverage,
            identifier_match: chosen.identifierMatch,
            normalized_rank: chosen.rankScore,
            relevance: chosen.relevance,
            original_rank: chosen.originalRank
        };
        selected.push(chosen);
    }
    return selected.map(entry => entry.result);
}
