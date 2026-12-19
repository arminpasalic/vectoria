/**
 * Cell typing and column naming for parsed files. Kept free of the CDN
 * parsers so tests can import it directly.
 */

const PLAIN_INTEGER = /^-?(0|[1-9]\d*)$/;
const PLAIN_DECIMAL = /^-?(0|[1-9]\d*)\.\d+$/;

/**
 * Type one CSV cell. Numbers convert only when the text is a plain number,
 * so leading zeros (postcodes, IDs), exponents and long IDs stay text.
 */
export function parseCSVCell(value) {
    const text = typeof value === 'string' ? value.trim() : value;
    if (text === '') return null;
    if (typeof text !== 'string') return text;
    if (PLAIN_INTEGER.test(text) && text !== '-0') {
        const number = Number(text);
        return Number.isSafeInteger(number) ? number : value;
    }
    if (PLAIN_DECIMAL.test(text)) return Number(text);
    const lower = text.toLowerCase();
    if (lower === 'true') return true;
    if (lower === 'false') return false;
    return value;
}

/**
 * A spreadsheet date as "YYYY-MM-DD", plus " HH:MM" when it has a time.
 * SheetJS builds these Dates in local time, so read them with local getters.
 */
export function formatSheetDate(date) {
    if (Number.isNaN(date.getTime())) return '';
    const pad = n => String(n).padStart(2, '0');
    const day = `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
    const hasTime = date.getHours() || date.getMinutes();
    return hasTime ? `${day} ${pad(date.getHours())}:${pad(date.getMinutes())}` : day;
}

// Fields Vectoria sets on every document or map point. Metadata is spread over
// them, so a file column with one of these names would move points (x, y),
// replace the shown text, or be overwritten by the cluster assignment.
const RESERVED_FIELD_NAMES = new Set([
    'x', 'y', 'index', 'text', 'metadata', 'doc_id', 'chunk_id', 'color',
    // Chunks carry these; a column with the same name would lose its values
    'parent_id', 'chunk_index', 'chunk_position', 'chunk_chars',
    'cluster', 'cluster_label', 'cluster_name', 'cluster_color', 'cluster_probability',
    'cluster_keywords', 'cluster_keyword_scores', 'cluster_keywords_viz'
]);

/** A metadata key for a file column that can't collide with internal fields. */
export function safeMetadataKey(column, usedKeys = new Set()) {
    if (!RESERVED_FIELD_NAMES.has(column)) return column;
    let key = `${column} (column)`;
    for (let n = 2; usedKeys.has(key); n++) key = `${column} (column ${n})`;
    return key;
}
