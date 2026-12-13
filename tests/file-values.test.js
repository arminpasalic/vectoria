import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { parseCSVCell, formatSheetDate, safeMetadataKey } from '../web_interface/static/js/browser-ml/file-values.js';

const processor = await readFile(new URL('../web_interface/static/js/browser-ml/file-processor.js', import.meta.url), 'utf8');
const pipeline = await readFile(new URL('../web_interface/static/js/browser-ml/index.js', import.meta.url), 'utf8');

test('CSV cells keep leading zeros, exponents and long IDs as text', () => {
    assert.equal(parseCSVCell('02139'), '02139');
    assert.equal(parseCSVCell('007'), '007');
    assert.equal(parseCSVCell('1e5'), '1e5');
    assert.equal(parseCSVCell('0x1F'), '0x1F');
    assert.equal(parseCSVCell('-0'), '-0');
    assert.equal(parseCSVCell('12345678901234567890'), '12345678901234567890');
});

test('CSV cells still type plain numbers, booleans and blanks', () => {
    assert.equal(parseCSVCell('2007'), 2007);
    assert.equal(parseCSVCell('-42'), -42);
    assert.equal(parseCSVCell('4.50'), 4.5);
    assert.equal(parseCSVCell(' 3 '), 3);
    assert.equal(parseCSVCell('TRUE'), true);
    assert.equal(parseCSVCell('false'), false);
    assert.equal(parseCSVCell(''), null);
    assert.equal(parseCSVCell('yes'), 'yes');
});

test('spreadsheet dates read as calendar dates, with a time only when set', () => {
    assert.equal(formatSheetDate(new Date(2024, 2, 15)), '2024-03-15');
    assert.equal(formatSheetDate(new Date(2023, 11, 24, 18, 0)), '2023-12-24 18:00');
    assert.equal(formatSheetDate(new Date(NaN)), '');
    assert.match(processor, /XLSX\.read\(buffer, \{ type: 'array', cellDates: true \}\)/);
});

test('file columns named like internal fields are renamed, not overwritten', () => {
    for (const column of ['x', 'y', 'text', 'cluster', 'doc_id', 'color', 'metadata']) {
        assert.equal(safeMetadataKey(column), `${column} (column)`);
    }
    assert.equal(safeMetadataKey('x', new Set(['x (column)'])), 'x (column 2)');
    assert.equal(safeMetadataKey('region'), 'region');
    assert.equal(safeMetadataKey('Text'), 'Text');
});

test('unusable files fail with a message people can act on', () => {
    assert.match(processor, /'This file has column headers but no rows\.'/);
    assert.match(pipeline, /const MIN_DOCUMENTS = 3;/);
    assert.match(pipeline, /needs at least \$\{MIN_DOCUMENTS\} rows with text/);
});
