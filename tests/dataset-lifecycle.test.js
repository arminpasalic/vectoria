import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const read = path => readFile(new URL(`../web_interface/${path}`, import.meta.url), 'utf8');
const [pipeline, storage, vectoria, integration, index] = await Promise.all([
    read('static/js/browser-ml/index.js'),
    read('static/js/browser-ml/storage.js'),
    read('static/js/vectoria.js'),
    read('static/js/browser-integration.js'),
    read('index.html')
]);

test('rows with identical text are kept and only counted', () => {
    assert.doesNotMatch(pipeline, /_deduplicateDocuments/);
    assert.match(pipeline, /const duplicatesRemoved = this\._countRepeatedTexts\(documents\)/);
    assert.match(vectoria, /All rows were kept, so counts stay accurate/);
});

test('cluster labels are saved with their dataset and restored on open', () => {
    assert.match(storage, /async saveClusterLabels\(datasetId, labels\)/);
    assert.match(pipeline, /if \(persist\) this\._persistClusterLabels\(\)/);
    assert.match(pipeline, /data\.metadata\?\.customClusterLabels \|\| \[\]/);
    assert.match(vectoria, /pipeline\?\.removeCustomClusterLabel\?\.\(clusterId\)/);
});

test('saved datasets reopen from the upload screen', () => {
    assert.match(index, /id="new-dataset-btn"/);
    assert.match(index, /id="recent-datasets"[^>]*hidden/);
    assert.match(vectoria, /await pipeline\.loadDataset\(datasetId\)/);
    assert.match(vectoria, /dataset\.fileName !== SAMPLE_DATASET_FILE/);
    // Deleting is confirmed inline, never with a blocking native dialog
    const deleteFlow = vectoria
        .slice(vectoria.indexOf('function confirmDeleteSavedDataset'), vectoria.indexOf('async function openSavedDataset'))
        .replace(/\/\/.*$/gm, '');
    assert.doesNotMatch(deleteFlow, /window\.confirm|[^.]confirm\(/);
});

test('"Leave site?" only guards a running processing job', () => {
    assert.doesNotMatch(vectoria, /addEventListener\('beforeunload'/);
    assert.match(integration, /window\.addEventListener\('beforeunload', window\._processingBeforeUnload\)/);
});

test('MCP searches return data without changing the page', () => {
    assert.match(integration, /updateUI = true/);
    assert.match(integration, /if \(!updateUI\) return payload;/);
    assert.match(integration, /updateUI: body\.source !== 'mcp'/);
    // Only searches are tagged, so other bodies such as a config stay untouched
    assert.match(index, /url\.includes\('\/search'\) \? \{ \.\.\.params, source: 'mcp' \} : params/);
});
