import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { normalizeLocalAIError } from '../web_interface/static/js/browser-ml/chat-context.js';

const read = path => readFile(new URL(`../web_interface/${path}`, import.meta.url), 'utf8');
const index = await read('index.html');
const capabilities = await read('static/js/browser-capabilities.js');
const pipeline = await read('static/js/browser-ml/index.js');
const integration = await read('static/js/browser-integration.js');
const chat = await read('static/js/chat-interface.js');

test('a dismissed compatibility banner still returns capability results', () => {
    const body = capabilities.slice(capabilities.indexOf('async function initCapabilityCheck'));
    assert.ok(body.indexOf('checkAll()') < body.indexOf("capabilityWarningDismissed"),
        'the check must run before the dismissal is consulted');
    assert.match(body, /return capabilities;/);
});

test('startup never ends on a silent dead page', () => {
    assert.doesNotMatch(index, /alert\('Failed to initialize/);
    assert.match(index, /id="startup-problem"[^>]*role="alert"/);
    assert.match(index, /window\.showVectoriaStartupProblem\(`Vectoria couldn't start/);
    assert.match(index, /document\.readyState === 'loading'\) \{\s*window\.addEventListener\('DOMContentLoaded', startVectoria/);
    // Blocked analytics must not raise the notice; only the app's own scripts do
    assert.match(index, /target\.type === 'module' \|\| \/\\\/static\\\/js\\\/\/\.test/);
});

test('a language model that fails to download does not block the map and search', () => {
    assert.match(pipeline, /skipLLM = false/);
    assert.match(pipeline, /this\.llmSetupError = error;/);
    assert.match(integration, /window\.browserCapabilities\?\.canRunLLM === false/);
    assert.match(integration, /return \{ llmError \};/);
});

test('setup failures explain what to do', () => {
    assert.match(integration, /export function describeModelSetupError/);
    assert.match(index, /Model setup failed\. \$\{describeModelSetupError\(error\)\}/);
});

test('the setup dialog closes with Escape', () => {
    assert.match(index, /event\.key === 'Escape' && modelSetupModal\?\.style\.display === 'flex'/);
});

test('a browser without WebGPU gets its own Ask message, without a pointless retry', () => {
    const diagnostic = normalizeLocalAIError(new Error('LLM initialization failed: WebGPU is not supported in your current environment, but it is necessary to run the WebLLM engine.'));
    assert.equal(diagnostic.code, 'webgpu_unavailable');
    assert.equal(diagnostic.recoverable, false);
    assert.equal(normalizeLocalAIError(new Error('GPUDevice was lost')).code, 'gpu_device_lost');
    assert.match(chat, /webgpu_unavailable: "Ask's language model needs WebGPU/);
    assert.match(chat, /message\.metadata\?\.errorCode !== 'webgpu_unavailable'/);
});
