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
const vectoria = await read('static/js/vectoria.js');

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
    assert.match(chat, /!PERMANENT_LOCAL_AI_ERRORS\.has\(message\.metadata\?\.errorCode\)/);
    assert.match(chat, /PERMANENT_LOCAL_AI_ERRORS = new Set\(\['webgpu_unavailable', 'gpu_feature_unsupported'\]\)/);
});

test('a GPU without shader-f16 is told why, at setup, on switching and in Ask', async () => {
    const message = 'This model requires feature shader-f16, which is not yet supported by this browser.';
    const error = Object.assign(new Error(message), { name: 'FeatureSupportError' });
    const diagnostic = normalizeLocalAIError(error);
    assert.equal(diagnostic.code, 'gpu_feature_unsupported');
    assert.equal(diagnostic.recoverable, false);
    assert.equal(normalizeLocalAIError(new Error(message)).code, 'gpu_feature_unsupported');
    assert.match(chat, /gpu_feature_unsupported: "This model needs 16-bit GPU shaders/);
    assert.match(integration, /requires feature shader-f16[\s\S]{0,40}\)\) \{\s*return "This GPU can't run the selected language model/);
    assert.match(capabilities, /result\.shaderF16 = Boolean\(adapter\.features\?\.has\('shader-f16'\)\)/);
    assert.match(index, /id="model-change-f16-warning" hidden/);
    assert.match(vectoria, /constraints\.requiresShaderF16 && webgpu\?\.supported && webgpu\.shaderF16 === false/);
});

test('a real model download never promises "a few seconds" or shows NaN speed', () => {
    assert.match(integration, /modelType === 'llm' && progress\.phase === 'download'[^\n]*showDownloadingHeader\(\)/);
    assert.match(integration, /function showDownloadingHeader\(\)[\s\S]{0,200}'Downloading AI Models'/);
    assert.match(integration, /phase === 'download' && elapsedSeconds >= 1/);
    assert.match(integration, /function formatBytes\(bytes\) \{\n\s*if \(!Number\.isFinite\(bytes\) \|\| bytes <= 0\) return '0 B';/);
});

test('downloaded models are protected from eviction, and an eviction is explained', () => {
    // Persistence is requested once, right after the person downloaded the models
    assert.match(integration, /requestPersistentStorage\(\);\n\s*return \{ llmError \};/);
    assert.match(integration, /localStorage\.getItem\('vectoria_persist_requested'\) === 'true'\) return;/);
    // Only a definite "missing" counts as evicted
    assert.match(integration, /\(await webLLMModelCacheState\(modelId\)\) === false/);
    assert.match(integration, /names\.includes\('transformers-cache'\)/);
    // A returning visit checks before trusting the cached flag, and re-downloads with progress when online
    assert.match(index, /const eviction = await handleEvictedModels\(\);\n\s*if \(eviction\.mustDownload\) \{\n\s*alreadyReady = false;\n\s*autoStartSetup = eviction\.online;/);
    assert.ok(index.indexOf('await handleEvictedModels()') < index.indexOf('await prepareBrowserMLFromCache()'));
    assert.match(integration, /you're offline\. Connect to the internet to download them again/);
    assert.match(integration, /map and search still work/);
    // A cached language model keeps its flag when only the embeddings were removed
    assert.match(integration, /if \(missing\.includes\('llm'\)\) \{\n\s*try \{ localStorage\.removeItem\('vectoria_models_cached'\); \} catch \(_\) \{\}/);
});

test('every module URL changes with each build, so returning visitors never mix versions', async () => {
    // Production serves /static/js as immutable for a year. A relative import
    // without ?v= stays cached across deploys, next to new modules that
    // import exports it doesn't have, and the app fails to start.
    const { readdirSync } = await import('node:fs');
    const { join } = await import('node:path');
    const { fileURLToPath } = await import('node:url');
    const root = fileURLToPath(new URL('../web_interface/static/js/', import.meta.url));
    const walk = dir => readdirSync(dir, { withFileTypes: true }).flatMap(entry => entry.isDirectory()
        ? (['node_modules', 'src', 'target'].includes(entry.name) ? [] : walk(join(dir, entry.name)))
        : entry.name.endsWith('.js') ? [join(dir, entry.name)] : []);
    const specifier = /(\bfrom\s+|\bimport\(\s*|\bnew\s+URL\(\s*)(['"`])(\.{1,2}\/[^'"`]+?\.js[^'"`]*)\2/g;
    const versions = new Set();
    let count = 0;
    for (const file of walk(root)) {
        const source = await readFile(file, 'utf8');
        for (const match of source.matchAll(specifier)) {
            count++;
            const version = match[3].match(/\?v=(\d{4}-\d{2}-\d{2}-[0-9a-z]+)$/)?.[1];
            assert.ok(version, `${file.slice(root.length)} imports ${match[3]} without a build stamp`);
            versions.add(version);
        }
    }
    assert.ok(count > 40, 'the module graph was scanned');
    const pageVersion = index.match(/\?v=(\d{4}-\d{2}-\d{2}-[0-9a-z]+)/)[1];
    assert.deepEqual([...versions], [pageVersion], 'imports and index.html share one build stamp');
    // Workers too: they are created from the same immutable directory
    assert.match(await read('static/js/browser-ml/llm-rag.js'), /new URL\('\.\/llm-worker\.js\?v=/);
});
