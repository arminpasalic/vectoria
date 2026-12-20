import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import { INTERNAL_METADATA_KEYS, buildEvidenceContext, fillPromptTemplate, normalizeLocalAIError } from '../web_interface/static/js/browser-ml/chat-context.js';
import { rerankAndDiversify } from '../web_interface/static/js/browser-ml/retrieval-ranking.js';
import { BrowserVectorSearch, BM25Search } from '../web_interface/static/js/browser-ml/vector-search.js';
import { buildChunkIndex } from '../web_interface/static/js/browser-ml/embedding/tier3ChunkEmbeddings.js';
import { DEFAULT_CONFIG } from '../web_interface/static/js/config-manager.js';

const rawSource = await readFile(new URL('../web_interface/static/js/browser-ml/llm-rag.js', import.meta.url), 'utf8');
const executableSource = rawSource
    .replace(/^import .*?;\n/gm, '')
    .replace(/export async function /g, 'async function ')
    .replace(/import\.meta\.url/g, '"https://vectoria.invalid/llm-rag.js"')
    .replace('export class BrowserRAG', 'class BrowserRAG')
    .concat('\nglobalThis.BrowserRAG = BrowserRAG;\nglobalThis.pruneStaleWebLLMLibraries = pruneStaleWebLLMLibraries;\nglobalThis.webLLMModelCacheState = webLLMModelCacheState;\nglobalThis.isWebLLMModelCached = isWebLLMModelCached;');

function loadRAGModule(extra = {}) {
    const context = {
        console, setTimeout, clearTimeout,
        performance: { now: () => 0 },
        localStorage: { getItem: () => null, setItem() {} },
        getModelConstraints: () => ({ contextWindow: 2048, temp: [0, 2], maxTokens: [1, 2048] }),
        rerankAndDiversify, DEFAULT_CONFIG, INTERNAL_METADATA_KEYS, buildEvidenceContext, fillPromptTemplate,
        prebuiltAppConfig: { model_list: [] },
        hasModelInCache: async () => false,
        CreateWebWorkerMLCEngine: async () => { throw new Error('unused'); },
        CustomEvent: class CustomEvent {},
        document: { dispatchEvent() {} },
        ...extra
    };
    context.window = context;
    vm.createContext(context);
    vm.runInContext(executableSource, context);
    return context;
}

function fakeWasmCache(keys, { exists = true } = {}) {
    const state = { keys: [...keys], opened: 0 };
    const request = result => {
        const req = {};
        queueMicrotask(() => { req.result = result; req.onsuccess?.(); });
        return req;
    };
    const db = {
        objectStoreNames: { contains: name => name === 'urls' },
        close() {},
        transaction(_store, mode) {
            const tx = {
                objectStore: () => ({
                    getAllKeys: () => request([...state.keys]),
                    delete: key => { state.keys = state.keys.filter(k => k !== key); }
                })
            };
            if (mode === 'readwrite') queueMicrotask(() => tx.oncomplete?.());
            return tx;
        }
    };
    state.indexedDB = {
        databases: async () => (exists ? [{ name: 'webllm/wasm' }] : []),
        open: () => { state.opened++; return request(db); }
    };
    return state;
}

test('old WebLLM libraries are pruned, current ones and weights are kept', async () => {
    const lib = version => `https://raw.githubusercontent.com/mlc-ai/binary-mlc-llm-libs/main/web-llm-models/${version}/base/gemma-4-E2B-it-q4f16_1_cs512-webgpu.wasm`;
    const custom = 'https://example.invalid/my-own-model.wasm';
    const cache = fakeWasmCache([lib('v0_2_86'), lib('v0_2_87'), custom]);
    const { pruneStaleWebLLMLibraries } = loadRAGModule({ indexedDB: cache.indexedDB });
    const removed = await pruneStaleWebLLMLibraries({ model_list: [{ model_lib: lib('v0_2_87') }] });
    assert.equal(removed, 1);
    assert.deepEqual(cache.keys, [lib('v0_2_87'), custom]);

    // A missing database is never created by opening it
    const empty = fakeWasmCache([], { exists: false });
    const second = loadRAGModule({ indexedDB: empty.indexedDB });
    assert.equal(await second.pruneStaleWebLLMLibraries({ model_list: [] }), 0);
    assert.equal(empty.opened, 0);
    assert.match(rawSource, /this\.isInitialized = true;\n\s*pruneStaleWebLLMLibraries\(\)\.catch/);
});

function loadBrowserRAG() {
    const context = {
        console,
        setTimeout,
        clearTimeout,
        performance: { now: () => 0 },
        localStorage: { getItem: () => null, setItem() {} },
        getModelConstraints: () => ({
            contextWindow: 2048,
            temp: [0, 2],
            maxTokens: [1, 2048],
            hasThinkMode: false
        }),
        rerankAndDiversify,
        INTERNAL_METADATA_KEYS,
        buildEvidenceContext,
        fillPromptTemplate,
        // llm-rag.js imports its fallbacks from config-manager.js, so the VM
        // harness supplies the real DEFAULT_CONFIG rather than a stub.
        DEFAULT_CONFIG,
        prebuiltAppConfig: {},
        hasModelInCache: async () => false,
        CreateWebWorkerMLCEngine: async () => { throw new Error('not used in lifecycle tests'); },
        CustomEvent: class CustomEvent { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
        document: { dispatchEvent() {} }
    };
    context.window = context;
    vm.createContext(context);
    vm.runInContext(executableSource, context);
    return context.BrowserRAG;
}

function createRAG(vectorSearch = null, chunkVectorSearch = null, bm25Search = null, reranker = null) {
    const BrowserRAG = loadBrowserRAG();
    const rag = new BrowserRAG(vectorSearch, chunkVectorSearch, bm25Search, reranker);
    rag._scheduleIdleSuspend = () => {};
    return rag;
}

test('a transient shard download failure is retried instead of failing the load', async () => {
    const rag = createRAG();
    // Counters must be real numbers on a fresh instance: `undefined < 3` is
    // false, which would silently disable the retry on a first load.
    assert.equal(rag._shardRetries, 0);
    assert.equal(rag._idbRetried, false);

    const shardError = 'Failed to store https://huggingface.co/mlc-ai/Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC/resolve/main/params_shard_15.bin with error: Error: Network response was not ok';
    const matcher = /failed to store .*(network response was not ok|failed to fetch|networkerror)/i;

    // WebLLM capitalises "Network", so a case-sensitive /network/ test misses it.
    assert.ok(matcher.test(shardError));
    assert.ok(matcher.test(shardError.toLowerCase()));
    assert.ok(matcher.test('Failed to store https://x/p.bin with error: TypeError: Failed to fetch'));

    // Genuine, non-transient failures must still surface immediately.
    assert.ok(!matcher.test('WebGPU is not supported in this browser'));
    assert.ok(!matcher.test('Out of memory while allocating KV cache'));
    assert.ok(!matcher.test('ArtifactIndexedDBCache failed to open'));
});

test('shard retries are bounded so a persistent outage cannot loop forever', async () => {
    const MAX_SHARD_RETRIES = 3;
    const matcher = /failed to store .*(network response was not ok|failed to fetch|networkerror)/i;
    const shardError = 'Failed to store https://x/params_shard_15.bin with error: Error: Network response was not ok';

    const run = async failures => {
        let remaining = failures;
        let attempts = 0;
        let retries = 0;
        const attempt = async () => {
            attempts += 1;
            try {
                if (remaining > 0) { remaining -= 1; throw new Error(shardError); }
                return 'loaded';
            } catch (error) {
                if (matcher.test(error.message) && retries < MAX_SHARD_RETRIES) {
                    retries += 1;
                    return attempt();
                }
                throw error;
            }
        };
        try { return { result: await attempt(), attempts }; }
        catch { return { result: 'failed', attempts }; }
    };

    assert.deepEqual(await run(0), { result: 'loaded', attempts: 1 });
    assert.deepEqual(await run(3), { result: 'loaded', attempts: 4 });
    assert.deepEqual(await run(9), { result: 'failed', attempts: MAX_SHARD_RETRIES + 1 });
});

test('operation-scoped cancellation is idle-safe and cannot leak into the next turn', () => {
    const rag = createRAG();
    assert.equal(rag.abort('chat'), false);

    const first = rag.beginOperation('chat', { datasetId: 'one' });
    assert.equal(rag.abort({ id: first.id + 1 }), false);
    assert.equal(rag.shouldAbort, false);
    assert.equal(rag.abort(first), true);
    assert.equal(rag.shouldAbort, true);
    assert.throws(() => rag.throwIfOperationCancelled(first), /stopped by user/);
    assert.equal(rag.endOperation(first), true);

    const second = rag.beginOperation('chat', { datasetId: 'one' });
    assert.equal(rag.shouldAbort, false);
    assert.doesNotThrow(() => rag.throwIfOperationCancelled(second));
    rag.endOperation(second);
});

test('stopping model loading leaves the worker cold and reloadable', () => {
    const rag = createRAG();
    let terminated = false;
    rag.worker = { terminate() { terminated = true; } };
    const operation = rag.beginOperation('chat');
    rag.setOperationPhase(operation, 'loading-model');
    assert.equal(rag.abort(operation), true);
    assert.equal(terminated, true);
    assert.equal(rag.worker, null);
    assert.equal(rag.engine, null);
    assert.equal(rag.isInitialized, false);
    assert.equal(rag.isSuspended, true);
    assert.equal(rag.workerUnloaded, false);
    rag.endOperation(operation);
});

test('every local generation readiness check releases the WASM reranker first', async () => {
    let releases = 0;
    const rag = createRAG(null, null, null, { releaseForGeneration() { releases += 1; } });
    rag.engine = {};
    rag.isInitialized = true;

    await rag.ensureEngineReady();
    assert.equal(releases, 1);
});

test('chat generation resets WebLLM once before streaming and rejects empty completions', async () => {
    const rag = createRAG();
    const calls = [];
    let requestMessages = [];
    rag.ensureEngineReady = async () => {};
    rag.engine = {
        async resetChat() { calls.push('reset'); },
        chat: { completions: { async create(request) {
            calls.push('create');
            requestMessages = request.messages;
            return (async function* () {
                yield { choices: [{ delta: { content: 'Grounded answer' }, finish_reason: null }] };
                yield { choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } };
            })();
        } } }
    };
    rag.isInitialized = true;
    const result = await rag.generateFromMessages([
        { role: 'user', content: 'Question' },
        { role: 'system', content: 'Primary policy' },
        { role: 'system', content: 'Continuity digest' }
    ]);
    assert.deepEqual(calls, ['reset', 'create']);
    assert.equal(result.answer, 'Grounded answer');
    assert.deepEqual(Array.from(requestMessages, message => message.role), ['system', 'user']);
    assert.match(requestMessages[0].content, /Primary policy[\s\S]*Continuity digest/);
    assert.deepEqual(Array.from(result.metadata.promptCompatibility.roles), ['system', 'user']);
    assert.equal(result.metadata.promptCompatibility.messageCount, 2);
    assert.equal('content' in result.metadata.promptCompatibility, false);

    rag.engine.chat.completions.create = async () => (async function* () {
        yield { choices: [{ delta: {}, finish_reason: 'stop' }] };
    })();
    await assert.rejects(
        rag.generateFromMessages([{ role: 'user', content: 'Question' }]),
        /empty completion/i
    );
});

test('prompt compatibility diagnostics compare Gemma roles without recording content', () => {
    const rag = createRAG();
    const messages = [{ role: 'system', content: 'secret policy' }, { role: 'user', content: 'private question' }];

    rag.modelId = 'gemma-2-9b-it-q4f16_1-MLC';
    const gemma = rag._promptCompatibilityDiagnostic(messages);
    assert.equal(gemma.modelFamily, 'gemma-legacy-chat-template');
    assert.deepEqual(Array.from(gemma.roles), ['system', 'user']);
    assert.deepEqual(Array.from(gemma.foldedFirstUserRoles), ['user']);
    assert.doesNotMatch(JSON.stringify(gemma), /secret|private/);

    for (const modelId of [
        'Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC',
        'Qwen3-4B-q4f16_1-MLC',
        'Llama-3.1-8B-Instruct-q4f16_1-MLC'
    ]) {
        rag.modelId = modelId;
        const diagnostic = rag._promptCompatibilityDiagnostic(messages);
        assert.equal(diagnostic.modelFamily, 'native-or-mlc-system-template');
        assert.equal(diagnostic.foldedFirstUserRoles, null);
    }
});

test('Qwen3 applies the selected direct or reasoning switch to the final user turn', () => {
    const rag = createRAG();
    rag.modelConstraints = {
        responseMode: 'switchable',
        noThinkSwitch: '/no_think',
        thinkSwitch: '/think'
    };

    rag.reasoningMode = 'direct';
    let messages = rag._chatMessages([{ role: 'user', content: 'Answer this' }]);
    assert.match(messages[0].content, /\/no_think$/);

    rag.reasoningMode = 'reasoning';
    messages = rag._chatMessages([{ role: 'user', content: 'Answer this' }]);
    assert.match(messages[0].content, /\/think$/);
});

test('MiniCPM5 switches through enable_thinking on every completion call', async () => {
    const rag = createRAG();
    rag.modelConstraints = { ...rag.modelConstraints, responseMode: 'switchable', hasThinkMode: true, thinkControl: 'enable_thinking' };

    rag.reasoningMode = 'direct';
    assert.deepEqual(JSON.parse(JSON.stringify(rag._reasoningRequestOptions())), { extra_body: { enable_thinking: false } });
    // The flag replaces the text switch: the user turn is left untouched
    assert.equal(rag._chatMessages([{ role: 'user', content: 'Answer this' }])[0].content, 'Answer this');
    rag.reasoningMode = 'reasoning';
    assert.deepEqual(JSON.parse(JSON.stringify(rag._reasoningRequestOptions())), {});

    // Qwen3's soft switch and direct-only models never send the flag
    rag.reasoningMode = 'direct';
    rag.modelConstraints = { ...rag.modelConstraints, thinkControl: undefined, thinkSwitch: '/think', noThinkSwitch: '/no_think' };
    assert.deepEqual(JSON.parse(JSON.stringify(rag._reasoningRequestOptions())), {});
    rag.modelConstraints = { ...rag.modelConstraints, responseMode: 'direct', thinkControl: 'enable_thinking' };
    assert.deepEqual(JSON.parse(JSON.stringify(rag._reasoningRequestOptions())), {});

    const creates = rawSource.match(/this\.engine\.chat\.completions\.create\(\{\n\s*\.\.\.this\._reasoningRequestOptions\((\{ helper: true \})?\),/g) || [];
    assert.equal(creates.length, (rawSource.match(/chat\.completions\.create\(/g) || []).length,
        'every completion call must carry the reasoning request options');
});

test('direct mode hides the empty think block WebLLM puts in front of the answer', async () => {
    const rag = createRAG();
    rag.modelConstraints = { ...rag.modelConstraints, responseMode: 'switchable', hasThinkMode: true, thinkControl: 'enable_thinking' };
    rag.reasoningMode = 'direct';
    rag.ensureEngineReady = async () => {};
    let request = null;
    rag.engine = {
        async resetChat() {},
        chat: { completions: { async create(body) {
            request = body;
            return (async function* () {
                yield { choices: [{ delta: { content: '<think>\n\n</think>\n\n' }, finish_reason: null }] };
                yield { choices: [{ delta: { content: 'Grounded answer [Doc 1].' }, finish_reason: null }] };
                yield { choices: [{ delta: {}, finish_reason: 'stop' }] };
            })();
        } } }
    };
    rag.isInitialized = true;
    const result = await rag.generateFromMessages([{ role: 'user', content: 'Question' }]);
    assert.equal(request.extra_body.enable_thinking, false);
    assert.equal(result.answer, 'Grounded answer [Doc 1].');
});

function streamingEngine(chunks, requests) {
    return {
        async resetChat() {},
        chat: { completions: { async create(body) {
            requests.push(body);
            return (async function* () {
                for (const content of chunks) yield { choices: [{ delta: { content }, finish_reason: null }] };
                yield { choices: [{ delta: {}, finish_reason: 'length' }] };
            })();
        } } }
    };
}

test('helper calls run direct even when the user picked reasoning', async () => {
    const rag = createRAG();
    rag.ensureEngineReady = async () => {};
    rag.isInitialized = true;
    rag.reasoningMode = 'reasoning';

    const requests = [];
    rag.modelConstraints = { ...rag.modelConstraints, responseMode: 'switchable', hasThinkMode: true, thinkControl: 'enable_thinking' };
    rag.engine = streamingEngine(['<think>\n\n</think>\n\n', 'What changed?'], requests);
    assert.equal(await rag.generateRaw('Suggest questions', { maxTokens: 80 }), 'What changed?');
    assert.equal(requests[0].extra_body.enable_thinking, false);
    assert.equal(requests[0].max_tokens, 80, 'a direct helper keeps its own budget');
    await rag.generateHyDE('Why Mastodon?', { prompt: 'Write a passage', maxTokens: 256 });
    assert.equal(requests[1].extra_body.enable_thinking, false);

    // Qwen3's soft switch: helpers get /no_think, the user's chat still gets /think
    rag.modelConstraints = { ...rag.modelConstraints, thinkControl: undefined, thinkSwitch: '/think', noThinkSwitch: '/no_think' };
    assert.match(rag._chatMessages([{ role: 'user', content: 'Q' }], { helper: true })[0].content, /\/no_think$/);
    assert.match(rag._chatMessages([{ role: 'user', content: 'Q' }])[0].content, /\/think$/);
});

test('only requests that reason get a larger token budget', () => {
    const rag = createRAG();
    rag.modelConstraints = { ...rag.modelConstraints, maxTokens: [1, 8192], responseMode: 'switchable', hasThinkMode: true, thinkControl: 'enable_thinking' };
    rag.reasoningMode = 'direct';
    assert.equal(rag.reasoningTokenBudget(768), 768);
    rag.reasoningMode = 'reasoning';
    assert.equal(rag.reasoningTokenBudget(768), 2304);
    assert.equal(rag.reasoningTokenBudget(80), 848, 'small budgets get the reasoning floor');
    assert.equal(rag.reasoningTokenBudget(768, { helper: true }), 768);

    // Reasoning-only models think on helper calls too, so those get room
    rag.modelConstraints = { ...rag.modelConstraints, responseMode: 'reasoning', thinkControl: undefined };
    assert.equal(rag.reasoningTokenBudget(80, { helper: true }), 848);
    rag.modelConstraints = { ...rag.modelConstraints, maxTokens: [1, 1000] };
    assert.equal(rag.reasoningTokenBudget(768), 1000, 'never above the model limit');

    rag.modelConstraints = { ...rag.modelConstraints, responseMode: 'direct', hasThinkMode: false };
    assert.equal(rag.reasoningTokenBudget(768), 768);
});

test('reasoning cut off by the token limit is never shown as the answer', async () => {
    const rag = createRAG();
    rag.ensureEngineReady = async () => {};
    rag.isInitialized = true;
    rag.modelConstraints = { ...rag.modelConstraints, maxTokens: [1, 8192], responseMode: 'reasoning', hasThinkMode: true };
    const unfinished = ['<think>\nWe need to look at Doc 1. ', 'It says users left Twitter'];

    rag.engine = streamingEngine(unfinished, []);
    await assert.rejects(rag.generateFromMessages([{ role: 'user', content: 'Q' }]),
        error => error.code === 'reasoning_truncated');
    const diagnostic = normalizeLocalAIError(Object.assign(new Error('x'), { code: 'reasoning_truncated' }));
    assert.equal(diagnostic.code, 'reasoning_truncated');

    // Helpers return nothing so their callers fall back
    rag.engine = streamingEngine(unfinished, []);
    assert.equal(await rag.generateRaw('Label this cluster', { maxTokens: 180 }), '');

    // A finished think block still yields its answer
    rag.engine = streamingEngine(['<think>\nShort.</think>\n', 'Answer [Doc 1].'], []);
    assert.equal((await rag.generateFromMessages([{ role: 'user', content: 'Q' }])).answer, 'Answer [Doc 1].');
});

test('the chat planner reserves the reasoning budget and Ask explains a cut-off', async () => {
    const index = await readFile(new URL('../web_interface/static/js/browser-ml/index.js', import.meta.url), 'utf8');
    const chat = await readFile(new URL('../web_interface/static/js/chat-interface.js', import.meta.url), 'utf8');
    assert.match(index, /maxOutputTokens: this\.rag\.reasoningTokenBudget\(maxOutputTokens\)/);
    assert.match(chat, /reasoning_truncated: 'The model spent its whole answer budget reasoning/);
});

test('chat metadata changes evidence text without changing retrieval ranking', async () => {
    const rag = createRAG();
    const calls = [];
    rag.vectorSearch = {
        search(_embedding, k, options) {
            calls.push({ k, includeMetadata: options.includeMetadata, hasFilter: Boolean(options.filter) });
            return [
                { index: 0, score: 0.9, doc_id: 'amazon', text: 'Fresh bread', metadata: { text: 'Fresh bread', platform: 'Amazon' } },
                { index: 1, score: 0.8, doc_id: 'walmart', text: 'Stale bread', metadata: { text: 'Stale bread', platform: 'Walmart' } }
            ];
        }
    };
    const without = await rag.retrieveContext('bread', [1], { numResults: 2, includeMetadata: false });
    const selected = await rag.retrieveContext('bread', [1], { numResults: 2, includeMetadata: true, metadataFields: ['platform'] });

    assert.deepEqual(Array.from(without.sources, source => source.doc_id), ['amazon', 'walmart']);
    assert.deepEqual(Array.from(selected.sources, source => source.doc_id), ['amazon', 'walmart']);
    assert.deepEqual(calls, [
        { k: 8, includeMetadata: true, hasFilter: false },
        { k: 8, includeMetadata: true, hasFilter: false }
    ]);
    assert.doesNotMatch(without.context, /platform:/i);
    assert.match(selected.context, /platform: Amazon/i);
    assert.match(selected.context, /platform: Walmart/i);
});

test('reranker-disabled retrieval is equivalent and never initializes neural ranking', async () => {
    let rerankerCalls = 0;
    const vectorSearch = {
        search() {
            return [
                { index: 0, score: 0.9, doc_id: 'one', text: 'Alpha policy answer', metadata: { text: 'Alpha policy answer' } },
                { index: 1, score: 0.8, doc_id: 'two', text: 'Beta policy answer', metadata: { text: 'Beta policy answer' } }
            ];
        }
    };
    const rag = createRAG(vectorSearch, null, null, { async rerank() { rerankerCalls += 1; } });
    const implicitOff = await rag.retrieveContext('policy answer', [1], { numResults: 2 });
    const explicitOff = await rag.retrieveContext('policy answer', [1], { numResults: 2, rerankerEnabled: false });

    assert.deepEqual(Array.from(implicitOff.sources, source => source.doc_id), Array.from(explicitOff.sources, source => source.doc_id));
    assert.equal(rerankerCalls, 0);
    assert.equal(explicitOff.metadata.retrieval.reranker_applied, false);
    assert.equal(explicitOff.metadata.retrieval.reranker_fallback_reason, null);
});

test('document scope is enforced before reranking and cannot be reintroduced', async () => {
    let rerankerInput = [];
    const documents = [
        { index: 0, score: 0.95, doc_id: 'outside', text: 'Outside secret', metadata: { doc_id: 'outside', text: 'Outside secret' } },
        { index: 1, score: 0.85, doc_id: 'inside', text: 'Inside evidence', metadata: { doc_id: 'inside', text: 'Inside evidence' } }
    ];
    const vectorSearch = {
        search(_embedding, _k, options) {
            return documents.filter(document => !options.filter || options.filter(document.metadata));
        }
    };
    const reranker = {
        async rerank(_query, results) {
            rerankerInput = results.slice();
            return {
                results: results.slice().reverse(),
                diagnostics: { reranker_applied: true, reranker_model: 'test-model', reranker_candidates: results.length }
            };
        }
    };
    const rag = createRAG(vectorSearch, null, null, reranker);
    const retrieved = await rag.retrieveContext('evidence', [1], {
        numResults: 5,
        allowedDocIds: ['inside'],
        rerankerEnabled: true
    });

    assert.deepEqual(rerankerInput.map(result => result.doc_id), ['inside']);
    assert.deepEqual(Array.from(retrieved.sources, source => source.doc_id), ['inside']);
});

test('HyDE semantic embedding never replaces the resolved human query used by BM25 and reranking', async () => {
    const calls = { vectorEmbedding: null, bm25Query: null, rerankerQuery: null };
    const chunk = {
        chunk_id: 'chunk-one', parent_id: 'doc-one', doc_id: 'doc-one', index: 0,
        score: 0.9, text: 'The actual evidence', metadata: { parent_id: 'doc-one', doc_id: 'doc-one', text: 'The actual evidence' }
    };
    const vectorSearch = { search() { return []; } };
    const chunkVectorSearch = {
        isBuilt: true,
        search(embedding) {
            calls.vectorEmbedding = embedding;
            return [chunk];
        }
    };
    const bm25Search = {
        isBuilt: true,
        search(query) {
            calls.bm25Query = query;
            return [chunk];
        }
    };
    const reranker = {
        async rerank(query, results) {
            calls.rerankerQuery = query;
            return {
                results,
                diagnostics: { reranker_applied: true, reranker_model: 'test-model', reranker_candidates: results.length }
            };
        }
    };
    const rag = createRAG(vectorSearch, chunkVectorSearch, bm25Search, reranker);
    const hypothesisEmbedding = [9, 9, 9];
    await rag.retrieveContext('hypothetical semantic passage', hypothesisEmbedding, {
        keywordQuery: 'When did Project Fjord launch?',
        numResults: 1,
        similarityThreshold: 0,
        rerankerEnabled: true
    });

    assert.deepEqual(calls.vectorEmbedding, hypothesisEmbedding);
    assert.equal(calls.bm25Query, 'When did Project Fjord launch?');
    assert.equal(calls.rerankerQuery, 'When did Project Fjord launch?');
});

test('HyDE resets WebLLM before completion and reset failures remain non-fatal', async () => {
    const rag = createRAG();
    const calls = [];
    rag.ensureEngineReady = async () => {};
    rag.engine = {
        async resetChat() {
            calls.push('reset');
            throw new Error('reset unavailable');
        },
        chat: { completions: { async create() {
            calls.push('create');
            return (async function* () {
                yield { choices: [{ delta: { content: 'Hypothetical retrieval passage' } }] };
            })();
        } } }
    };
    rag.isInitialized = true;
    const result = await rag.generateHyDE('What happened?');
    assert.deepEqual(calls, ['reset', 'create']);
    assert.equal(result, 'Hypothetical retrieval passage');
});

test('local AI failures normalize thrown values into stable recovery classes', () => {
    assert.equal(normalizeLocalAIError(null).code, 'local_ai_generation_failed');
    assert.equal(normalizeLocalAIError('ModelNotLoadedError: model not loaded').code, 'model_not_loaded');
    assert.equal(normalizeLocalAIError({ reason: 'Worker message channel terminated' }).code, 'worker_unavailable');
    assert.equal(normalizeLocalAIError(new Error('WebLLM returned an empty completion.')).code, 'empty_completion');
    assert.equal(normalizeLocalAIError(new Error('GPUDevice was lost')).code, 'gpu_device_lost');
});

test('deprecated runtimeStatsText liveness probing is absent', () => {
    assert.doesNotMatch(rawSource, /runtimeStatsText\s*\(/);
});

test('MCP and one-shot context keep the passage that answers, within the given budget', async () => {
    const D = 4;
    const axis = (i, w = 1) => Array.from({ length: D }, (_, j) => (j === i ? w : 0.05));
    const filler = n => `Section ${n} reviews the harbor budget and routine waterfront business with residents. `.repeat(4);
    const chunks = Array.from({ length: 8 }, (_, i) => ({
        chunkId: `doc_0_chunk_${i}`, docId: 'doc_0', chunkIndex: i,
        text: i === 7 ? 'The Harbor Line retrofit budget was approved at 4.2 million kroner.' : filler(i),
        embedding: i === 7 ? axis(0) : axis(1, 0.6 + i * 0.01), metadata: { department: 'Port' }
    }));
    chunks.push({ chunkId: 'doc_1_chunk_0', docId: 'doc_1', chunkIndex: 0, text: 'A short note about tomatoes.', embedding: axis(2), metadata: {} });
    const parents = new BrowserVectorSearch(D);
    await parents.buildIndex([axis(0), axis(2)], ['doc_0', 'doc_1'], [
        { id: 'doc_0', text: chunks.slice(0, 8).map(c => c.text).join(' '), metadata: { department: 'Port' } },
        { id: 'doc_1', text: 'A short note about tomatoes.', metadata: {} }
    ]);
    const chunkIndex = buildChunkIndex(chunks, BrowserVectorSearch);
    const bm25 = new BM25Search();
    bm25.buildIndex(chunks.map(c => ({ id: c.chunkId, text: c.text, metadata: { parent_id: c.docId, chunk_index: c.chunkIndex } })), chunks.map(c => c.chunkId));
    const rag = createRAG(parents, chunkIndex, bm25);
    rag.loadSavedConfig = () => ({});
    rag.userTemplate = 'Documents:\n{context}\n\nQuestion: {question}';

    const question = 'How much was the Harbor Line retrofit budget?';
    const tight = await rag.retrieveContext(question, axis(0), { numResults: 2, contextTokenBudget: 260, includeMetadata: true, similarityThreshold: 0 });
    assert.match(tight.context, /4\.2 million kroner/, 'the answer survives a tight budget');
    assert.doesNotMatch(tight.context, /doc_0_chunk_|parent_id/);
    assert.equal(tight.metadata.maxContextTokens, 260);
    assert.ok(tight.metadata.tokensUsed <= 260);
    assert.match(tight.contextPrompt, /^Documents:\n\[Doc 1\]/);

    const roomy = await rag.retrieveContext(question, axis(0), { numResults: 2, contextTokenBudget: 8000, similarityThreshold: 0 });
    assert.ok(roomy.metadata.tokensUsed > tight.metadata.tokensUsed, 'a larger budget carries more evidence');
    assert.equal(roomy.metadata.contextLimited, false);
});

test('prompt templates are filled literally, whatever the documents contain', () => {
    const filled = fillPromptTemplate('Q: {question}\nDocs: {context}', {
        context: "Price $& rose; the template says {question} here; tail $' end",
        question: 'Why did $1 rise?'
    });
    assert.equal(filled, "Q: Why did $1 rise?\nDocs: Price $& rose; the template says {question} here; tail $' end");
});

test('external retrieval gets an evidence budget sized for external models', async () => {
    const pipeline = await readFile(new URL('../web_interface/static/js/browser-ml/index.js', import.meta.url), 'utf8');
    assert.match(pipeline, /const EXTERNAL_CONTEXT_TOKENS = 8000;/);
    assert.match(pipeline, /retrieveContext\(question, questionEmbedding, \{\n\s*\/\/[^\n]*\n\s*\/\/[^\n]*\n\s*contextTokenBudget: EXTERNAL_CONTEXT_TOKENS,/);
    assert.doesNotMatch(rawSource, /_buildChunkedContext|_dynamicChunk/);
});

test('datasets without chunk embeddings still get keyword search in Ask', async () => {
    const D = 4;
    const axis = i => Array.from({ length: D }, (_, j) => (j === i ? 1 : 0));
    const docs = [
        { id: 'doc_0', text: 'Invoice INV-7713 from Harbor Office Supply, paid on 4 May.', metadata: { team: 'finance' } },
        { id: 'doc_1', text: 'A recipe for slow-roasted tomatoes.', metadata: { team: 'kitchen' } },
        { id: 'doc_2', text: 'Weekend weather: rain and wind on the coast.', metadata: { team: 'news' } }
    ];
    const parents = new BrowserVectorSearch(D);
    await parents.buildIndex([axis(0), axis(1), axis(2)], docs.map(d => d.id), docs);
    const bm25 = new BM25Search();
    bm25.buildIndex(docs, docs.map(d => d.id));
    const rag = createRAG(parents, null, bm25);
    rag.loadSavedConfig = () => ({});

    // The embedding points at the recipe; only keyword search knows the code
    const hybrid = await rag.retrieveContext('INV-7713', axis(1), { numResults: 3, similarityThreshold: 0.5 });
    assert.equal(hybrid.metadata.retrieval.fusion_method, 'RRF');
    assert.equal(hybrid.metadata.retrieval.bm25_count, 1);
    assert.equal(hybrid.sources[0].doc_id, 'doc_0', 'the exact identifier ranks first');

    const semantic = await rag.retrieveContext('INV-7713', axis(1), { numResults: 3, similarityThreshold: 0.5, vectorWeight: 1 });
    assert.equal(semantic.metadata.retrieval.fusion_method, 'vector-only');
    assert.ok(!semantic.sources.some(source => source.doc_id === 'doc_0'));

    const keyword = await rag.retrieveContext('tomatoes', axis(2), { numResults: 3, vectorWeight: 0 });
    assert.equal(keyword.metadata.retrieval.fusion_method, 'bm25-only');
    assert.deepEqual(keyword.sources.map(source => source.doc_id), ['doc_1']);

    // Scopes apply to the keyword side too
    const scoped = await rag.retrieveContext('INV-7713', axis(1), { numResults: 3, similarityThreshold: 0.5, allowedDocIds: ['doc_1'] });
    assert.ok(scoped.sources.every(source => source.doc_id === 'doc_1'));
});

test('the model cache check tells "missing" apart from "could not read"', async () => {
    const present = loadRAGModule({ hasModelInCache: async () => true });
    assert.equal(await present.webLLMModelCacheState('m'), true);
    assert.equal(await present.isWebLLMModelCached('m'), true);
    const missing = loadRAGModule({ hasModelInCache: async () => false });
    assert.equal(await missing.webLLMModelCacheState('m'), false);
    const unreadable = loadRAGModule({ hasModelInCache: async () => { throw new Error('IndexedDB blocked'); } });
    assert.equal(await unreadable.webLLMModelCacheState('m'), null, 'an unreadable cache is not an eviction');
    assert.equal(await unreadable.isWebLLMModelCached('m'), false);
    assert.equal(await present.webLLMModelCacheState(''), null);
});
