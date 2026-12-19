#!/usr/bin/env node
/**
 * Re-measure the chat-model catalog against the pinned WebLLM build.
 *
 *   node scripts/audit-models.js            compare and report
 *   node scripts/audit-models.js --write    also update model-constraints.js
 *   node scripts/audit-models.js --version 0.2.86   audit another build
 *
 * For every catalog model it checks that the id exists in that build's
 * prebuiltAppConfig, then measures:
 *   weightBytes   = sum of tensor-cache.json records[].nbytes
 *   downloadBytes = weightBytes + tokenizer files + mlc-chat-config.json
 *                   + tensor-cache.json + WASM (+ mlc-model-manifest.json)
 *   vramRequiredMB4K and requiresShaderF16 from the prebuilt record
 * Exits 1 when anything differs and --write was not given.
 */

import { readFile, writeFile, mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const root = new URL('../', import.meta.url);
const catalogPath = new URL('web_interface/static/js/model-constraints.js', root);
const ragPath = new URL('web_interface/static/js/browser-ml/llm-rag.js', root);

const args = process.argv.slice(2);
const write = args.includes('--write');
const versionArg = args.includes('--version') ? args[args.indexOf('--version') + 1] : null;

const pinned = (await readFile(ragPath, 'utf8')).match(/@mlc-ai\/web-llm@(\d+\.\d+\.\d+)\//)?.[1];
const version = versionArg || pinned;
if (!version) throw new Error('Could not find the pinned web-llm version in llm-rag.js');

async function loadPrebuiltConfig(webllmVersion) {
    const response = await fetch(`https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@${webllmVersion}/lib/index.js`);
    if (!response.ok) throw new Error(`web-llm ${webllmVersion}: HTTP ${response.status}`);
    const dir = await mkdtemp(join(tmpdir(), 'vectoria-webllm-'));
    const file = join(dir, 'index.mjs');
    await writeFile(file, await response.text());
    return (await import(pathToFileURL(file).href)).prebuiltAppConfig;
}

// HF answers LFS/Xet files with a redirect that carries the real size in
// X-Linked-Size; small files answer directly with Content-Length.
async function remoteSize(url) {
    for (let attempt = 1; ; attempt++) {
        const response = await fetch(url, { method: 'HEAD', redirect: 'manual' });
        const size = Number(response.headers.get('x-linked-size') || response.headers.get('content-length'));
        if ((response.ok || (response.status >= 300 && response.status < 400)) && size > 0) return size;
        if (attempt === 3) throw new Error(`${url}: HTTP ${response.status}, no size`);
        await new Promise(resolve => setTimeout(resolve, 1000 * attempt));
    }
}

async function fetchJson(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    return response.json();
}

async function measure(record) {
    const base = `${record.model.replace(/\/+$/, '')}/resolve/main/`;
    const chatConfig = await fetchJson(`${base}mlc-chat-config.json`);
    const tensorCache = await fetchJson(`${base}tensor-cache.json`);
    const weightBytes = tensorCache.records.reduce((sum, shard) => sum + shard.nbytes, 0);
    const files = [
        ...(chatConfig.tokenizer_files || []),
        'mlc-chat-config.json',
        'tensor-cache.json',
        ...(record.model_manifest ? [record.model_manifest] : [])
    ];
    const sizes = await Promise.all([
        ...files.map(name => remoteSize(base + name)),
        remoteSize(record.model_lib)
    ]);
    return {
        weightBytes,
        downloadBytes: weightBytes + sizes.reduce((sum, size) => sum + size, 0),
        vramRequiredMB4K: record.vram_required_MB,
        requiresShaderF16: (record.required_features || []).includes('shader-f16')
    };
}

const { MODEL_CONSTRAINTS } = await import(`${catalogPath.href}?audit=${Date.now()}`);
const prebuilt = await loadPrebuiltConfig(version);
const records = new Map(prebuilt.model_list.map(record => [record.model_id, record]));
const ids = Object.keys(MODEL_CONSTRAINTS).filter(id => id !== 'default');

console.log(`Auditing ${ids.length} catalog models against web-llm ${version}\n`);
let source = await readFile(catalogPath, 'utf8');
let differences = 0;

for (const id of ids) {
    const record = records.get(id);
    if (!record) {
        console.log(`✗ ${id}: not in web-llm ${version}'s prebuiltAppConfig`);
        differences++;
        continue;
    }
    const measured = await measure(record);
    const current = MODEL_CONSTRAINTS[id];
    const changed = Object.entries(measured)
        .filter(([key, value]) => (current[key] ?? false) !== value);
    if (!changed.length) {
        console.log(`✓ ${id}`);
        continue;
    }
    differences++;
    console.log(`△ ${id}: ${changed.map(([key, value]) => `${key} ${current[key] ?? '—'} → ${value}`).join(', ')}`);
    if (!write) continue;

    // Rewrite only this entry's measured fields.
    const start = source.indexOf(`'${id}': {`);
    const end = source.indexOf('\n    }', start);
    let entry = source.slice(start, end);
    for (const [key, value] of changed) {
        if (key === 'requiresShaderF16') continue;
        entry = entry.replace(new RegExp(`${key}: [\\d.]+`), `${key}: ${value}`);
    }
    source = source.slice(0, start) + entry + source.slice(end);
}

const f16Ids = ids.filter(id => records.get(id)?.required_features?.includes('shader-f16'));
const f16Line = source.match(/^const SHADER_F16_MODELS = new Set\(\[[\s\S]*?\]\);$/m);
if (write && f16Line) {
    const list = f16Ids.map(id => `    '${id}'`).join(',\n');
    source = source.replace(f16Line[0], `const SHADER_F16_MODELS = new Set([\n${list}\n]);`);
}
if (write) await writeFile(catalogPath, source);

console.log(`\n${differences ? `${differences} model(s) differ` : 'Catalog matches'} web-llm ${version}${write && differences ? ' (written)' : ''}.`);
process.exit(differences && !write ? 1 : 0);
