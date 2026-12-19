import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';

const [safetySource, searchSource] = await Promise.all([
    readFile(new URL('../web_interface/static/js/dom-safety.js', import.meta.url), 'utf8'),
    readFile(new URL('../web_interface/static/js/fast-search.js', import.meta.url), 'utf8')
]);

const DOCS = [
    'tiktok dance craze',
    'tiktok ban news',
    'youtube music video',
    'song on tiktok',
    'send an e-mail'
];

function createSearch() {
    const context = {
        console,
        performance: { now: () => 0 },
        requestAnimationFrame: () => 1,
        document: {
            addEventListener() {},
            documentElement: { classList: { contains: () => false } }
        },
        CSS: { supports: property => property === 'color' }
    };
    context.window = context;
    vm.createContext(context);
    vm.runInContext(safetySource, context);
    vm.runInContext(searchSource, context);
    return new context.FastSearch(DOCS.map((text, i) => ({ text, cluster: 0, x: i, y: i })));
}

function matches(query) {
    // Array.from copies out of the vm realm so deepEqual compares plain arrays
    return Array.from(createSearch().search(query).results, r => r.item.text).sort();
}

test('OR unions both terms', () => {
    assert.deepEqual(matches('tiktok OR youtube'),
        ['song on tiktok', 'tiktok ban news', 'tiktok dance craze', 'youtube music video']);
});

test('an operator applies only to the term right after it', () => {
    assert.deepEqual(matches('NOT dance tiktok'), ['song on tiktok', 'tiktok ban news']);
    assert.deepEqual(matches('music OR song tiktok'), ['song on tiktok']);
});

test('a leading minus excludes a term', () => {
    assert.deepEqual(matches('tiktok -dance'), ['song on tiktok', 'tiktok ban news']);
});

test('a hyphen inside a word is not an exclusion', () => {
    assert.ok(matches('e-mail').includes('send an e-mail'));
});

test('a query of only operators or symbols matches nothing', () => {
    for (const query of ['+', '-', '"', '"" ""', 'AND', 'NOT']) {
        assert.deepEqual(matches(query), [], query);
    }
    assert.equal(matches('-dance').length, 4);
});

test('internal colour and cluster-name fields are not indexed', () => {
    const search = createSearch();
    const indexed = search.extractSearchableText({
        text: 'tiktok ban news', category: 'Social Media',
        cluster_color: '#9CA3AF', color: '#9CA3AF', cluster_name: 'Cluster -1'
    });
    assert.equal(indexed, 'tiktok ban news Social Media');
});
