import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import { searchTokens, isUnspacedScript } from '../web_interface/static/js/browser-ml/search-tokens.js';
import { BM25Search } from '../web_interface/static/js/browser-ml/vector-search.js';
import {
    identifierCoverage,
    queryCoverageScore,
    queryIdentifiers,
    rerankAndDiversify
} from '../web_interface/static/js/browser-ml/retrieval-ranking.js';
import { buildEvidenceContext } from '../web_interface/static/js/browser-ml/chat-context.js';
import { safeMetadataKey } from '../web_interface/static/js/browser-ml/file-values.js';

const read = path => readFile(new URL(`../web_interface/static/js/${path}`, import.meta.url), 'utf8');

test('keyword tokens keep every script and split unspaced scripts into pairs', () => {
    assert.deepEqual(searchTokens('København havn'), ['københavn', 'havn']);
    assert.deepEqual(searchTokens('café crème Ñandú'), ['café', 'crème', 'ñandú']);
    assert.deepEqual(searchTokens('Отчёт о продажах'), ['отчёт', 'о', 'продажах']);
    assert.deepEqual(searchTokens('تحلية المياه'), ['تحلية', 'المياه']);
    assert.deepEqual(searchTokens('研发预算'), ['研发', '发预', '预算']);
    assert.deepEqual(searchTokens('大阪と福岡'), ['大阪', '阪と', 'と福', '福岡']);
    assert.deepEqual(searchTokens('第3回'), ['第', '3', '回']);
    assert.deepEqual(searchTokens('ＡＢＣ１２３'), ['abc123'], 'full-width text is normalized');
    // Thai vowel and tone marks stay on their consonant
    assert.ok(searchTokens('ภาษาไทย').every(token => !/^\p{M}/u.test(token)));
    assert.deepEqual(searchTokens('PX-204 e-mail'), ['px', '204', 'e', 'mail']);
    assert.deepEqual(searchTokens('PX-204 e-mail', { keepJoined: true }), ['px-204', 'e-mail']);
    assert.equal(isUnspacedScript('研发'), true);
    assert.equal(isUnspacedScript('report'), false);
});

test('BM25 finds documents in non-Latin scripts', () => {
    const docs = [
        { id: 'zh', text: '公司董事会批准了明年的研发预算。' },
        { id: 'ru', text: 'Отдел кадров объявил программу обучения для инженеров.' },
        { id: 'ar', text: 'أعلنت البلدية عن مشروع جديد لتحلية المياه.' },
        { id: 'el', text: 'Το μουσείο θα ανοίξει έκθεση για την αρχαία ναυτιλία.' },
        { id: 'ja', text: '新しい高速鉄道は大阪と福岡を結びます。' },
        { id: 'en', text: 'The budget office approved new training for engineers.' }
    ];
    const bm25 = new BM25Search();
    bm25.buildIndex(docs, docs.map(doc => doc.id));
    const top = query => bm25.search(query, 3)[0]?.doc_id;
    assert.equal(top('研发预算'), 'zh');
    assert.equal(top('обучения инженеров'), 'ru');
    assert.equal(top('تحلية المياه'), 'ar');
    assert.equal(top('αρχαία ναυτιλία'), 'el');
    assert.equal(top('高速鉄道'), 'ja');
    assert.equal(top('engineers training'), 'en');
    // Before, accents split words into ASCII fragments that matched English
    bm25.buildIndex([{ id: 'es', text: 'El ñandú corre rápido.' }, { id: 'en', text: 'and then and again' }], ['es', 'en']);
    assert.equal(top('ñandú'), 'es');
});

function fastSearchWithTokens(shared) {
    return Promise.all([read('dom-safety.js'), read('fast-search.js')]).then(([safety, search]) => {
        const context = {
            console,
            performance: { now: () => 0 },
            requestAnimationFrame: () => 1,
            document: { addEventListener() {}, documentElement: { classList: { contains: () => false } } },
            CSS: { supports: property => property === 'color' }
        };
        context.window = context;
        if (shared) context.VectoriaSearchTokens = { searchTokens };
        vm.createContext(context);
        vm.runInContext(safety, context);
        vm.runInContext(search, context);
        return texts => new context.FastSearch(texts.map((text, i) => ({ text, cluster: 0, x: i, y: i })));
    });
}

test('the search bar finds non-Latin words, with and without the shared tokenizer', async () => {
    const texts = ['公司批准了研发预算', 'Отдел кадров объявил обучение', 'Το μουσείο θα ανοίξει', 'A plain English row'];
    for (const shared of [true, false]) {
        const create = await fastSearchWithTokens(shared);
        const search = create(texts);
        const first = query => search.search(query).results[0]?.item.text;
        assert.equal(first('Отдел кадров'), texts[1], `Cyrillic (shared ${shared})`);
        assert.equal(first('μουσείο'), texts[2], `Greek (shared ${shared})`);
        if (shared) assert.equal(first('研发预算'), texts[0], 'Chinese needs character pairs');
    }
});

test('an accented letter continues a word for the search bar', async () => {
    const create = await fastSearchWithTokens(true);
    // \W treated "é" as a boundary, so "resum" counted as a whole word in "resumé"
    const search = create(['the resumé pile', 'resum is a word here']);
    const [first, second] = search.search('resum').results;
    assert.equal(first.item.text, 'resum is a word here', 'the whole word beats the prefix');
    assert.ok(first.score > second.score);
});

test('an exact identifier match outranks look-alike documents', () => {
    assert.deepEqual(queryIdentifiers('How much was invoice INV-7713 in 2026?'), ['inv7713']);
    assert.deepEqual(queryIdentifiers('What happened in 2026?'), [], 'a year is not an identifier');
    assert.deepEqual(queryIdentifiers('order 1234567'), ['1234567']);
    assert.equal(identifierCoverage(['inv7713'], { text: 'Invoice INV7713 from Acme' }), 1, 'hyphens do not matter');

    const results = [
        { doc_id: 'inv-7714', score: 0.9, text: 'Invoice INV-7714 from Kestrel IT, paid on 5 May.' },
        { doc_id: 'inv-7713', score: 0.6, text: 'Invoice INV-7713 from Harbor Office Supply, paid on 4 May.' },
        { doc_id: 'inv-7724', score: 0.5, text: 'Invoice INV-7724 from Polar Freight, paid on 15 May.' }
    ];
    const ranked = rerankAndDiversify(results, 'How much was invoice INV-7713 and when was it paid?', { maxResults: 3 });
    assert.equal(ranked[0].doc_id, 'inv-7713');
    assert.equal(ranked[0].retrieval_quality.identifier_match, 1);
    // No identifier in the query: the original order stands
    const plain = rerankAndDiversify(results.map(r => ({ ...r })), 'Which invoices were paid in May?', { maxResults: 3 });
    assert.equal(plain[0].doc_id, 'inv-7714');
});

test('coverage counts Chinese and Japanese terms', () => {
    assert.ok(queryCoverageScore('研究报告', { text: '北京大学的研究团队发布了新的报告。' }) > 0.5);
    assert.ok(queryCoverageScore('高速鉄道', { text: '新しい高速鉄道は大阪と福岡を結びます。' }) > 0.5);
});

test('internal bookkeeping fields never reach the model, real columns do', () => {
    const source = {
        doc_id: 'doc_0',
        text: 'Policy PX-204 takes effect on 17 March 2027.',
        metadata: {
            doc_id: 'doc_0_chunk_0', parent_id: 'doc_0', chunk_position: '1/1', chunk_chars: 44,
            originalIndex: 0, hasEmptyText: false, text: 'duplicate',
            department: 'Records', year: 2027, status: 'Active', owner: 'Line', region: 'North', extra: 'sixth'
        }
    };
    const { context } = buildEvidenceContext([source], 2000, { includeMetadata: true });
    assert.match(context, /Metadata: department: Records, year: 2027, status: Active, owner: Line, region: North/);
    assert.doesNotMatch(context, /doc_0_chunk_0|parent_id|chunk_|originalIndex|hasEmptyText/);
});

test('file columns named like chunk fields keep their values', () => {
    for (const name of ['parent_id', 'chunk_index', 'chunk_position', 'chunk_chars']) {
        assert.equal(safeMetadataKey(name), `${name} (column)`);
    }
    assert.equal(safeMetadataKey('id'), 'id', 'a plain id column collides with nothing');
});

test('fresh uploads index keyword chunks in reading order', async () => {
    const pipeline = await read('browser-ml/index.js');
    assert.match(pipeline, /metadata: \{ \.\.\.chunk\.metadata, chunk_index: chunk\.position \}/);
});

test('a search query does not start the background keep-awake measures', async () => {
    const embeddings = await read('browser-ml/embeddings.js');
    assert.match(embeddings, /const KEEP_AWAKE_MIN_TEXTS = 16;/);
    assert.match(embeddings, /if \(keepAwake\) await this\._requestWakeLock\(\);[\s\S]*if \(keepAwake\) await this\._requestWakeLock\(\);/);
    assert.match(embeddings, /if \(context\.state !== 'closed'\) console\.debug/);
});

test('keyword retrieval over the evaluation set finds every script and identifier', async () => {
    const fixture = JSON.parse(await readFile(new URL('./fixtures/retrieval-eval.json', import.meta.url), 'utf8'));
    assert.equal(fixture.license, 'CC0-1.0');
    const bm25 = new BM25Search();
    bm25.buildIndex(fixture.documents.map(doc => ({ id: doc.key, text: doc.text })), fixture.documents.map(doc => doc.key));
    const firstHit = query => {
        const ranked = rerankAndDiversify(bm25.search(query.text, 20), query.text, { maxResults: 5 }).map(r => r.doc_id);
        return ranked.findIndex(key => query.relevant.includes(key));
    };
    for (const query of fixture.queries) {
        if (query.relevant.length && ['fixture', 'non-latin', 'non-latin-keyword', 'exact-code', 'cross-lingual'].includes(query.kind)) {
            assert.equal(firstHit(query), 0, `${query.id} (${query.kind}) should rank its document first`);
        }
    }
});

test('a long document keeps its best passage when the evidence budget is tight', () => {
    const filler = n => `Section ${n} notes routine committee business about the waterfront and the ferry. `.repeat(6);
    const longDoc = {
        doc_id: 'doc_36',
        text: 'full text',
        chunks: [1, 14, 15, 16, 17].map(index => ({
            text: index === 17 ? 'The Harbor Line retrofit budget was approved at 4.2 million kroner.' : filler(index),
            score: index === 17 ? 0.9 : index === 1 ? 0.1 : 0.5,
            metadata: { chunk_index: index }
        }))
    };
    const others = [2, 3, 4, 5].map(n => ({ doc_id: `d${n}`, text: `Other document ${n}. `.repeat(30) }));
    const { context } = buildEvidenceContext([longDoc, ...others], 900, { includeMetadata: false });
    const block = context.split('[Doc 2]')[0];
    assert.match(block, /4\.2 million kroner/, 'the best passage survives');
    assert.doesNotMatch(block, /Section 1 notes/, 'the weakest passage is dropped first');
});

test('overlapping neighbour chunks are joined without repeating text', () => {
    const base = 'Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau.';
    const source = {
        doc_id: 'doc_1',
        chunks: [
            { text: base.slice(0, 60), score: 0.8, metadata: { chunk_index: 0 } },
            { text: base.slice(35), score: 0.7, metadata: { chunk_index: 1 } },
            { text: 'A separate passage far away.', score: 0.6, metadata: { chunk_index: 9 } }
        ]
    };
    const { context } = buildEvidenceContext([source], 2000);
    assert.ok(context.includes(base), 'consecutive chunks read as the original text');
    assert.equal(context.split(base.slice(35, 60)).length - 1, 1, 'the overlap appears once');
    assert.match(context, /A separate passage far away\./);
});

test('very common query words no longer drag in every long document', () => {
    // 30 chunks of a long report full of "the" and "to", one short relevant row
    const docs = Array.from({ length: 30 }, (_, i) => ({ id: `report_${i}`, text: `The committee went to the meeting and returned to the hall ${i}.` }));
    docs.push({ id: 'clinic', text: 'The animal clinic offers evening appointments for pets.' });
    const bm25 = new BM25Search();
    bm25.buildIndex(docs, docs.map(doc => doc.id));
    const ids = bm25.search('Where can I take my pets to the clinic?', 5).map(result => result.doc_id);
    assert.deepEqual(ids, ['clinic'], 'only the informative words match');
    // A query of nothing but common words still finds something
    assert.ok(bm25.search('to the', 5).length > 0);
    // Small datasets keep every word: in 3 documents everything is "common"
    const small = new BM25Search();
    small.buildIndex([{ text: 'the cat' }, { text: 'the dog' }, { text: 'a bird' }], ['a', 'b', 'c']);
    assert.equal(small.search('the cat', 3)[0].doc_id, 'a');
    assert.equal(small.search('the cat', 3).length, 2);
});
