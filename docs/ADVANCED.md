# Advanced usage

## Ask in detail

- **Scope:** pick **All documents** or **Current view** before sending. Current view means whatever the filters or lasso selection currently show.
- **Citations:** `[Doc 1]`-style citations open the full source and highlight its point on the map.
- **Ask settings:** HyDE on or off, which metadata fields go into the evidence, how many sources to use, and a similarity threshold.
- **Memory:** *Smart summary*, *Recent turns only* or *This question only*. **Forget earlier model context** stops earlier turns from going into future prompts. It doesn't delete them, and they still appear in exports.
- **History:** saved locally for each dataset. Copy it or export it as Markdown, JSON or CSV.
- **Settings are captured when you send.** Changing prompts, retrieval weights, generation parameters, the model or the context window only affects your next question.

### How a prompt is fitted into the context window

Each Ask prompt has to fit the model's context window. Evidence retrieved for the current question takes priority. Older turns get condensed or dropped, in a fixed order that depends on the memory mode. If the question alone doesn't fit, Vectoria rejects it and says why, rather than silently cutting it.

## Cluster labels

- **Manual:** rename any cluster yourself.
- **Local AI:** the browser model writes the labels.
- **AI client via MCP:** Vectoria prepares exemplars and your client writes the label (see [MCP.md](MCP.md#scope-and-cluster-labels)).

Each label shows where it came from. Labels belong to one dataset and are cleared when you switch datasets. Saved analysis sessions and exports bring them back.

## Settings

Settings has six tabs: **General**, **Models**, **Data preparation**, **Search & answers**, **Projection & clustering** and **MCP integration**.

### Chunking (Data preparation)

Long documents are split into chunks before embedding. Changes apply to the next dataset you process.

| Strategy | What it does |
|---|---|
| Token | Fixed size with overlap. This is the default. |
| Recursive | Keeps paragraphs and sentences together |
| Sentence-aware | Splits on sentence boundaries, with delimiters you can set |
| Semantic | Starts a new chunk where the topic changes, using the embedding model |
| Code | Splits along code structure using Tree-sitter. Grammars download the first time you use it. |
| Table | Splits Markdown/HTML tables and repeats the header in each chunk |
| Fast/WASM | Byte-boundary splitting, for very large inputs |

All seven come from [`@chonkiejs/core`](https://github.com/chonkie-inc/chonkiejs) and run in the browser.

### Reranker (Search & answers)

An optional multilingual cross-encoder re-scores the top results for search and Ask. It's a one-time ~140 MB download and runs on WASM. See [THIRD_PARTY_MODELS.md](THIRD_PARTY_MODELS.md).

## Storage

- **Recent datasets:** every dataset you process or import is saved in the browser with its cluster labels and Ask history. The upload screen lists them, so you can reopen one after a reload or switch with **Dataset actions → New dataset…**. Delete the ones you no longer need there.
- **Check browser storage** (Settings → General) shows how much of the browser's quota Vectoria is using. That's the quota for the `vectoria.app` site, not your disk.
- **Clear all data** deletes stored datasets, cached models, settings, sessions and service-worker caches, then reloads the page.
- Clearing site data in your browser settings does the same thing.
