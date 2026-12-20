<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="web_interface/static/img/wordmark_light.svg">
    <img src="web_interface/static/img/wordmark_dark.svg" alt="Vectoria" width="300">
  </picture>
</p>

<p align="center">
  <strong>Map, search and chat with large text datasets in your browser.</strong>
</p>

<p align="center">
  <a href="https://vectoria.app/"><img src="https://img.shields.io/badge/Open_the_app-vectoria.app-000000?style=for-the-badge" alt="Open the app"></a>
</p>

<p align="center">
  <a href="https://github.com/arminpasalic/vectoria/actions/workflows/quality.yml"><img src="https://github.com/arminpasalic/vectoria/actions/workflows/quality.yml/badge.svg" alt="Quality checks"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
</p>

<p align="center">
  <img src="docs/media/ask-citations.gif" alt="Asking 'Which memes started on 4chan?' gives an answer with [Doc N] citations; clicking one opens the source and focuses its point on the map" width="800">
</p>

Vectoria is a tool for exploring large collections of short texts, like survey responses, reviews or support tickets. Load a file and each text becomes a point on a map, with similar texts grouped together. You can search the texts by keyword or by meaning, and ask questions in a chat that cites the rows it used.

Everything runs in your browser. The models are downloaded once, and your data is never uploaded.

## Try it in 30 seconds

1. Open [vectoria.app](https://vectoria.app) in Chrome, Edge or Brave.
2. Click **Load sample**. It's 506 short texts about internet culture, already processed.
3. Click any point on the map to read it. Points close together say similar things.
4. Search for something like `pranks that tricked people`. Switch between *Keyword* and *Semantic* to see the difference.
5. Open **Ask** and try *"Which memes started on 4chan?"* Click a `[Doc N]` citation to jump to the source.

Then drop in your own CSV, Excel, JSON or TXT file, pick the text column and hit **Process Data**.

## What you can do

### Map

Every row becomes a point on a 2D map, and clusters are found automatically. Name a cluster yourself or let the local model label it. Zoom, pan, or lasso a region to focus on it.

### Search

*Keyword* search is instant and understands `"exact phrases"`, `+must`, `-exclude`, `AND`, `OR` and `NOT`. *Semantic* search finds texts that mean the same thing even when they share no words, in 100+ languages. Results light up on the map.

<p align="center">
  <img src="docs/media/semantic-search.gif" alt="A semantic search for 'pranks that tricked people' lights up 20 points on the map; the top hit is Rickrolling, which never uses the word prank" width="720">
</p>

### Ask

Ask finds the most relevant rows and answers with a model running in your browser. Answers cite the rows they used as `[Doc N]`, and clicking one opens the source. You can ask about the whole dataset or only what's filtered or selected right now. Conversations are saved per dataset and export as Markdown, JSON or CSV.

### Filters

The other columns in your file become filters, like date, category or score. The same filters apply to the map, search and Ask.

### MCP

Vectoria has an MCP server, so Claude Desktop, Cursor and others can search, cross-tabulate and summarise your dataset with 33 tools. Install it with one line:

```bash
curl -fsSL https://vectoria.app/static/install-mcp.sh | bash
```

Then turn on **Settings → MCP integration → MCP Bridge**. Windows setup, manual config and the full tool list are in [docs/MCP.md](docs/MCP.md).

## What you need

- **Chrome, Edge or Brave** on desktop. [WebGPU](https://caniuse.com/webgpu) makes processing and search fast, but they still run on the CPU without it. The chat model in Ask needs WebGPU.
- **8 GB of RAM** is enough for a few thousand rows. Get 16 GB for 10,000+.
- **Disk space** for models, stored in browser storage: a few hundred MB for the embedding model, and 0.4–5 GB for a chat model if you use Ask. The default, Gemma 4 E2B, is 2.8 GB.

Mobile browsers work but have much less memory to give.

## What stays on your device

| | |
|---|---|
| **Stays local** | Your files, embeddings, the map, search, filters, clustering, and answers from the local model |
| **Downloaded** | The app itself, and the models from Hugging Face. Both are cached after the first visit. |
| **Leaves your device** | Only in MCP mode: the excerpts and cluster examples returned to your AI client, which then sends them to its model provider. |
| **Analytics** | vectoria.app counts anonymous page views with Vercel Web Analytics, which uses no cookies. Your data and queries are never included. |

To wipe everything, go to **Settings → General → Clear all data**, or clear the site data in your browser.

### Saving and moving datasets

Your datasets and models are saved on your own computer, in the browser's storage, so they're still there next time. Every dataset you process is saved with its map, clusters and Ask conversations, and you can reopen it from **Recent datasets** on the start screen. None of it is uploaded to a server.

Saved datasets only exist in the browser that made them: another browser, another device or a private window won't see them, and clearing the site data deletes them. To keep a backup or move a dataset, use **Dataset actions → Export full dataset**, then load the `.vectoria.json` file with **Import** on the start screen.

Browsers can also clear site storage on their own, for example when the disk is nearly full. Vectoria asks the browser to keep its storage, but an export is the only sure backup.

## Run it yourself

```bash
git clone https://github.com/arminpasalic/vectoria.git
cd vectoria
npm ci
npm run dev        # http://localhost:5050
```

It's a static site with no backend, so you can host `web_interface/` anywhere. See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for tests and project layout.

## Troubleshooting

- **"WebGPU not available"**: update your browser and make sure hardware acceleration is on (`chrome://settings/system`, or `brave://settings/system` in Brave). On Linux, WebGPU may still need to be enabled at `chrome://flags/#enable-unsafe-webgpu`. Processing and search still work without it, just slower.
- **Out of memory**: pick a smaller chat model in **Settings → Models**, close heavy tabs, or try a smaller file first.
- **Slow map on big files**: lower the number of UMAP neighbours in **Settings → Projection & clustering**.
- **Saved datasets or models are gone**: the browser cleared Vectoria's storage. Import a `.vectoria.json` export to get a dataset back. Models download again the next time they're needed, and Vectoria tells you when that happens.

## More docs

- [Advanced usage](docs/ADVANCED.md): Ask memory modes, chunking strategies, the reranker, cluster labels
- [MCP setup](docs/MCP.md): every client, all 33 tools, troubleshooting
- [Models and licenses](docs/THIRD_PARTY_MODELS.md)
- [Development](docs/DEVELOPMENT.md)

## Built with

[transformers.js](https://huggingface.co/docs/transformers.js) and [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) for embeddings · [WebLLM](https://github.com/mlc-ai/web-llm) for the chat models · Apple's [UMAP WebAssembly build](https://github.com/apple/embedding-atlas) · HDBSCAN in [Pyodide](https://pyodide.org) · [Chonkie](https://github.com/chonkie-inc/chonkiejs) for chunking · [localForage](https://github.com/localForage/localForage) for storage

## Contributing

Bug reports and pull requests are welcome. [Open an issue](https://github.com/arminpasalic/vectoria/issues) first if it's a bigger change. If Vectoria is useful to you, a star helps other people find it.

## License

[MIT](LICENSE)
