# Co-LMLM seed fact annotations

A frontier-model-annotated **seed set of factual spans** over 61,000 Wikipedia and
FineWeb-Edu documents, built to reproduce and extend the **Co-LMLM** approach to
*Limited Memory Language Models* — models that externalize factual knowledge to an external
knowledge base instead of memorizing it in their weights.

Each document is paired with a list of **fact spans**, and each span carries a
**self-contained question** and a short **answer**. Every span is validated to be a verbatim
substring of its source document.

| | |
|---|---|
| Documents (seed) | **61,000** — 15,500 Wikipedia + 45,500 FineWeb-Edu |
| Documents with ≥1 annotation | **59,257** |
| Total fact spans | **1,213,116** |
| Faithful spans (verbatim substring of source) | **1,209,798 (99.7%)** |
| Avg. facts per annotated document | **~20.5** |

---

## Why these were made

**Limited Memory Language Models (LMLMs)** and their successor **Co-LMLM** test a simple
hypothesis: a language model does not need to memorize the world's facts in its parameters.
If facts are *offloaded* to an external, editable knowledge base and retrieved on demand, the
model can (a) stay accurate on long-tail facts that small models normally fail on, (b) allow
facts to be edited or unlearned by changing the database rather than retraining, and (c) — the
motivating conjecture — potentially spend more of its limited capacity on reasoning rather than
rote recall.

Training such a model requires a corpus in which **factual spans are tagged**, so the training
loss can be masked over them (the model learns *when* to defer to retrieval instead of
memorizing the fact). Producing those tags at scale is the bottleneck. Following the Co-LMLM
recipe, a small **seed set** is annotated by a strong frontier model, and that seed is then
used to **distill cheaper, specialized annotators** (a span tagger and a question generator)
that can annotate a much larger pre-training corpus affordably.

**This repository is that seed set.** It is the expensive, high-quality artifact at the root of
the pipeline — the ground truth from which the distilled annotators are trained.

---

## How they were made

1. **Source sampling.** Documents were streamed and sampled from two public corpora and
   filtered to 500–12,000 characters:
   - Wikipedia — `wikimedia/wikipedia`, config `20231101.en`
   - FineWeb-Edu — `HuggingFaceFW/fineweb-edu`, config `sample-10BT`

   The 15k / 45k Wikipedia:FineWeb-Edu split mirrors the Co-LMLM seed composition.

2. **Annotation.** Each document was sent to a **frontier LLM through an OpenAI-compatible
   chat endpoint** at temperature 0, with a system prompt adapted from the Co-LMLM seed
   annotation prompt (paper Appendix C). The prompt instructs the model to:
   - tag only **search-useful facts** — dates, names, numbers, citations, definitions,
     quantities, authorship, places — and skip opinions and generic/common knowledge;
   - choose the **narrowest self-contained span** that answers the question;
   - write a **standalone question** that names its own subject and does **not** leak the
     answer or reference information appearing later than the span;
   - emit inline tags of the form `<FACT q="question" a="answer">span</FACT>`.

3. **Validation.** For every returned span, its character offset is located in the source
   document and a `faithful` flag records whether the span is an **exact verbatim substring**.
   99.7% of spans are faithful; the rest are retained but flagged.

The annotation was produced by a concurrent, resumable annotator that issues live parallel
requests (not a batch API). The exact serving model is **not** recorded in the output records;
the Co-LMLM paper used Gemini-3.1-Pro for the equivalent stage.

---

## Files & schema

Both files are zstandard-compressed JSONL (one JSON object per line). See
[Decompression](#decompression) below.

### `data/seed.jsonl.zst` — the source documents

```json
{"id": "wikipedia-42", "source": "wikipedia", "text": "America's National Game is a book by Albert Spalding, published in 1911, ..."}
```

| field | meaning |
|---|---|
| `id` | stable document id (`wikipedia-<n>` / `fineweb-edu-<n>`) |
| `source` | `wikipedia` or `fineweb-edu` |
| `text` | the full document text |

### `data/annotations.jsonl.zst` — the fact annotations

```json
{"id": "wikipedia-42", "source": "wikipedia", "annotations": [
  {"span": "Albert Spalding", "question": "Who wrote the book America's National Game?", "answer": "Albert Spalding", "char_start": 37, "faithful": true},
  {"span": "1911", "question": "When was the book America's National Game published?", "answer": "1911", "char_start": 67, "faithful": true}
]}
```

| field | meaning |
|---|---|
| `id` / `source` | join key back to `seed.jsonl` |
| `annotations[].span` | the tagged text, a (usually verbatim) substring of the document |
| `annotations[].question` | a standalone question the span answers |
| `annotations[].answer` | a short answer; may paraphrase the span |
| `annotations[].char_start` | character offset of `span` in the source `text` (`-1` if not found) |
| `annotations[].faithful` | `true` iff `text[char_start:char_start+len(span)] == span` |

**The two files are meant to be used together:** `char_start` indexes into the `text` of the
matching `seed.jsonl` record, so resolving a span requires both.

---

## Worked example

Document `fineweb-edu` (Station Pier), source text:

> A crowd awaits a ship at Station Pier, Port Melbourne. ... Station Pier is one of Australia's
> longest operating passenger piers. ... including its early days as Railway Pier in the 1850s,
> and its upgrade in the 1920s ...

Selected annotations:

| question | answer | span |
|---|---|---|
| Where is Station Pier located? | `Port Melbourne` | `Port Melbourne` |
| What was Station Pier originally called? | `Railway Pier` | `Railway Pier` |
| When was Station Pier upgraded? | `the 1920s` | `the 1920s` |

Note that answers sometimes **normalize** the surface form (e.g. `S4: 48` → `Surah 4, verse 48`,
or reordered lists). This lexical variation between `answer` and `span` is intentional: it is
what teaches a downstream model to reproduce a fact from a retrieved value that differs from the
surrounding text.

To build a Co-LMLM training stream, one inserts `<FACT> answer </FACT>` immediately **before**
the span, leaving the original document text in place, e.g.:

> ... early days as `<FACT> Railway Pier </FACT>` Railway Pier in `<FACT> 1850s </FACT>` the 1850s ...

---

## Decompression

The files are `.zst` (zstandard). Any of:

```bash
# CLI (macOS: brew install zstd | Debian/Ubuntu: apt install zstd | Windows: winget install zstd)
zstd -d data/annotations.jsonl.zst -o annotations.jsonl
zstd -d data/seed.jsonl.zst        -o seed.jsonl
```

```bash
# or with the included helper (needs: pip install zstandard)
python decompress.py            # writes seed.jsonl and annotations.jsonl next to the .zst files
```

```python
# or stream in Python without writing to disk (pip install zstandard)
import json, zstandard
with open("data/annotations.jsonl.zst", "rb") as fh:
    with zstandard.ZstdDecompressor().stream_reader(fh) as r:
        buf = b""
        while (chunk := r.read(1 << 20)):
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                rec = json.loads(line)
                ...
```

## Loading & joining

```python
import json, zstandard

def read_zst_jsonl(path):
    with open(path, "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as r:
        buf = b""
        while (chunk := r.read(1 << 20)):
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                if line.strip():
                    yield json.loads(line)
        if buf.strip():
            yield json.loads(buf)

seed = {d["id"]: d["text"] for d in read_zst_jsonl("data/seed.jsonl.zst")}
for rec in read_zst_jsonl("data/annotations.jsonl.zst"):
    text = seed[rec["id"]]
    for a in rec["annotations"]:
        assert not a["faithful"] or text[a["char_start"]:a["char_start"] + len(a["span"])] == a["span"]
```

---

## Provenance, licensing & attribution

This is a **derived research artifact**. The two components have different terms:

- **Source document text** (contained in `seed.jsonl`):
  - Wikipedia (`wikimedia/wikipedia`, `20231101.en`) — **CC BY-SA 4.0**.
  - FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`) — **ODC-BY 1.0**; the underlying
    Common Crawl text is subject to Common Crawl's terms.
  Redistribution here is for research use; attribution is retained via the `source` field and
  these notices. If you use the text, comply with the upstream licenses.
- **Annotations** (`annotations.jsonl`) — machine-generated (question/answer/span tags). Provided
  as-is, without warranty, for research.
- **Methodology & prompt** are adapted from the Co-LMLM paper and its predecessor; please cite
  them if you build on this:
  - Co-LMLM — arXiv:2607.07707
  - LMLM / Rel-LMLM — *Pre-training Limited Memory Language Models with Internal and External
    Knowledge*, arXiv:2505.15962

The helper script `decompress.py` is released into the public domain (CC0).

No personal data, credentials, or API keys are included in this repository.
