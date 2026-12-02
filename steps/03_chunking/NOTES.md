# Step 03 — Chunking

## The idea

Steps 01–02 used one-sentence passages we wrote by hand. Real documents are pages long, and they can't be embedded whole:

1. **Silent truncation.** `all-MiniLM-L6-v2` reads at most **256 tokens** (about 150–200 words). Everything after that is dropped without an error.
2. **Blurry vectors.** One vector for a text about leave, travel and IT sits "somewhere in HR". A specific question matches it weakly.
3. **Prompt cost and noise.** Whole documents in the prompt are expensive and bury the one sentence that matters.

So documents are split into **chunks**. Each chunk is embedded, retrieved and sent to the LLM on its own.

## The trade-off: chunk size

| Too small | Too large |
|---|---|
| Sharp vectors, precise matches | Blurry vectors, weaker matches |
| A fact and its condition end up in different chunks | Conditions and exceptions stay together |
| "This applies only after…": applies to what? | Lots of irrelevant text goes into the prompt |
| Many chunks to store and search | Over 256 tokens: the tail is silently lost |

## Strategies (`rag/chunking.py`)

| Strategy | How | Weak spot |
|---|---|---|
| `fixed` | cut every N characters, overlap in characters | cuts mid-word and mid-sentence |
| `sentence` | pack whole sentences up to N characters, overlap in whole sentences | the regex splitter breaks on "e.g. ", and a bullet list has no full stops, so the whole list becomes one "sentence" |
| `recursive` | paragraphs → lines → sentences → words: the biggest unit that fits | no overlap in our version |
| `+ headings` | split at markdown headings first, then run one of the above inside each section | needs structured documents |

Semantic chunking (start a new chunk where neighbouring sentences stop being similar) is not built: it costs an embedding per sentence, and splitting by headings gets most of the benefit for free on structured documents.

## Overlap

The end of one chunk repeats at the start of the next, so a fact that straddles a boundary is complete in at least one chunk. It costs duplicated text. Typical: 10–20% of the chunk size, or one sentence.

Python trap in `sentence_chunks`: `current[-0:]` is the whole list, not an empty one, so overlap 0 needs its own branch.

## Metadata and contextual headers

Every `Chunk` has `source`, `section` (the heading path, e.g. `Employee Handbook > Leave > Vacation`) and `index`.
- **Citations**: the prompt shows `[1] (Employee Handbook > Leave > Vacation)` before the text.
- **Filtering later**: Step 10's permissions need the source on every chunk.
- **Contextual headers**: `Chunk.embedding_text` is `section + "\n" + text`. We embed that, but show and send the plain text. *"Up to 5 days can be carried over"* never says "vacation", but its embedding now does.

A stronger version is Anthropic's *contextual retrieval*, where an LLM writes a context sentence for every chunk. It costs one LLM call per chunk.

`SearchResult` got an `index` field so `retrieve()` can map a search hit back to its `Chunk` and that chunk's metadata.

`split_markdown_sections` trap: `sections.append(Section(list(path), body))` must copy `path`. Without `list()`, every section would share one list and all of them would end up with the last heading.

## Run

```bash
python steps/03_chunking/chunking.py      # retrieval only, no LLM, about 25 s
streamlit run app.py                      # page "03 · Chunking"
```

## Test document

`data/handbook.md` is about 1,000 words in 18 sections and these traps:
- "This applies only after 6 months of service.": a pronoun whose subject is the previous sentence.
- "Up to 5 days can be carried over to the next year.": never says "vacation".
- A bullet list of reimbursable expenses (visa fees is one bullet).
- A long VPN troubleshooting section (about 1,100 characters, one paragraph).

The script asks 9 questions. Each has a phrase that must appear in one of the top 3 chunks for it to count as a hit.

## Findings

Run on 2026-12-01. The LLM spot checks used `LLM_BACKEND=claude-code` (Opus 4.5).

**Hits at 300 characters (out of 9):**

| fixed | sentence | recursive | sentence + headings | recursive + headings |
|---|---|---|---|---|
| 9 | **7** | 9 | 9 | 9 |

**Hits by chunk size:**

| size | fixed | sentence | recursive | sentence + headings | recursive + headings |
|---|---|---|---|---|---|
| 150 | 6 | 7 | 7 | 8 | 8 |
| 200 | 7 | 7 | 7 | 8 | 8 |
| 300 | 9 | 7 | 9 | 9 | 9 |
| 600 | 9 | 9 | 9 | 9 | 9 |
| 1500 | 9 | 9 | 9 | 9 | 9 |

**Contextual headers** (hits with the plain text embedded vs with the heading path in front):

| | 200 chars | 300 chars | 600 chars |
|---|---|---|---|
| sentence + headings | 8 → 8 | 8 → 9 | 8 → 9 |
| recursive + headings | 7 → 8 | 8 → 9 | 8 → 9 |

At 300 and 600 characters, the question the headers fix is always the same one: *"Can I keep holiday days I didn't use?"*

**Truncation:** none at 600 characters or below (the largest chunk was 145 tokens: fixed-size within headings, including the header). Sentence chunks of 1,500 characters without headings reach 317 tokens, and 4 of 5 chunks are truncated.

Observations, compared with the predictions:

1. **"Fixed-size retrieves worst" mostly did not hold.** At 300 characters and above it found every answer, because 20% character overlap keeps each fact whole in at least one chunk. It only fell behind at 150–200 characters. Its chunks also keep the raw `### Vacation` heading lines, so they carry heading words by accident. The cost shows elsewhere: chunks start like `"r at least 8 weeks…"` and `"arental leave\nEmployees…"`. Opus still answered correctly from them, but the citations have no section and the chunks are hard for a person to read.
2. **Plain sentence chunking was the worst at 300 characters**, and not because of sentence boundaries. The bullet list has no full stops, so the regex keeps the whole list plus its heading as one 430-character "sentence". That chunk's vector is blurry, and "Will the company pay for my visa?" missed it (the top hits were the notice period and the reimbursement timing). Lists and tables need line-aware splitting, which is what `recursive` does.
3. **Contextual headers held: they fixed the "carried over" trap.** Embedded as plain text, the vacation chunks lose to the *Public holidays* section, which matches the word "holiday". With `Leave > Vacation` in front, a vacation chunk reaches the top 3. It is still only #2, so it's a rescue rather than a clear win. Words in a question that don't appear in the document are a recurring problem; Step 06's keyword search won't fix this one either, because "holiday" is the misleading word.
4. **Small chunks miss things** (6–8/9 at 150–200 characters). **Big chunks lose matches too.** With 1,500-character recursive chunks and no headings, the holiday question scored below 0.3 for every chunk: the LLM was never called and the answer was "I don't know". The facts were there, but averaged into a vector about something else. Three of those five chunks were also over 256 tokens.
5. **Sentence or recursive + headings at about 300–600 characters was best overall:** every answer found at 300 and above, clean chunk boundaries, and a section path for citations. The parental leave answer from these chunks cited `[1]`, a chunk labelled `Leave > Parental leave`; the fixed-size version cited `[2]`, an unlabelled fragment.
6. **This test is easy to pass.** With 20–30 chunks, the top 3 is 10–15% of the whole document, and a single run of 9 questions can't separate strategies that all score 9/9. Scores are also close: the visa chunk passed at 0.30–0.33, right on the threshold. Step 05 replaces this with a proper evaluation set and metrics (recall@k, MRR).

## Small-to-big (later)

Retrieve with small chunks for precise matching, but send the LLM the whole section they came from for complete context. The `section` metadata makes this possible. It's an option to revisit after Step 05, when it can be measured.
