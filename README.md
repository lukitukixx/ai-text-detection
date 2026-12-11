# Can you tell if AI wrote it?

**Can a detector trained to spot AI-written text be trusted outside the lab?**

Many universities run student work through AI-text detectors, and students have been wrongly
accused. I trained two detectors of my own and tested them where it matters: on AIs they never
saw, on text an AI had rewritten, and on essays by people writing English as a second language.

## The answer

**Not reliably.** Set to wrongly flag 1 in 100 human texts, the better of my two detectors (a
small Transformer) caught 55% of AI texts like the ones it learned from, but only 14% of Claude's
texts from 2026 and 17% of Gemini's. On new kinds of human writing its promise broke: it
wrongly flagged 8% of human texts on new topics, 18% of human texts an AI had reworded, and 25% of
essays by non-native English writers, against 7% of essays by US 8th-graders.

**[Explore the results interactively](https://lukitukixx.github.io/ai-text-detection/)**: paste a
text and both detectors judge it in your browser (nothing you type is sent anywhere), then move a
slider to see how the results change with the strictness.

## The evidence

Each detector's threshold was set so that it wrongly flags **1 in 100** human texts on MAGE's
validation set: the kind of promise a university would want. The table shows whether that promise
held on texts the detectors had never seen.

| Test | Classic (word counts): AI caught | Classic (word counts): humans wrongly flagged | Transformer (ELECTRA-small): AI caught | Transformer (ELECTRA-small): humans wrongly flagged |
|---|---|---|---|---|
| Lab | 22.0% | 1.2% | 54.7% | 1.1% |
| Unseen AI (GPT-4, 2023) | 21.8% | 3.0% | 69.0% | 8.3% |
| Claude (2026) | 8.3% | n/a | 14.2% | n/a |
| Gemini (2026) | 5.0% | n/a | 16.7% | n/a |
| Rewritten by AI | 18.2% | 7.9% | 50.4% | 17.9% |
| Non-native essays (TOEFL), wrongly flagged | n/a | 3.3% | n/a | 25.3% |
| US 8th-grade essays, wrongly flagged | n/a | 8.0% | n/a | 6.8% |

![AI texts caught and human texts wrongly flagged in each test](figures/results_by_test.png)

The Transformer separates human from AI text better than the word-count model (its AUROC,
below, is higher in every test but one: on Claude's texts the two are level), but both fall
apart outside the lab.
On GPT-4 texts the Transformer still caught 69%, yet only by flagging 8% of the human texts on
those new topics: the strictness set on the validation set no longer meant 1 in 100. Today's AIs
were the hardest to catch. Of Claude's 120 texts it caught 17 (14%), and 15 of those were essays;
of the 60 reviews, news articles, explanations, stories and abstracts it caught 2. Gemini's texts
fared much the same: 20 of 120 caught (17%), 18 of them essays.

![Share of TOEFL and US 8th-grade essays wrongly flagged as AI](figures/non_native.png)

The Transformer wrongly flagged 23 of the 91 TOEFL essays (25%, 95% range 17–35%) against 6 of
the 88 US essays (7%, range 3–14%). The ranges do not overlap, so the gap is unlikely to be chance.
The classic detector showed no such gap (3 of 91 against 7 of 88). On the open question below,
then, one detector sides with Liang et al. and the other with the 2026 study: whether a detector
is unfair to non-native writers depends on the detector, and has to be checked for each one.

![AI texts caught at each strictness](figures/strictness.png)

A looser setting catches more AI text, but slowly for today's AIs: even wrongly flagging 1 in 10
human texts, a rate no school could accept, the Transformer still missed 45% of Claude's texts
and 43% of Gemini's.

**AUROC** is one number for how well a detector separates human from AI text at *any* strictness:
1 is perfect, 0.5 is a coin flip. For the 2026 texts, which have no human texts of their own, each
AI text is compared with human texts of the same kind: the 60 essays with the TOEFL and 8th-grade
essays, and the 60 reviews, news articles, explanations, stories and abstracts with MAGE's human
test texts from the matching sources.

| Test | Classic (word counts) | Transformer (ELECTRA-small) |
|---|---|---|
| Lab | 0.80 | 0.94 |
| Unseen AI (GPT-4, 2023) | 0.76 | 0.90 |
| Claude (2026) | 0.65 | 0.65 |
| Gemini (2026) | 0.59 | 0.69 |
| Rewritten by AI | 0.61 | 0.74 |

## How it works

**Data**

- **MAGE** ([Li et al., ACL 2024](https://aclanthology.org/2024.acl-long.3/)): about 437,000
  texts written by people and by 27 AIs (up to GPT-3.5 and LLaMA) from ten sources, from Yelp
  reviews and news summaries to Reddit debates, stories and science writing. Both detectors learn
  from the same balanced sample of its training set: 15,000 human and 15,000 AI texts.
- **MAGE's two hard tests**: GPT-4 texts on topics missing from the training data, and the same
  set rewritten sentence by sentence by GPT-3.5.
- **The 2026 texts**: 120 prompts written for this project (60 essay questions in the style of
  TOEFL and school essays, and 12 each of reviews, news articles, explanations, stories and science
  abstracts), each answered by Claude and by Gemini in a single reply. Markdown heading, bold and
  italic marks were removed, as if each reply had been pasted into a document, and one Gemini
  reply that ended with a note about its own word count was asked for again. They are in
  [`data_generated/`](data_generated/), with the prompts in [`prompts/prompts.json`](prompts/prompts.json).
- **The non-native essays**: the 91 TOEFL essays and 88 US 8th-grade essays from
  [Liang et al. (2023)](https://arxiv.org/abs/2304.02819), all written by people.

**The two detectors**

- **Classic**: counts of 20,000 words and word pairs (TF-IDF), weighed by logistic regression. It
  can say which words pushed its verdict, and the page shows them. Its strongest "human" words
  include quirks of MAGE's sources, such as "cmv" and "change my view" from Reddit debates and
  "url0", a placeholder for links: part of what it learned is where a text came from, not who
  wrote it.
- **Transformer**: [ELECTRA-small](https://huggingface.co/google/electra-small-discriminator), a
  14-million-parameter language model, fine-tuned for two passes over the training sample. It
  reads the first 256 tokens of a text (about 190 words). For the page its weights are stored as
  8-bit numbers (14 MB) and it runs in the browser with Transformers.js; the maths stays in full
  precision, so the page gives the same scores as the notebook. Every result here is for that
  shrunk model, and the notebook shows how little shrinking changed it.

**The tests**

| Test | Question |
|---|---|
| Lab | How good is it on AIs and sources it trained on? (MAGE's test set) |
| Unseen AI (GPT-4, 2023) | Does it catch an AI it never saw, on new topics? |
| Claude and Gemini (2026) | Does it catch today's AIs? |
| Rewritten by AI | Does rewriting hide AI text, or make human text look like AI? |
| Non-native writers | Are essays by non-native writers wrongly flagged more often than essays by native writers? |

**Rewritten human texts count as human here.** In the rewritten test, MAGE labels them as
AI-written, because an AI produced the final wording. This project keeps them as human: rewording
a person's text with an AI tool does not make the ideas AI-written, and a student who does it
should not be told they did not write it. Each test reports its counts and a 95% margin, so a gap
of a few points between small groups is not read as a real difference.

## Limitations

- A handful of test sets, some of them small (120 texts per AI, under 100 essays per group), so
  several results have wide margins.
- English only.
- The 2026 texts come from one set of prompts, and each is a single reply, changed only by removing
  its Markdown marks. People who edit AI text, or ask for a particular style, make detection harder.
- The Claude texts were written through Claude Code (Claude Sonnet 5.5), whose setup differs from
  the Claude app. The Gemini texts came from the free tier of the Gemini API, from Gemini 3.5
  Flash-Lite, Google's smaller model: the free tier allows only 20 replies a day from the full
  Gemini 3.8 Flash. Texts from a bigger model may be harder or easier to catch.
- The rewritten test uses one paraphrasing model, GPT-3.5, from 2023.
- The US essays were written by 8th-graders, not by university students, so the native and
  non-native groups differ in age and schooling as well as in language.
- On the non-native question the research disagrees: Liang et al.
  ([arXiv 2304.02819](https://arxiv.org/abs/2304.02819)) found that seven commercial detectors
  flagged on average 61% of the TOEFL essays as AI-written, while a 2026 study
  ([arXiv 2602.05769](https://arxiv.org/abs/2602.05769)) found no systematic bias in current
  detectors. Two detectors and 179 essays cannot settle it.

## A warning

These detectors make mistakes, including on text that people wrote themselves. They **must not be
used to judge** anyone's work, and neither should any other AI-text detector on its own.

## How to run it

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.14 and the packages.

```bash
uv sync
uv run python scripts/download_data.py    # MAGE and the essays into data/ (about 560 MB)
uv run jupyter lab analysis.ipynb         # run every cell: trains, tests, writes the page data
uv run pytest -q                          # the tests
```

The notebook reuses a fine-tuned Transformer from `checkpoints/electra/` if one is there; training
it takes about 40 minutes on a recent laptop with a GPU. To serve the page locally:
`python3 -m http.server --directory docs`.

The Claude and Gemini texts are already in `data_generated/`. To make new Gemini texts, create a
free API key in Google AI Studio and put it in a file called `.env` as `GEMINI_API_KEY=...`; git
ignores that file, so the key is never committed. Then run
`uv run python -m detector.generate gemini --model <model name>`
(`uv run python -m detector.generate models` lists the free Flash models). The Claude texts were
written by Claude Code subagents that were given only the prompts.

## Project layout

```
README.md              this file
design.md              the design this project was built from
analysis.ipynb         every step explained, from loading data to the page's data file
detector/              data.py, classic.py, transformer.py, evaluate.py, generate.py, site_data.py
prompts/prompts.json   the 120 prompts
data_generated/        the Claude and Gemini texts
figures/               the charts in this README
tests/                 pytest (the page's JavaScript is checked against Python with Node.js)
docs/                  the interactive page: index.html, style.css, app.js, data.json, model files
scripts/               download_data.py
```

## Credits

- **MAGE**: Li et al., "MAGE: Machine-generated Text Detection in the Wild", ACL 2024
  ([paper](https://aclanthology.org/2024.acl-long.3/), dataset
  [`yaful/MAGE`](https://huggingface.co/datasets/yaful/MAGE), Apache 2.0).
- **The essays**: Liang et al., "GPT detectors are biased against non-native English writers",
  2023 ([arXiv 2304.02819](https://arxiv.org/abs/2304.02819)). The TOEFL essays come from
  [`WxWx/ChatGPT-Detector-Bias`](https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias) (MIT)
  and the 8th-grade essays from the study's
  [GitHub repository](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias), which has no licence,
  so they are used only to count results, never shown.
- **ELECTRA-small**: Google ([`google/electra-small-discriminator`](https://huggingface.co/google/electra-small-discriminator), Apache 2.0).
- **On the page**: [Chart.js](https://www.chartjs.org/) and
  [Transformers.js](https://huggingface.co/docs/transformers.js).

Nothing from MAGE or the essay study is copied into this repository or onto the page: only counts,
percentages and AUROC values.

By [Lucas Ramón Manzano](https://lukitukixx.github.io/).
