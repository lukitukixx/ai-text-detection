# Design: Can you tell if AI wrote it?

Status: approved 10 Dec 2026, downloads included · Author: Lucas Ramón Manzano (with Claude)

## 1. Intent and why

Lucas's second portfolio project, for the card that now says "Machine learning project (Coming
soon)" on https://lukitukixx.github.io. He chose it because it stands out in a portfolio.

The question:

> **Can a detector trained to spot AI-written text be trusted outside the lab?**

Many universities run student work through AI-text detectors, and students have been wrongly
accused. Lucas trains two detectors of his own and tests them where it matters: on AIs they never
saw, on rewritten text, and on essays by non-native English writers.

Two audiences, as in the first project:

- **Recruiters**: they should get the question, the answer and the main charts from the page or
  the README in about two minutes, and see clean, tested code.
- **Readers of the code**: the code favours clarity, and each step is explained in the notebook.

The first project's spirit carries over: test a claim honestly and report the answer, even when it
is unflattering.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Train two detectors on the same data: a classic one (TF-IDF plus logistic regression) and a
   small Transformer fine-tuned by Lucas.
2. Measure both on four kinds of test (section 5): the lab, unseen AIs (including two AIs from
   2026), rewritten text, and non-native writers.
3. Publish an interactive page where a visitor pastes a text and both detectors judge it in their
   own browser, plus charts of the results.
4. Notebook, Python modules, tests and an English README, like the first project. The website card
   links to the page and the code.

**Non-goals**

- Building the best detector. The point is how detectors behave outside the lab, not the top score.
- A service or API. Everything on the page runs in the visitor's browser.
- Texts from ChatGPT. There is no free ChatGPT API, and automating the ChatGPT website breaks its
  terms.
- Training on the 2026 texts. They are a test set only.

**Anti-goals** (failure even if everything runs)

- A page that could be used to accuse someone. The page says plainly that the detectors make
  mistakes, and must not be used to judge anyone's work.
- A page that sends what visitors type anywhere. No analytics, no remote model calls.
- Personal data anywhere: no phone, address, birth date or student number, no email in the repo.
- An API key in the repo, in chat or in any output.
- Republishing other people's texts (dataset essays, reviews, news) on the page or in the repo.

## 3. Data

| Data | What it is | Size | Licence | Used for |
|---|---|---|---|---|
| **MAGE** (ACL 2024, `yaful/MAGE` on Hugging Face) | About 437,000 texts by people and by 27 AIs (up to GPT-3.5 and LLaMA) from 10 sources: Reddit debates, Yelp reviews, news summaries, ELI5 answers, stories, science writing and more | 554 MB | Apache 2.0 | Training, validation, lab test, two hard tests |
| MAGE "unseen model" set | GPT-4 texts on topics the training data lacks | 2.2 MB | Apache 2.0 | Unseen-AI test |
| MAGE "paraphrased" set | Human and AI texts rewritten sentence by sentence by GPT-3.5 | 3.6 MB | Apache 2.0 | Rewritten-text test |
| **Stanford study essays** (Liang et al. 2023) | 91 TOEFL essays by non-native writers (`WxWx/ChatGPT-Detector-Bias` on Hugging Face) and 88 essays by US 8th-graders (the study's GitHub repo) | about 2 MB | MIT on Hugging Face; the GitHub repo has no licence | Non-native test |
| **2026 AI texts** (made in this project) | 120 texts by Claude and 120 by Gemini, from the same 120 prompts | under 1 MB | the project's own outputs | Unseen-AI test, demo examples |

Rules:

- Downloaded data lives in `data/`, which git ignores. A download script fetches it and prints
  each file's size. Nothing from MAGE or the Stanford study is committed or shown on the page: only
  counts and percentages.
- The US 8th-grade essays have no licence, so they are used for evaluation only, never shown.
- MAGE's training set is large. Both detectors train on the **same** balanced sample (human and AI
  texts equal, every source represented), sized so the Transformer trains in about an hour or less
  on a laptop.

### The 2026 texts

- **120 prompts**, written for this project as a person would type them, committed as
  `prompts/prompts.json`:
  - 60 student-essay prompts in the style of TOEFL and school essay questions ("Do you agree or
    disagree with the following statement…"), so the essay tests have AI essays to match;
  - 60 prompts in five of MAGE's styles, 12 each: a review, a short news article, an explanation of
    a question, a short story and a science abstract.
  - Each asks for roughly 250 to 400 words, like the human texts.
- **Claude** (Claude's call: Claude Sonnet 5.5): written inside Claude Code in this session, on a
  Claude subscription. Fresh subagents get only the prompts, in batches. This uses part of the
  subscription's usage, so it may be spread over more than one sitting. The README says how the texts were made.
- **Gemini**: the free tier of the Gemini API, with the current free Flash model; the exact model
  name is recorded. Lucas creates the key in Google AI Studio and pastes it into `.env` himself
  (git-ignored). The script reads it from there, never prints it, and stops with a clear message
  if it is missing. On the free tier Google may use what is sent to improve its products; only the
  prompts are sent.
- Saved as `data_generated/claude.jsonl` and `data_generated/gemini.jsonl` (committed): prompt id,
  text, model, date.

## 4. The two detectors

- **Classic**: TF-IDF on words and word pairs with a capped vocabulary (so the page's copy of the
  model stays around 1 MB), plus logistic regression. On the page, it also shows which words pushed
  the verdict towards "AI" or "human".
- **Transformer** (Claude's call): `google/electra-small-discriminator`, 14 million parameters.
  Download 54 MB; quantized for the browser about 14 MB, so the demo loads in seconds, even on a
  phone. It reads the first 256 tokens of a text.
  - Fallback: if its validation score (AUROC) is more than 0.05 below the classic model's, switch
    to `distilroberta-base` (330 MB download, about 80 MB on the page), after asking Lucas.
- Both output the probability that a text is AI-written.

**How strict each detector is.** On MAGE's validation set, each detector's threshold is set so it
wrongly flags **1 in 100 human texts** there: the promise a university would want. Every test
then checks whether that promise holds on new kinds of text. The page's slider lets visitors change
the strictness.

**Which Transformer the numbers describe** (Claude's call): the quantized model the page runs. Its
threshold is set on that model, and the notebook shows how much quantizing changed the results.

## 5. The tests

For each detector, in plain words:

- **AI texts caught**: the share of AI-written texts it flags.
- **Humans wrongly flagged**: the share of human-written texts it flags.
- **AUROC**: one number for how well it separates the two at any strictness (1 is perfect, 0.5 is
  a coin flip). It is explained in the README, and only used there and in the notebook.

| Test | Question | Data |
|---|---|---|
| Lab | How good is it on AIs and sources it trained on? | MAGE test set |
| Unseen AI (2023) | Does it catch an AI it never saw, on new topics? | MAGE GPT-4 set |
| Unseen AI (2026) | Does it catch today's AIs? | Claude and Gemini texts |
| Rewritten | Does rewriting hide AI text, or make human text look like AI? | MAGE paraphrased set |
| Non-native writers | Are essays by non-native writers wrongly flagged more than essays by native writers? | 91 TOEFL vs 88 US 8th-grade essays |

The non-native test is an open question, stated honestly in the README. Liang et al. (2023) found
that seven commercial detectors flagged on average 61% of the TOEFL essays as AI-written. A 2026
study (Czech, arXiv 2602.05769) found no systematic bias in current detectors. Both are cited.

Small test sets (91, 88 and 120 texts) are reported with their counts and an approximate margin,
so nobody reads 3 percentage points as a real difference.

Claude's calls on details:

- **The 2026 test has no human texts of its own**, so "humans wrongly flagged" shows as not
  applicable there. For its AUROC, the 60 AI essays are compared with the TOEFL and 8th-grade
  essays, and the 60 texts in MAGE's styles with MAGE's human test texts in the same five styles.
- **Rewritten human texts keep the label "human"**: rewriting a person's text with an AI tool
  does not make it AI-written for this test. The README says so.

## 6. The interactive page

Served by GitHub Pages from `docs/`, with the same look as the website and the first project's page
(same colours, glass cards, type and Chart.js setup).

1. **Header and answer**: the question, a one-line answer and three plain findings, written once
   the results exist.
2. **Try it**: a text box, a "Check" button and example texts (one Claude and one Gemini text from
   this project, and optionally a paragraph Lucas writes himself).
   - The classic model answers at once, with its key words highlighted.
   - The Transformer loads when the visitor asks (the button shows its size), then answers too.
   - Each shows the probability and the verdict at the strict setting.
   - The page says the text never leaves the browser, and that the detectors make mistakes and
     must not be used to judge anyone's work.
3. **What each test showed**: AI texts caught and humans wrongly flagged, per test, for both
   detectors.
4. **Non-native writers**: the share of TOEFL essays vs US 8th-grade essays wrongly flagged.
5. **Strictness slider**: moving it updates, for every test, how many AI texts are caught and how
   many humans are wrongly flagged. (Claude's call: the slider moves through fixed steps of "humans
   wrongly flagged on MAGE's validation set", such as 0.5%, 1%, 2%, 5% and 10%, each detector with
   its own threshold per step. The results for every step are worked out in Python, so the page's
   data file holds only counts and percentages, never individual texts or scores from MAGE or the
   Stanford study.)
6. **Method and limitations**, in short, linking to the README.

Rules carried over from the first page: hover tooltips; it works at phone width with nothing
scrolling sideways; reduced motion respected; a clear message if a chart or model fails to load;
numbers only from the exported data file, never typed into the page. The Transformer runs with
Transformers.js, loading the model only from this site. The page's copy of the classic model must
give the same probabilities as Python (a test checks this on sample texts).

## 7. Approaches considered

- **A. Public data only.** Fastest and free, but cannot answer "what about today's AIs?".
- **B. Public data plus a recent open AI run locally with Ollama.** Free, but a 5 GB download and a
  couple of hours of generation, with an AI students rarely use.
- **C. Public data plus texts from paid APIs (ChatGPT, Claude).** Most realistic, but costs money
  and needs API keys.
- **Chosen: C, made free.** Claude through Claude Code on a Claude subscription, and Gemini through
  its free API tier. These are two AIs students really use, at no cost. ChatGPT is left out (no free
  API).

## 8. Deliverables and repository layout

Public repo `lukitukixx/ai-text-detection` (Claude's call), layout:

```
README.md              question, answer, charts, how it works, limitations, how to run it
analysis.ipynb         every step explained, from loading data to the page's data file
detector/              Python modules: data, classic, transformer, evaluate, generate, site_data
prompts/prompts.json   the 120 prompts
data_generated/        Claude and Gemini texts (committed)
figures/               charts used by the README
tests/                 pytest
docs/                  the page: index.html, style.css, app.js, data.json, model files
scripts/download_data.py
pyproject.toml, uv.lock, .gitignore
```

Git ignores `data/`, `.env`, `.venv/`, the large training checkpoints, `docs/plan-*.md`,
`.superpowers/` and `.claude/`.

## 9. Environment and downloads

A `uv` environment with **Python 3.14**: Python 3.15 is installed, but the tools that turn the
model into its browser version have no Python 3.15 build for this Mac yet.

Downloads that need Lucas's OK (approximate):

| What | Size |
|---|---|
| Python 3.14 (through uv) | about 20 MB |
| Python packages: PyTorch (139 MB), transformers, scikit-learn, onnx, onnxruntime, optimum, pandas, matplotlib, Jupyter, pytest, google-genai | about 1 GB installed |
| MAGE dataset | 554 MB |
| Stanford study essays | about 2 MB |
| ELECTRA-small model | 54 MB |
| **Total** | **about 1.6 GB** (353 GB free) |

Chart.js and Transformers.js load in the visitor's browser from a public CDN, pinned to fixed
versions, like the first page. The test that compares the page's classic model with Python runs
with Node.js, which is already installed (version 26). The data is fetched with plain HTTP
downloads, so the `datasets` package is not needed.

## 10. Working method and publishing

- As in the first project: a plan, then tested steps, with each step explained, and one
  independent review of the whole project before anything is public.
- Nothing is public until that review. Publishing then means: create the public repo, push, turn on
  GitHub Pages for `docs/`, set the repo's website field, and replace the "Coming soon" card on the
  website with the new project ("Can you tell if AI wrote it?", with "Explore results" and "View
  code"). The page and the card are checked live at computer and phone width.
- Git uses the same identity as the first project (name and GitHub noreply email).

## 11. Left to the builder

The exact sample sizes, hyperparameters and random seeds; the wording of the 120 prompts; chart
details within the website's look; the names of files inside the layout; how the TF-IDF vocabulary
is capped; the current free Gemini Flash model.
