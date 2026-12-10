/*
  app.js: the demo and the charts.

  Every result comes from data.json, which the notebook writes with detector/site_data.py; this
  file only formats and draws. The demo scores typed text with the classic model's JavaScript
  copy (classic.js) and, if the visitor asks, with the Transformer through Transformers.js. The
  text is never sent anywhere: both run in the browser, and the Transformer's files come from
  this site.
*/

import { MIN_WORDS, prepareModel, scoreText, wordCount } from "./classic.js";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const README = "https://github.com/lukitukixx/ai-text-detection#the-evidence";
const DETECTORS = ["classic", "transformer"];
const NAMES = { classic: "Classic", transformer: "Transformer" };

// ---------- Colours (the README figures' hues, stepped for a dark page) ----------

const COLORS = { classic: "#338ced", transformer: "#e76624" };
const TEST_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"];
const INK = "#F3F5FB";
const INK_2 = "#C4CAD9";
const INK_3 = "#959DB1";
const GRID = "rgba(255, 255, 255, 0.08)";
const MARKER = "rgba(169, 193, 255, 0.55)";

// ---------- Formatting ----------

const pct = (k, n, digits = 1) => (n ? `${((100 * k) / n).toFixed(digits)}%` : "n/a");
const short = (x) => `${x.toFixed(x < 10 ? 1 : 0)}%`; // as on the bars: 3.5%, 87%
const range = (low, high) => (low == null ? "" : `95% range ${(100 * low).toFixed(1)}–${(100 * high).toFixed(1)}%`);
const thousands = (x) => x.toLocaleString("en-GB");
const oneIn = (step) => `1 in ${Math.round(1 / step)}`; // 0.01 -> "1 in 100"
const stepKey = (step) => String(step); // data.json keys: "0.005", "0.01", ... (same as Python's str)
const isNarrow = () => window.matchMedia("(max-width: 600px)").matches;
// On phones a long label goes on two lines ("Unseen AI" / "(GPT-4, 2023)"); re-checked on every resize.
const wrapLabel = (label) => (isNarrow() && label.includes(" (") ? label.replace(" (", "\n(").split("\n") : label);

// ---------- Shared state: the strictness step, which everything follows ----------

const state = { data: null, step: null, listeners: [] };

function onStep(listener) {
  state.listeners.push(listener);
}

function setStep(step) {
  state.step = step;
  document.querySelectorAll("[data-step]").forEach((el) => (el.textContent = oneIn(step)));
  for (const listener of state.listeners) listener(step);
}

// ---------- The demo ----------

const demo = {
  classic: null, // the prepared classic model
  classifier: null, // the Transformers.js pipeline, once loaded
  last: { classic: null, transformer: null }, // probabilities for the current text
  run: 0, // increases with every Check, so an old answer never overwrites a newer one
};

const $ = (id) => document.getElementById(id);

function threshold(detector) {
  return state.data?.meta.thresholds?.[detector]?.[stepKey(state.step)];
}

// Two percentages with just enough decimals that they never look equal (99.42% vs 99.43%).
function percentPair(a, b) {
  for (let digits = 1; digits < 4; digits++) {
    const [x, y] = [(100 * a).toFixed(digits), (100 * b).toFixed(digits)];
    if (x !== y) return [`${x}%`, `${y}%`];
  }
  return [`${(100 * a).toFixed(4)}%`, `${(100 * b).toFixed(4)}%`];
}

// "AI probability 99.12%. Not flagged at the 1 in 100 setting, which flags above 99.42%."
function verdict(detector, probability) {
  const body = document.createDocumentFragment();
  const strong = document.createElement("strong");
  body.append(strong, " ");
  const t = threshold(detector);
  if (t === undefined) {
    strong.textContent = `AI probability ${(100 * probability).toFixed(1)}%.`;
    body.append("The results file did not load, so there is no verdict.");
    return body;
  }
  const [shown, line] = percentPair(probability, t);
  strong.textContent = `AI probability ${shown}.`;
  const flagged = probability > t;
  const span = document.createElement("span");
  span.className = flagged ? "verdict-flagged" : "verdict-clear";
  span.textContent = flagged ? "Flagged as AI" : "Not flagged";
  body.append(span, ` at the ${oneIn(state.step)} setting, which flags above ${line}.`);
  return body;
}

function showTerms(terms) {
  const list = $("classic-terms");
  list.replaceChildren(
    ...terms.map(({ term, weight }) => {
      const item = document.createElement("li");
      item.className = weight > 0 ? "to-ai" : "to-human";
      item.textContent = `${term} ${weight > 0 ? "→ AI" : "→ human"}`;
      item.title = `${weight > 0 ? "Pushes towards AI" : "Pushes towards human"} (${weight.toFixed(3)})`;
      return item;
    }),
  );
}

function render(detector) {
  const probability = demo.last[detector];
  if (probability == null) return;
  const body = $(`${detector}-body`);
  body.dataset.probability = String(probability); // the exact value, for checking the page against Python
  body.replaceChildren(verdict(detector, probability));
  if (detector === "transformer" && demo.truncatedNote) body.append(" ", demo.truncatedNote);
}

async function check() {
  const text = $("text-input").value;
  const run = ++demo.run;
  demo.last = { classic: null, transformer: null };
  demo.truncatedNote = "";
  $("classic-terms").replaceChildren();
  const words = wordCount(text);
  if (words < MIN_WORDS) {
    const message = `Too short to judge: paste at least ${MIN_WORDS} words (this has ${words}).`;
    $("classic-body").textContent = message;
    if (demo.classifier) $("transformer-body").textContent = message;
    return;
  }

  if (demo.classic) {
    const { probability, terms } = scoreText(demo.classic, text);
    demo.last.classic = probability;
    render("classic");
    showTerms(terms);
  } else {
    $("classic-body").textContent = "The classic model did not load. Reload the page to try again.";
  }

  if (demo.classifier) {
    $("transformer-body").textContent = "Reading…";
    await new Promise((resolve) => setTimeout(resolve)); // let the page paint first
    const [scores, tokens] = await scoreWithTransformer(text);
    if (run !== demo.run) return; // a newer Check started meanwhile
    demo.last.transformer = scores;
    const max = state.data?.meta.max_tokens ?? 256;
    demo.truncatedNote = tokens > max ? `It read only the first ${max} tokens of this text.` : "";
    render("transformer");
  }
}

// Score with the same tokens Python reads: [CLS], the text's first 254 tokens, [SEP].
// (Transformers.js's own truncation cuts after adding [SEP], so it would drop it and score a
// slightly different input.) Returns the AI probability and the text's length in tokens.
async function scoreWithTransformer(text) {
  const { tokenizer, model } = demo.classifier;
  const max = state.data?.meta.max_tokens ?? 256;
  const [cls, sep] = tokenizer.encode(""); // an empty text is just [CLS] [SEP]
  const tokens = tokenizer.encode(text, { add_special_tokens: false });
  const ids = [cls, ...tokens.slice(0, max - 2), sep];
  const tensor = (values) => new demo.Tensor("int64", BigInt64Array.from(values, BigInt), [1, values.length]);
  const { logits } = await model({
    input_ids: tensor(ids),
    attention_mask: tensor(ids.map(() => 1)),
    token_type_ids: tensor(ids.map(() => 0)),
  });
  const [human, ai] = logits.data; // label 0 is "human", 1 is "ai"
  return [1 / (1 + Math.exp(human - ai)), tokens.length + 2]; // softmax of the two scores
}

async function loadTransformer() {
  const button = $("load-transformer");
  const body = $("transformer-body");
  button.disabled = true;
  body.textContent = "Loading the Transformer…";
  try {
    const { pipeline, env, Tensor } = await import(TRANSFORMERS_URL);
    demo.Tensor = Tensor;
    env.allowRemoteModels = false; // never fetch a model from anywhere but this site
    env.useBrowserCache = false; // its cache never expires, so an updated model would never reach returning visitors
    env.allowLocalModels = true;
    env.localModelPath = new URL("./", window.location.href).pathname; // docs/model/ on this site
    demo.classifier = await pipeline("text-classification", "model", { dtype: "q8" });
    button.hidden = true;
    body.textContent = "Ready. Press Check to score your text.";
    if ($("text-input").value.trim()) await check();
  } catch (error) {
    console.error(error);
    body.textContent = "The Transformer could not load. The classic detector still works.";
    button.disabled = false;
    button.textContent = "Try loading the Transformer again";
  }
}

function setUpDemo(data) {
  $("check-button").addEventListener("click", check);
  $("load-transformer").addEventListener("click", loadTransformer);
  for (const example of data?.examples ?? []) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "pill";
    button.textContent = `Example: ${example.model} ${example.kind}`;
    button.addEventListener("click", () => {
      $("text-input").value = example.text;
      check();
    });
    $("examples").append(button);
  }
  onStep(() => DETECTORS.forEach(render));
}

// ---------- Charts ----------

function setDefaults() {
  const d = Chart.defaults;
  d.color = INK_2;
  d.font.family = getComputedStyle(document.body).fontFamily;
  d.font.size = 13;
  d.borderColor = GRID;
  d.maintainAspectRatio = false;
  Object.assign(d.plugins.tooltip, {
    backgroundColor: "rgba(8, 11, 22, 0.96)",
    borderColor: "rgba(255, 255, 255, 0.18)",
    borderWidth: 1,
    padding: 10,
    titleColor: INK_2,
    bodyColor: INK,
    titleFont: { weight: "500" },
    bodyFont: { weight: "600" },
    boxPadding: 6,
  });
  Object.assign(d.plugins.legend.labels, { color: INK_2, usePointStyle: true, padding: 14 });
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) d.animation = false;
}

// Writes each bar's value at its end, or "n/a" where a test has no such texts.
const barValues = {
  id: "barValues",
  afterDatasetsDraw(chart) {
    const { ctx } = chart;
    ctx.save();
    ctx.font = `600 12px ${Chart.defaults.font.family}`;
    ctx.textBaseline = "middle";
    chart.data.datasets.forEach((dataset, i) => {
      const meta = chart.getDatasetMeta(i);
      if (meta.hidden) return;
      meta.data.forEach((bar, j) => {
        const value = dataset.data[j];
        ctx.fillStyle = value == null ? INK_3 : INK;
        const x = value == null ? chart.scales.x.getPixelForValue(0) : bar.x;
        ctx.fillText(value == null ? "n/a" : short(value), x + 6, bar.y);
      });
    });
    ctx.restore();
  },
};

// Horizontal bars: one row per label, one bar per detector.
function barChart(canvas, labels, { max, step }) {
  return new Chart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: DETECTORS.map((d) => ({
        label: NAMES[d],
        data: [],
        rows: [],
        backgroundColor: COLORS[d],
        hoverBackgroundColor: COLORS[d],
        hoverBorderColor: INK,
        hoverBorderWidth: 2,
        borderRadius: 4,
        barPercentage: 0.85,
        categoryPercentage: 0.75,
      })),
    },
    plugins: [barValues],
    options: {
      indexAxis: "y",
      layout: { padding: { right: 44 } },
      scales: {
        x: { min: 0, max, grid: { color: GRID }, border: { display: false }, ticks: { stepSize: step, callback: (v) => `${v}%` } },
        y: {
          grid: { display: false },
          border: { display: false },
          ticks: {
            color: INK,
            autoSkip: false,
            callback(value) {
              return wrapLabel(this.getLabelForValue(value));
            },
          },
        },
      },
      plugins: {
        legend: { position: "top", align: "start", labels: { pointStyle: "rect" } },
        tooltip: {
          callbacks: {
            label: (item) => item.dataset.rows[item.dataIndex] ?? `${item.dataset.label}: n/a`,
          },
        },
      },
    },
  });
}

// The largest rate at any step, rounded up to a round number with an even tick step, so the
// axis stays put while the slider moves and reads 0, 20, 40, 60 rather than 0, 50, 65.
const AXES = [[5, 1], [10, 2], [20, 5], [25, 5], [40, 10], [50, 10], [60, 20], [80, 20], [100, 25]];
function fixedAxis(values) {
  const top = Math.max(1, ...values.filter((v) => v != null));
  const [max, step] = AXES.find(([nice]) => nice >= top) ?? AXES.at(-1);
  return { max, step };
}

function resultsCharts(data) {
  const { tests, results } = data;
  const labels = tests.map((t) => t.label);
  const caught = barChart($("caught-chart"), labels, fixedAxis([100]));
  const humanRates = DETECTORS.flatMap((d) =>
    data.meta.steps.flatMap((s) => tests.map((t) => results[d][stepKey(s)][t.id])).map((r) =>
      r.human_total ? (100 * r.human_flagged) / r.human_total : null,
    ),
  );
  const flagged = barChart($("flagged-chart"), labels, fixedAxis(humanRates));

  onStep((step) => {
    DETECTORS.forEach((d, i) => {
      const rows = tests.map((t) => results[d][stepKey(step)][t.id]);
      caught.data.datasets[i].data = rows.map((r) => (100 * r.ai_caught) / r.ai_total);
      caught.data.datasets[i].rows = rows.map(
        (r) => `${NAMES[d]}: ${pct(r.ai_caught, r.ai_total)} (${thousands(r.ai_caught)} of ${thousands(r.ai_total)}; ${range(r.ai_low, r.ai_high)})`,
      );
      flagged.data.datasets[i].data = rows.map((r) => (r.human_total ? (100 * r.human_flagged) / r.human_total : null));
      flagged.data.datasets[i].rows = rows.map((r) =>
        r.human_total
          ? `${NAMES[d]}: ${pct(r.human_flagged, r.human_total)} (${thousands(r.human_flagged)} of ${thousands(r.human_total)}; ${range(r.human_low, r.human_high)})`
          : `${NAMES[d]}: n/a (no human texts in this test)`,
      );
    });
    caught.update();
    flagged.update();
  });
}

function essaysChart(data) {
  const groups = [
    ["toefl", "Non-native (TOEFL)"],
    ["us_8th_grade", "US 8th-grade"],
  ];
  const all = DETECTORS.flatMap((d) =>
    data.meta.steps.flatMap((s) => groups.map(([g]) => data.essays[d][stepKey(s)][g])).map((e) => (100 * e.flagged) / e.total),
  );
  const chart = barChart($("essays-chart"), groups.map(([, label]) => label), fixedAxis(all));
  onStep((step) => {
    DETECTORS.forEach((d, i) => {
      const rows = groups.map(([g]) => data.essays[d][stepKey(step)][g]);
      chart.data.datasets[i].data = rows.map((e) => (100 * e.flagged) / e.total);
      chart.data.datasets[i].rows = rows.map(
        (e) => `${NAMES[d]}: ${pct(e.flagged, e.total)} (${e.flagged} of ${e.total} essays; ${range(e.low, e.high)})`,
      );
    });
    chart.update();
  });
}

// A vertical line at the chosen strictness.
const stepMarker = {
  id: "stepMarker",
  beforeDatasetsDraw(chart, _args, options) {
    const { ctx, chartArea, scales } = chart;
    const x = scales.x.getPixelForValue(options.index);
    ctx.save();
    ctx.strokeStyle = MARKER;
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(x, chartArea.top);
    ctx.lineTo(x, chartArea.bottom);
    ctx.stroke();
    ctx.restore();
  },
};

function strictnessChart(data) {
  const { steps } = data.meta;
  let detector = "classic";
  const chart = new Chart($("strictness-chart"), {
    type: "line",
    data: {
      labels: steps.map(oneIn),
      datasets: data.tests.map((t, i) => ({
        label: t.label,
        data: [],
        borderColor: TEST_COLORS[i],
        backgroundColor: TEST_COLORS[i],
        borderWidth: 2,
        pointRadius: 4,
        pointHoverRadius: 6,
        pointStyle: "circle",
      })),
    },
    plugins: [stepMarker],
    options: {
      interaction: { mode: "index", intersect: false },
      scales: {
        x: {
          grid: { display: false },
          border: { color: GRID },
          title: { display: true, text: "human validation texts wrongly flagged", color: INK_3 },
          // On phones each step goes on two lines ("1 in" / "200") instead of tilting.
          ticks: { maxRotation: 0, autoSkip: false, callback: (_, i) => (isNarrow() ? ["1 in", String(Math.round(1 / steps[i]))] : oneIn(steps[i])) },
        },
        y: { min: 0, max: 100, grid: { color: GRID }, border: { display: false }, ticks: { callback: (v) => `${v}%` }, title: { display: true, text: "AI texts caught", color: INK_3 } },
      },
      plugins: {
        stepMarker: { index: 0 },
        legend: { position: "top", align: "start" },
        tooltip: {
          itemSort: (a, b) => b.parsed.y - a.parsed.y,
          callbacks: {
            title: (items) => `${NAMES[detector]}, ${items[0].label} human texts wrongly flagged`,
            label: (item) => `${item.parsed.y.toFixed(1)}%  ${item.dataset.label}`,
          },
        },
      },
    },
  });

  function draw() {
    data.tests.forEach((t, i) => {
      chart.data.datasets[i].data = steps.map((s) => {
        const r = data.results[detector][stepKey(s)][t.id];
        return (100 * r.ai_caught) / r.ai_total;
      });
    });
    chart.options.plugins.stepMarker.index = steps.indexOf(state.step);
    chart.update();
    for (const button of document.querySelectorAll("#strictness-detector .pill")) {
      button.setAttribute("aria-pressed", String(button.dataset.detector === detector));
    }
  }

  for (const button of document.querySelectorAll("#strictness-detector .pill")) {
    button.addEventListener("click", () => {
      detector = button.dataset.detector;
      draw();
    });
  }
  onStep(draw);
}

// ---------- The slider ----------

function setUpSlider(data) {
  const { steps, headline } = data.meta;
  const slider = $("strictness-slider");
  const output = $("strictness-output");
  slider.max = String(steps.length - 1);
  slider.value = String(Math.max(steps.indexOf(headline), 0));
  $("strictness-scale").replaceChildren(
    ...steps.map((s) => Object.assign(document.createElement("span"), { textContent: oneIn(s) })),
  );
  const show = () => {
    const step = steps[Number(slider.value)];
    output.textContent = oneIn(step);
    slider.setAttribute("aria-valuetext", `${oneIn(step)} human texts wrongly flagged`);
    setStep(step);
  };
  slider.addEventListener("input", show);
  return show;
}

// ---------- Text that depends on the data ----------

// The three findings at the top, at the starting strictness. Only numbers: no judgement here.
function fillFindings(data, fill) {
  const key = stepKey(data.meta.headline);
  const result = (d, test) => data.results[d][key][test];
  const caught = (r) => short((100 * r.ai_caught) / r.ai_total);
  const wrong = (r) => short((100 * r.human_flagged) / r.human_total);
  const [c, t] = DETECTORS.map((d) => result(d, "lab"));
  fill(
    '[data-finding="lab"]',
    `the classic detector caught ${caught(c)} of AI texts and the Transformer ${caught(t)}, wrongly flagging ${wrong(c)} and ${wrong(t)} of human texts.`,
  );
  const others = data.tests.filter((test) => test.id !== "lab");
  const spread = (d) => {
    const shares = others.map((test) => (100 * result(d, test.id).ai_caught) / result(d, test.id).ai_total);
    return `${short(Math.min(...shares))} to ${short(Math.max(...shares))}`;
  };
  fill(
    '[data-finding="outside"]',
    `across the other ${others.length} tests the classic detector caught ${spread("classic")} of AI texts and the Transformer ${spread("transformer")}.`,
  );
  const essays = DETECTORS.map((d) => data.essays[d][key]);
  const flagged = (e) => short((100 * e.flagged) / e.total);
  fill(
    '[data-finding="essays"]',
    `the classic detector wrongly flagged ${flagged(essays[0].toefl)} of non-native (TOEFL) essays and ${flagged(essays[0].us_8th_grade)} of US 8th-grade ones; the Transformer ${flagged(essays[1].toefl)} and ${flagged(essays[1].us_8th_grade)}.`,
  );
}

function fillText(data) {
  const { meta } = data;
  const fill = (selector, text) => document.querySelectorAll(selector).forEach((el) => (el.textContent = text));
  fill("[data-train-size]", thousands(meta.training.human + meta.training.ai));
  fill("[data-train-each]", thousands(meta.training.human));
  fill("[data-model-size]", `${Math.round(meta.transformer_bytes / 1e6)} MB`);
  fill("[data-min-words]", String(meta.min_words));
  fill("[data-headline]", oneIn(meta.headline));
  // The lowest of the Transformer's thresholds, rounded down: its scores bunch near 0 and 1.
  fill("[data-transformer-floor]", `${Math.floor(100 * Math.min(...Object.values(meta.thresholds.transformer)))}%`);
  const essays = data.essays.classic[stepKey(meta.headline)];
  fill("[data-essay-counts]", `${essays.toefl.total} and ${essays.us_8th_grade.total}`);
  const claude = data.results.classic[stepKey(meta.headline)].claude_2026;
  fill("[data-generated-count]", String(claude.ai_total));
  fillFindings(data, fill);
}

// ---------- If something fails to load, say so in each chart's place ----------

function showFallback() {
  for (const box of document.querySelectorAll(".chart-box")) {
    const message = document.createElement("p");
    message.className = "chart-fallback";
    const link = Object.assign(document.createElement("a"), { href: README, textContent: "The same results are in the README." });
    message.append("The interactive chart could not load. ", link);
    box.replaceChildren(message);
  }
  for (const part of document.querySelectorAll("#strictness .controls")) part.hidden = true;
}

async function loadJSON(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

async function main() {
  const [data, classicRaw] = await Promise.allSettled([loadJSON("data.json"), loadJSON("classic_model.json")]);
  if (classicRaw.status === "fulfilled") demo.classic = prepareModel(classicRaw.value);
  else console.error(classicRaw.reason);

  if (data.status === "rejected") {
    console.error(data.reason);
    setUpDemo(null);
    return showFallback();
  }
  state.data = data.value;
  fillText(state.data);
  setUpDemo(state.data);
  const show = setUpSlider(state.data);
  if (window.Chart) {
    setDefaults();
    resultsCharts(state.data);
    essaysChart(state.data);
    strictnessChart(state.data);
  } else {
    showFallback(); // the chart library did not load; the demo still works
    document.querySelector("#strictness .strict-control").hidden = false; // the slider still sets the verdicts
  }
  show();
}

main();
