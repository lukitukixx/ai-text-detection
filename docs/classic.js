// The classic detector, running in the visitor's browser.
//
// This is a line-by-line copy of what scikit-learn does in detector/classic.py:
// split the text into words and word pairs, count them, turn the counts into TF-IDF
// numbers, then add up one weight per term (logistic regression). A test runs this file
// in Node and checks it gives the same probability as Python to within 0.0001.

export const MIN_WORDS = 50; // below this, the page says a text is too short to judge

export function wordCount(text) {
  const words = text.trim().match(/\S+/g);
  return words ? words.length : 0;
}

// Words are runs of two or more ASCII letters, digits or underscores: the same rule as
// Python's (?a)\b\w\w+\b. No "u" flag, so \w and \b stay ASCII here too.
export function tokenize(text) {
  return text.toLowerCase().match(/\b\w\w+\b/g) ?? [];
}

function ngrams(tokens, [smallest, largest]) {
  const out = [];
  for (let n = smallest; n <= largest; n++) {
    for (let i = 0; i + n <= tokens.length; i++) out.push(tokens.slice(i, i + n).join(" "));
  }
  return out;
}

// Turn the exported JSON (docs/classic_model.json) into a quick lookup, once.
export function prepareModel(raw) {
  return {
    index: new Map(raw.terms.map((term, i) => [term, i])),
    terms: raw.terms,
    idf: Float64Array.from(raw.idf),
    coef: Float64Array.from(raw.coef),
    intercept: raw.intercept,
    sublinear: raw.sublinear_tf,
    ngramRange: raw.ngram_range,
  };
}

// Score one text: the probability that an AI wrote it, and the terms that moved it most
// (weight > 0 pushes towards AI, < 0 towards human), largest first.
export function scoreText(model, text, topK = 8) {
  const counts = new Map();
  for (const gram of ngrams(tokenize(text), model.ngramRange)) {
    const i = model.index.get(gram);
    if (i !== undefined) counts.set(i, (counts.get(i) ?? 0) + 1);
  }

  const values = new Map();
  let sumSquares = 0;
  for (const [i, count] of counts) {
    const tf = model.sublinear ? 1 + Math.log(count) : count;
    const value = tf * model.idf[i];
    values.set(i, value);
    sumSquares += value * value;
  }
  const norm = Math.sqrt(sumSquares) || 1;

  let decision = model.intercept;
  const terms = [];
  for (const [i, value] of values) {
    const weight = (value / norm) * model.coef[i];
    decision += weight;
    terms.push({ term: model.terms[i], weight, index: i });
  }
  // Largest effect first; ties keep the vocabulary order, as Python's stable sort does.
  terms.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight) || a.index - b.index);

  return {
    probability: 1 / (1 + Math.exp(-decision)),
    terms: terms.slice(0, topK).map(({ term, weight }) => ({ term, weight })),
  };
}
