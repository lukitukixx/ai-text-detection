// Run docs/classic.js from the command line, so tests/test_classic.py can compare it with Python.
//
//   node tests/js/score_fixtures.mjs score <model.json> <fixtures.json>   -> JSON list of {probability, terms}
//   node tests/js/score_fixtures.mjs words "<some text>"                   -> {"count": n, "minimum": MIN_WORDS}

import { readFileSync } from "node:fs";
import { MIN_WORDS, prepareModel, scoreText, wordCount } from "../../docs/classic.js";

const [mode, ...args] = process.argv.slice(2);

if (mode === "score") {
  const model = prepareModel(JSON.parse(readFileSync(args[0], "utf8")));
  const texts = JSON.parse(readFileSync(args[1], "utf8"));
  console.log(JSON.stringify(texts.map((text) => scoreText(model, text))));
} else if (mode === "words") {
  console.log(JSON.stringify({ count: wordCount(args[0]), minimum: MIN_WORDS }));
} else {
  console.error(`unknown mode: ${mode}`);
  process.exit(2);
}
