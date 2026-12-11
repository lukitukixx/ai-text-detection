// Run docs/findings.js from the command line, so tests/test_page.py can check the page's findings.
//
//   node tests/js/findings.mjs <data.json>   -> JSON of {lab, outside, essays}

import { readFileSync } from "node:fs";
import { findings } from "../../docs/findings.js";

console.log(JSON.stringify(findings(JSON.parse(readFileSync(process.argv[2], "utf8")))));
