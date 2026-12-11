// The three findings at the top of the page, worded from data.json at the starting strictness.
// Only numbers, no judgement. Kept apart from app.js so Node can test them without a browser.

export const short = (x) => `${x.toFixed(x < 10 ? 1 : 0)}%`; // as on the bars: 3.5%, 87%
export const stepKey = (step) => String(step); // data.json keys: "0.005", "0.01", ... (same as Python's str)

export function findings(data) {
  const key = stepKey(data.meta.headline);
  const result = (detector, test) => data.results[detector][key][test];
  const caught = (r) => short((100 * r.ai_caught) / r.ai_total);
  const wrong = (r) => short((100 * r.human_flagged) / r.human_total);
  const [c, t] = ["classic", "transformer"].map((d) => result(d, "lab"));

  // Outside the lab: the range of AI texts caught, and the worst share of human texts flagged
  // (only some tests have human texts), so a high catch rate is never read without its cost.
  const others = data.tests.filter((test) => test.id !== "lab");
  const spread = (d) => {
    const shares = others.map((test) => (100 * result(d, test.id).ai_caught) / result(d, test.id).ai_total);
    return `${short(Math.min(...shares))} to ${short(Math.max(...shares))}`;
  };
  const worst = (d) => {
    const rows = others.map((test) => result(d, test.id)).filter((r) => r.human_total);
    return short(Math.max(...rows.map((r) => (100 * r.human_flagged) / r.human_total)));
  };

  const [ec, et] = ["classic", "transformer"].map((d) => data.essays[d][key]);
  const flagged = (e) => short((100 * e.flagged) / e.total);
  return {
    lab: `the classic detector caught ${caught(c)} of AI texts and the Transformer ${caught(t)}, wrongly flagging ${wrong(c)} and ${wrong(t)} of human texts.`,
    outside: `across the other ${others.length} tests the classic detector caught ${spread("classic")} of AI texts and the Transformer ${spread("transformer")}, while wrongly flagging up to ${worst("classic")} and ${worst("transformer")} of human texts.`,
    essays: `the classic detector wrongly flagged ${flagged(ec.toefl)} of non-native (TOEFL) essays and ${flagged(ec.us_8th_grade)} of US 8th-grade ones; the Transformer ${flagged(et.toefl)} and ${flagged(et.us_8th_grade)}.`,
  };
}
