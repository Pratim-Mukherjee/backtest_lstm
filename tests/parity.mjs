// Compares browser features with Python features on the same prices. Run by test_parity.py.
import { readFileSync } from "node:fs";
import { parseCSV, stockFeatures } from "../static/core.js";
const [csv, expected] = process.argv.slice(2);
const got = stockFeatures(parseCSV(readFileSync(csv, "utf8")));
let compared = 0, bad = [];
for (const [i, row] of Object.entries(JSON.parse(readFileSync(expected, "utf8")))) {
  for (const [k, v] of Object.entries(row)) {
    if (v === null) continue;
    compared++;
    if (!(Math.abs(got[i][k] - v) < 1e-7)) bad.push(`${i} ${k}: js ${got[i][k]} py ${v}`);
  }
}
console.log(`compared ${compared}, mismatches ${bad.length}`, bad.slice(0, 5));
process.exit(bad.length || !compared ? 1 : 0);
