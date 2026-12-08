"use strict";

// Use the existing webpage's training and prediction engine for the paired experiment.
const fs = require("node:fs");
const path = require("node:path");

const directory = process.argv[2];
const TeaAge = require(path.join(directory, "source", "engine.js"));
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const models = input.models || {};
for (const [grade, references] of Object.entries(input.references || {})) {
  models[grade] = TeaAge.train(grade, references);
}
for (const model of Object.values(models)) TeaAge.validate(model);

let historical;
if (input.historical) {
  const html = fs.readFileSync(path.join(directory, "index.html"), "utf8");
  const match = html.match(/<script>const PRESETS = (.+?); const TUNED_PRESETS = (.+?); const AUTO_RULE = (.+?);<\/script>/);
  if (!match) throw Error("Cannot find the historical presets in index.html.");
  const [original, tuned, rule] = match.slice(1).map(value => JSON.parse(value));
  historical = { original, tuned, rule };
}

const predictions = input.queries.map(({ sample_id, grade, feature }) => {
  const result = { sample_id };
  if (models[grade]) result.route_a = TeaAge.rank(models[grade], feature);
  if (historical) {
    const { original, tuned, rule } = historical;
    result.historical_web = TeaAge.combine(original[grade], tuned[grade], feature, rule.weights);
  }
  return result;
});
process.stdout.write(JSON.stringify({ models, predictions }));
