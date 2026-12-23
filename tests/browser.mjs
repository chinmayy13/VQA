// Runs the browser version's code for test_browser.py: JSON in, JSON out.
import { readFileSync } from "node:fs";

import { resize } from "../web/js/local/pixels.js";
import { cleanQuestion, normalize, paraphrase } from "../web/js/local/text.js";
import { Tokenizer } from "../web/js/local/tokenizer.js";
import { covers, judge, summary } from "../web/js/local/vqa.js";

const input = JSON.parse(readFileSync(0, "utf8"));
const tokenizer = new Tokenizer(input.vocabulary);
const picture = { ...input.picture, data: Uint8ClampedArray.from(input.picture.data) };

process.stdout.write(
  JSON.stringify({
    normalized: input.answers.map(normalize),
    cleaned: input.questions.map(cleanQuestion),
    reworded: input.questions.map(paraphrase),
    pieces: input.texts.map((text) => tokenizer.encode(text)),
    joined: input.texts.map((text) => tokenizer.decode(tokenizer.encode(text))),
    resized: Array.from(resize(picture, input.side)),
    covers: input.sizes.map(([width, height]) => covers(width, height)),
    verdicts: input.checks.map(({ answer, blind, probability, rephrased }) => judge(answer, blind, probability, rephrased)),
    summaries: input.drops.map(summary),
  }),
);
