// Asking, checking and finding the evidence: vqa/engine.py and vqa/report.py in JavaScript.
// The numbers are explained there.
import { cover, plain } from "./pixels.js";
import { cleanQuestion, normalize, paraphrase } from "./text.js";

const GRAY = [123, 117, 104];
const MIN_LIFT = 0.15;
const MIN_CONFIDENCE = 0.35;
const MIN_DROP = 0.1;
const REACH = 1; // squares covered on each side of the middle one
const GRID = 7;
const CANDIDATES = 5;

export class VQA {
  /** `model` has encode(images), propose(picture, question, count) and score(picture, question, answers). */
  constructor(model) {
    this.model = model;
    this.blank = plain(GRAY);
    this.seen = new Map();
  }

  /** Encode a photo, or reuse the result if it was seen recently. */
  async look(image) {
    let picture = this.seen.get(image);
    if (!picture) {
      picture = (await this.model.encode([image]))[0];
      this.seen.set(image, picture);
      for (const old of this.seen.keys()) {
        if (this.seen.size <= 4) break;
        if (old !== this.blank) this.seen.delete(old);
      }
    }
    return picture;
  }

  async ask(image, question) {
    return this.answer(await this.look(image), cleanQuestion(question));
  }

  async answer(picture, question) {
    const texts = await this.model.propose(picture, question, CANDIDATES);
    if (!texts.length) return toAnswer(question, [{ text: "(no answer)", probability: 0, variants: [] }]);
    const scores = await this.model.score(picture, question, texts);
    const merged = new Map();
    const ranked = texts.map((text, i) => [text, scores[i]]).sort((a, b) => b[1] - a[1]);
    for (const [text, probability] of ranked) {
      const key = normalize(text);
      if (!merged.has(key)) merged.set(key, { text, probability: 0, variants: [] });
      merged.get(key).probability += probability;
      merged.get(key).variants.push(text);
    }
    return toAnswer(question, [...merged.values()].sort((a, b) => b.probability - a.probability));
  }

  /** Probability of the top answer, in any of its spellings. */
  async probability(picture, answer) {
    const { variants } = answer.candidates[0];
    if (!variants.length) return 0;
    return (await this.model.score(picture, answer.question, variants)).reduce((a, b) => a + b, 0);
  }

  /** Ask the same thing on a gray picture and in two other wordings. */
  async check(image, answer) {
    const blank = await this.look(this.blank);
    const blind = await this.answer(blank, answer.question);
    const picture = await this.look(image);
    const rephrased = [];
    for (const question of paraphrase(answer.question)) {
      const reply = (await this.answer(picture, question)).answer;
      rephrased.push({ question, answer: reply, agrees: normalize(reply) === normalize(answer.answer) });
    }
    return judge(answer, blind.answer, await this.probability(blank, answer), rephrased);
  }

  async *asking(image, question) {
    const answer = await this.ask(image, question);
    yield { type: "answer", ...answer };
    yield { type: "check", ...(await this.check(image, answer)) };
  }

  /** Cover one area after another and see how far that lowers the answer. */
  async *evidence(image, question) {
    const answer = await this.ask(image, question);
    const boxes = covers(image.width, image.height);
    const drops = [];
    const step = this.model.batch;
    for (let i = 0; i < boxes.length; i += step) {
      const covered = boxes.slice(i, i + step).map((box) => cover(image, GRAY, box));
      const found = [];
      for (const picture of await this.model.encode(covered))
        found.push(answer.confidence - (await this.probability(picture, answer)));
      drops.push(...found);
      yield { type: "step", drops: found };
    }
    yield { type: "done", answer: answer.answer, ...summary(drops) };
  }

  /** The basic questions. A guess must not steer the ones that follow it. */
  async *examine(image) {
    const ask = async function* (topic, question) {
      const answer = await this.ask(image, question);
      const check = await this.check(image, answer);
      yield { type: "finding", topic, answer, check };
      return check.verdict === "guess" ? "" : normalize(answer.answer);
    }.bind(this);

    const subject = yield* ask("Subject", "what is the main object in the picture?");
    if (subject && subject !== "yes" && subject !== "no") {
      yield* ask("Subject", `what color is the ${subject}?`);
      yield* ask("Subject", `where is the ${subject}?`);
    }
    if ((yield* ask("Living things", "are there any people?")) === "yes") {
      yield* ask("Living things", "how many people are there?");
      yield* ask("Living things", "what are the people doing?");
    }
    if ((yield* ask("Living things", "is there an animal?")) === "yes")
      yield* ask("Living things", "what animal is it?");
    const place = yield* ask("Place", "is this indoors or outdoors?");
    if (place.includes("outdoor") || place === "outside") {
      yield* ask("Place", "is it day or night?");
      yield* ask("Place", "how is the weather?");
    } else if (place.includes("indoor") || place === "inside") {
      yield* ask("Place", "what room is this?");
    }
  }
}

const toAnswer = (question, candidates) => ({
  answer: candidates[0].text,
  confidence: candidates[0].probability,
  question,
  candidates,
});

export function judge(answer, blind, blindProbability, rephrased) {
  const lift = answer.confidence - blindProbability;
  const changed = rephrased.filter((r) => !r.agrees).map((r) => r.answer);
  let verdict = lift < MIN_LIFT ? "guess" : "grounded";
  const sameBlind = normalize(blind) === normalize(answer.answer);
  if (!(sameBlind && lift < MIN_LIFT) && (answer.confidence < MIN_CONFIDENCE || changed.length)) verdict = "shaky";
  return { verdict, blind_answer: blind, blind_probability: blindProbability, lift, rephrased };
}

/** Python rounds halves to the even number, which decides where a cover ends. */
function round(x) {
  const down = Math.floor(x);
  return x - down === 0.5 ? down + (down % 2) : Math.round(x);
}

/** The area around each grid square, row by row: left, top, right, bottom. */
export function covers(width, height) {
  const w = width / GRID;
  const h = height / GRID;
  return Array.from({ length: GRID * GRID }, (_, i) => {
    const row = Math.floor(i / GRID);
    const column = i % GRID;
    return [
      round(Math.max(column - REACH, 0) * w),
      round(Math.max(row - REACH, 0) * h),
      round(Math.min(column + REACH + 1, GRID) * w),
      round(Math.min(row + REACH + 1, GRID) * h),
    ];
  });
}

/** Where the answer came from. Every square gets the average of the covers that hid it. */
export function summary(drops) {
  const most = Math.max(...drops);
  const localized = most >= MIN_DROP;
  let focus = drops.map(() => 0);
  if (localized) {
    const shared = drops.map((_, i) => {
      const near = drops.filter(
        (_, k) =>
          Math.abs(Math.floor(k / GRID) - Math.floor(i / GRID)) <= REACH && Math.abs((k % GRID) - (i % GRID)) <= REACH,
      );
      return near.reduce((a, b) => a + b, 0) / near.length;
    });
    const top = Math.max(...shared, 1e-6);
    focus = shared.map((x) => Math.min(1, Math.max(0, x / top)));
  }
  const peak = focus.indexOf(Math.max(...focus));
  return {
    localized,
    max_drop: most,
    focus: focus.map((x) => Math.round(x * 1000) / 1000),
    peak: [((peak % GRID) + 0.5) / GRID, (Math.floor(peak / GRID) + 0.5) / GRID],
  };
}
