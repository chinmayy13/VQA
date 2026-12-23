// The model itself, run by ONNX Runtime on the visitor's graphics card or processor.
import { SIDE, plain, toInput } from "./pixels.js";
import { Tokenizer } from "./tokenizer.js";

const BEGIN = 30522; // answers start with this piece
const END = 102;
const LONGEST_QUESTION = 64; // word pieces
const LONGEST_ANSWER = 12;
const PARTS = ["vision", "encoder", "decoder"];
const [PATCHES, CHANNELS] = [577, 768];

const integers = (rows, ort) =>
  new ort.Tensor("int64", BigInt64Array.from(rows.flat(), BigInt), [rows.length, rows[0].length]);
const ones = (rows) => rows.map((row) => row.map(() => 1));

/** Turn the scores in one row into log-probabilities. */
function logSoftmax(scores) {
  let top = -Infinity;
  for (const x of scores) if (x > top) top = x;
  let sum = 0;
  for (const x of scores) sum += Math.exp(x - top);
  const shift = top + Math.log(sum);
  return scores.map((x) => x - shift);
}

function largest(row, count) {
  const best = [];
  row.forEach((score, piece) => {
    if (best.length === count && score <= best.at(-1).score) return;
    const at = best.findIndex((b) => score > b.score);
    best.splice(at < 0 ? best.length : at, 0, { score, piece });
    if (best.length > count) best.pop();
  });
  return best;
}

export class Blip {
  /** Uses the graphics card if it gives the right numbers, and the processor otherwise. */
  static async load({ device, vocabulary, gray }, files, base) {
    const tokenizer = new Tokenizer(vocabulary);
    if (device === "card")
      try {
        const blip = new Blip(await sessions("webgpu", files, base), tokenizer);
        if (await blip.agrees(gray)) return blip;
        console.warn("The graphics card gives wrong numbers, so the processor is used.");
      } catch (error) {
        console.warn("The graphics card cannot run the model, so the processor is used.", error);
      }
    return new Blip(await sessions("wasm", files, base), tokenizer);
  }

  constructor({ ort, device, vision, encoder, decoder }, tokenizer) {
    Object.assign(this, { ort, device, vision, encoder, decoder, tokenizer });
    this.batch = device === "webgpu" ? 7 : 1; // covered photos per step
    this.turn = Promise.resolve();
  }

  /** Requests take turns, because a session can only do one thing at a time. */
  async run(session, input) {
    const mine = this.turn.then(() => session.run(input));
    this.turn = mine.catch(() => {});
    const output = Object.values(await mine)[0];
    const data = await output.getData();
    output.dispose();
    return data;
  }

  /** Compare with numbers from the original model for a gray picture. */
  async agrees(expected) {
    const [picture] = await this.encode([plain([123, 117, 104])]);
    return expected.every((x, i) => Math.abs(picture[i * CHANNELS] - x) < 0.2);
  }

  async encode(images) {
    const input = new this.ort.Tensor("float32", toInput(images), [images.length, 3, SIDE, SIDE]);
    const data = await this.run(this.vision, { pixels: input });
    return images.map((_, i) => data.slice(i * PATCHES * CHANNELS, (i + 1) * PATCHES * CHANNELS));
  }

  /** What the model makes of the question while looking at the picture. */
  async read(picture, question) {
    if (this.last?.picture === picture && this.last.question === question) return this.last.states;
    const pieces = this.tokenizer.encode(question);
    if (pieces.length > LONGEST_QUESTION) pieces.splice(LONGEST_QUESTION - 1, Infinity, END);
    const states = await this.run(this.encoder, {
      ids: integers([pieces], this.ort),
      mask: integers(ones([pieces]), this.ort),
      image: new this.ort.Tensor("float32", picture, [1, PATCHES, CHANNELS]),
    });
    this.last = { picture, question, states };
    return states;
  }

  /** For each started answer, the log-probabilities of every next piece, at every position. */
  async next(states, rows) {
    const repeated = new Float32Array(states.length * rows.length);
    rows.forEach((_, i) => repeated.set(states, i * states.length));
    const data = await this.run(this.decoder, {
      ids: integers(rows, this.ort),
      mask: integers(ones(rows), this.ort),
      states: new this.ort.Tensor("float32", repeated, [rows.length, states.length / CHANNELS, CHANNELS]),
    });
    const [length, size] = [rows[0].length, data.length / rows.length / rows[0].length];
    return (row, position) => logSoftmax(data.subarray((row * length + position) * size, (row * length + position + 1) * size));
  }

  /** Beam search: keep the most likely beginnings and extend them piece by piece. */
  async propose(picture, question, count) {
    const states = await this.read(picture, question);
    let open = [{ pieces: [BEGIN], score: 0 }];
    let done = [];
    const average = ({ pieces, score }) => score / pieces.length;
    for (let length = 1; length <= LONGEST_ANSWER && open.length; length++) {
      const next = await this.next(states, open.map((beam) => beam.pieces));
      const options = open
        .flatMap((beam, i) =>
          largest(next(i, length - 1), 2 * count).map(({ score, piece }) => ({ beam, piece, score: beam.score + score })),
        )
        .sort((a, b) => b.score - a.score)
        .slice(0, 2 * count);
      open = [];
      for (const { beam, piece, score } of options)
        if (piece === END) done.push({ pieces: beam.pieces, score });
        else if (open.length < count) open.push({ pieces: [...beam.pieces, piece], score });
      done = done.sort((a, b) => average(b) - average(a)).slice(0, count);
      if (done.length === count && average(open[0]) <= average(done.at(-1))) break;
    }
    if (done.length < count) done.push(...open);
    const texts = done
      .sort((a, b) => average(b) - average(a))
      .slice(0, count)
      .map(({ pieces }) => this.tokenizer.decode(pieces.slice(1)));
    return [...new Set(texts.filter(Boolean))];
  }

  /** Probability that the model gives exactly each of these answers. */
  async score(picture, question, answers) {
    const states = await this.read(picture, question);
    const rows = answers.map((answer) => [BEGIN, ...this.tokenizer.encode(answer).slice(1)]);
    const longest = Math.max(...rows.map((row) => row.length));
    // What follows the end of an answer does not change what comes before it.
    const next = await this.next(states, rows.map((row) => [...row, ...Array(longest - row.length).fill(0)]));
    return rows.map((row, i) =>
      Math.exp(row.slice(1).reduce((sum, piece, position) => sum + next(i, position)[piece], 0)),
    );
  }
}

async function sessions(device, files, base) {
  const ort = await import(`${base}runtime/ort.${device}.min.mjs`);
  ort.env.wasm.wasmPaths = `${base}runtime/`;
  // More threads need a page that is isolated from others. See isolate.js.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 4, 8) : 1;
  const result = { ort, device };
  for (const part of PARTS)
    result[part] = await ort.InferenceSession.create(files[part], { executionProviders: [device] });
  return result;
}
