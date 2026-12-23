// Runs the model away from the page, so that the page keeps responding.
import { Blip } from "./blip.js";
import { hasGraphicsCard } from "./device.js";
import { download, isSaved, size } from "./download.js";
import { decode } from "./pixels.js";
import { VQA } from "./vqa.js";

const base = new URL("../../", import.meta.url).href;
const megabytes = (bytes) => Math.round(bytes / 1e6);
const show = (status) => postMessage({ status: { ready: false, ...status } });

/** The version of the model that suits this device: {device, parts, gray}. */
async function choose() {
  const reply = await fetch(`${base}model/manifest.json`);
  if (!reply.ok) throw new Error(`The list of model files answered with error ${reply.status}.`);
  const { versions, gray } = await reply.json();
  const device = (await hasGraphicsCard()) ? "card" : "processor";
  return { device, parts: versions[device], gray };
}
let choice = choose();

choice
  .then(async ({ parts }) => {
    const saved = await isSaved(parts, base);
    if (!loading)
      show({
        note: saved
          ? "Your photo stays on this device."
          : `The first photo you open downloads the model (${megabytes(size(parts))} MB). Your photo stays on this device.`,
      });
  })
  .catch(() => {});

let loading;
function load() {
  loading ??= start().catch((error) => {
    loading = null; // the next photo tries again
    choice = choose();
    choice.catch(() => {});
    show({ error: true, note: "The model could not be loaded. Check the connection and open the photo again." });
    throw error;
  });
  return loading;
}

async function start() {
  const { device, parts, gray } = await choice;
  const total = size(parts);
  let shown = -1;
  const files = await download(parts, base, (bytes) => {
    const percent = Math.floor((bytes / total) * 100);
    if (percent === shown) return;
    shown = percent;
    const text = `Loading the model: ${megabytes(bytes)} of ${megabytes(total)} MB`;
    show({ note: text, progress: text });
  });
  show({ note: "Starting the model", progress: "Starting the model" });
  const vocabulary = (await (await fetch(`${base}model/vocabulary.txt`)).text()).split("\n");
  const model = await Blip.load({ device, vocabulary, gray }, files, base);
  postMessage({ status: { ready: true, device: model.device } });
  return new VQA(model);
}

const photos = new Map();
async function photo(id, blob) {
  if (!photos.has(id)) photos.set(id, await decode(blob));
  const image = photos.get(id);
  for (const old of photos.keys()) {
    if (photos.size <= 4) break;
    if (old !== id) photos.delete(old);
  }
  return image;
}

const stopped = new Set();

const actions = {
  async *open({ photo: id, blob }) {
    const { width, height } = await photo(id, blob);
    load().catch((error) => console.error(error));
    yield { width, height };
  },
  async *ask({ photo: id, blob, question }) {
    const vqa = await load();
    yield* vqa.asking(await photo(id, blob), question);
  },
  async *evidence({ photo: id, blob, question }) {
    const vqa = await load();
    yield* vqa.evidence(await photo(id, blob), question);
  },
  async *examine({ photo: id, blob }) {
    const vqa = await load();
    yield* vqa.examine(await photo(id, blob));
  },
};

onmessage = async ({ data }) => {
  const { id, action, ...input } = data;
  if (action === "stop") return stopped.add(id);
  try {
    for await (const event of actions[action](input)) {
      if (stopped.has(id)) break;
      postMessage({ id, event });
    }
    postMessage({ id, done: true });
  } catch (error) {
    console.error(error);
    postMessage({ id, error: error.message });
  }
  stopped.delete(id);
};
