// Replaces ../api.js on the site that runs without a server. It has the same functions, but
// the model runs in the visitor's browser. tools/build_site.py puts it in place.

import { hasGraphicsCard } from "./local/device.js";

export class ApiError extends Error {}

const LARGEST = 20 * 1024 * 1024;
const worker = new Worker(new URL("./local/worker.js", import.meta.url), { type: "module" });
const waiting = new Map();
let now = { ready: false };
let count = 0;

worker.onmessage = ({ data }) => {
  if (data.status) now = data.status;
  else waiting.get(data.id)?.(data);
};
worker.onerror = () => {
  now = { error: true, note: "This browser cannot run the model. Try a recent Chrome, Edge, Firefox or Safari." };
};

/** Give the worker a job and hand over each event as it arrives. */
async function* run(action, input, signal) {
  const id = ++count;
  const inbox = [];
  let wake = () => {};
  const put = (message) => (inbox.push(message), wake());
  const stop = () => put({ error: "Stopped", stopped: true });
  waiting.set(id, put);
  let finished = false;
  signal?.addEventListener("abort", stop);
  worker.postMessage({ id, action, ...input });
  try {
    for (;;) {
      while (!inbox.length) await new Promise((resume) => (wake = resume));
      const message = inbox.shift();
      finished = Boolean(message.done || (message.error && !message.stopped));
      if (message.done) return;
      if (message.stopped) throw new DOMException(message.error, "AbortError");
      if (message.error) throw new ApiError(message.error);
      yield message.event;
    }
  } finally {
    if (!finished) worker.postMessage({ id, action: "stop" });
    waiting.delete(id);
    signal?.removeEventListener("abort", stop);
  }
}

export const status = async () => now;

export async function upload(blob) {
  if (blob.size > LARGEST) throw new ApiError(`The photo is larger than ${LARGEST / 2 ** 20} MB.`);
  const photo = crypto.randomUUID();
  for await (const { width, height } of run("open", { photo, blob })) return { photo, width, height };
}

export async function openLink(url) {
  let blob;
  try {
    const reply = await fetch(url);
    if (!reply.ok) throw new Error();
    blob = await reply.blob();
  } catch {
    throw new ApiError("That website does not share its pictures with other sites. Save the photo and choose the file.");
  }
  return { ...(await upload(blob)), blob };
}

export const photoFile = async (photo) => photo.blob;

export const request = (action, photo, body = {}, signal) =>
  run(action, { photo: photo.id, blob: photo.blob, ...body }, signal);

/*
 * Without a graphics card, the processor needs several threads to be quick, and browsers only
 * allow those on isolated pages. GitHub Pages cannot send the headers for that, so a small
 * service worker adds them. It takes effect after one reload, before anything was opened.
 */
async function isolate() {
  if (crossOriginIsolated || !navigator.serviceWorker || sessionStorage.isolated) return;
  if (await hasGraphicsCard()) return;
  sessionStorage.isolated = "yes";
  await navigator.serviceWorker.register("isolate.js");
  await navigator.serviceWorker.ready;
  if (!count) location.reload();
}
isolate().catch(() => {});
