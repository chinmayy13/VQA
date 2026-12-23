// Downloads the model in pieces and keeps them in the browser, so that it happens once.

const STORE = "eyewitness-model";
const AT_ONCE = 4;
const TRIES = 3;

const pause = (ms) => new Promise((resume) => setTimeout(resume, ms));
const openStore = () => caches.open(STORE).catch(() => null); // private windows may not have one

const allPieces = (parts) => parts.flatMap((part) => part.pieces);
export const size = (parts) => allPieces(parts).reduce((sum, piece) => sum + piece.size, 0);

export async function isSaved(parts, base) {
  const store = await openStore();
  if (!store) return false;
  const found = await Promise.all(allPieces(parts).map(({ file }) => store.match(base + file)));
  return found.every(Boolean);
}

/** Returns the bytes of each part. `report` is told how many bytes have arrived. */
export async function download(parts, base, report) {
  const store = await openStore();
  const wanted = new Set(allPieces(parts).map(({ file }) => base + file));
  for (const { url } of (await store?.keys()) ?? []) if (!wanted.has(url)) await store.delete(url); // another version

  let arrived = 0;
  async function read(url, target) {
    const saved = await store?.match(url);
    const reply = saved ?? (await fetch(url));
    if (!reply.ok) throw new Error(`${url} answered with error ${reply.status}`);
    let at = 0;
    try {
      const reader = reply.body.getReader();
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        target.set(value, at);
        at += value.length;
        report((arrived += value.length));
      }
      if (at !== target.length) throw new Error(`${url} is incomplete`);
    } catch (error) {
      arrived -= at;
      await store?.delete(url);
      throw error;
    }
    if (!saved) await store?.put(url, new Response(target)).catch(() => {}); // no room: download again next time
  }

  const files = {};
  const jobs = [];
  for (const part of parts) {
    files[part.name] = new Uint8Array(part.pieces.reduce((sum, piece) => sum + piece.size, 0));
    let start = 0;
    for (const piece of part.pieces) {
      jobs.push([base + piece.file, files[part.name].subarray(start, start + piece.size)]);
      start += piece.size;
    }
  }
  await Promise.all(
    Array.from({ length: AT_ONCE }, async () => {
      for (let job = jobs.shift(); job; job = jobs.shift())
        for (let attempt = 1; ; attempt++)
          try {
            await read(...job);
            break;
          } catch (error) {
            if (attempt === TRIES) throw error;
            await pause(1000 * attempt);
          }
    }),
  );
  return files;
}
