export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function send(path, options) {
  let reply;
  try {
    reply = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError("The server is not answering. Try again in a moment.", 0);
  }
  if (reply.ok) return reply;
  const detail = await reply.json().then((body) => body.detail, () => null);
  throw new ApiError(
    typeof detail === "string" ? detail : `The server answered with error ${reply.status}.`,
    reply.status,
  );
}

const json = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const status = () => send("api/status").then((r) => r.json());

export const upload = (blob) =>
  send("api/photos", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: blob,
  }).then((r) => r.json());

/** The server fetches the photo. The page keeps a copy, in case the server forgets it. */
export async function openLink(url) {
  const saved = await send("api/photos/from-url", json({ url })).then((r) => r.json());
  return { ...saved, blob: await photoFile({ id: saved.photo }) };
}

/** The photo as the server has it: a JPEG, whatever the original was. */
export const photoFile = (photo) =>
  send(`api/photos/${photo.id}`).then(
    (r) => r.blob(),
    (error) => photo.blob ?? Promise.reject(error),
  );

/** Read a reply line by line, handing over each JSON object as soon as it arrives. */
async function* lines(path, body, signal) {
  const reply = await send(path, { ...json(body), signal });
  const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const parts = (rest + value).split("\n");
    rest = parts.pop();
    for (const part of parts) {
      const event = JSON.parse(part);
      if (event.type === "error") throw new ApiError(event.message, 500);
      yield event;
    }
  }
}

async function modelLoaded(signal) {
  for (;;) {
    signal?.throwIfAborted();
    const now = await status();
    if (now.ready || now.error) return;
    await new Promise((resume) => setTimeout(resume, 1500));
  }
}

/**
 * The server forgets photos after an hour or a restart, and loads the model again after a
 * restart. Send the photo again or wait for the model, then repeat the request, so that the
 * visitor never notices. Each is tried once.
 */
export async function* request(action, photo, body = {}, signal) {
  const repairs = {
    404: async () => (photo.id = (await upload(photo.blob)).photo),
    503: () => modelLoaded(signal),
  };
  for (;;) {
    try {
      return yield* lines(`api/${action}`, { ...body, photo: photo.id }, signal);
    } catch (error) {
      const repair = repairs[error.status];
      if (!repair) throw error;
      delete repairs[error.status];
      await repair();
    }
  }
}
