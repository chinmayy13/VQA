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
    throw new ApiError("The server is not answering. Is app.py still running?", 0);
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

export const status = () => send("/api/status").then((r) => r.json());

export const upload = (blob) =>
  send("/api/photos", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: blob,
  }).then((r) => r.json());

export const openLink = (url) => send("/api/photos/from-url", json({ url })).then((r) => r.json());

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

/**
 * The server forgets photos after an hour or a restart. When that happens, send the photo
 * again and repeat the request, so that the visitor never notices.
 */
export async function* request(action, photo, body = {}, signal) {
  try {
    yield* lines(`/api/${action}`, { ...body, photo: photo.id }, signal);
  } catch (error) {
    if (error.status !== 404) throw error;
    photo.id = (await upload(photo.blob)).photo;
    yield* lines(`/api/${action}`, { ...body, photo: photo.id }, signal);
  }
}
