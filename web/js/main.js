import { openLink, request, status, upload } from "./api.js";
import { $, el } from "./dom.js";
import { Entry, label } from "./entry.js";
import { save } from "./report.js";
import { Frame } from "./stage.js";

const SAMPLES = [
  { file: "coffee.png", ask: "Is there a spoon?", more: ["What is in the cup?", "What color is the saucer?", "Is there a dog?"] },
  { file: "cat.png", ask: "What color are the eyes?", more: ["What animal is this?", "How many eyes can you see?", "Is the cat asleep?"] },
  { file: "rocket.jpg", ask: "What is in the middle?", more: ["Is it day or night?", "Are there any people?", "How many towers are there?"] },
];
const IDEAS = ["What is in the photo?", "How many people are there?", "Is it day or night?"];

const ui = Object.fromEntries(
  ["status", "file", "slots", "replace", "second", "examine", "save", "samples", "link", "url",
    "thread", "composer", "question", "ideas", "toast", "spoken"].map((id) => [id, $(`#${id}`)]),
);

let photos = []; // each has {id, blob, src, width, height, frame}
let entries = [];
let addingSecond = false;
let scan = null; // the running or shown evidence: {reply, abort}
let examining = null; // AbortController while questions are asked automatically
// Goes up with every new photo, so that late replies about the old one are ignored.
let session = 0;

/* Model status */

let markReady;
const ready = new Promise((resolve) => (markReady = resolve));

async function watchStatus() {
  try {
    const now = await status();
    if (now.error) {
      ui.status.textContent = "The model could not be loaded. See the terminal for details.";
      return;
    }
    if (now.ready) {
      ui.status.textContent = now.tuned ? "Fine-tuned model ready" : "Model ready";
      delete ui.status.dataset.busy;
      return markReady();
    }
    ui.status.textContent = "Loading the model. The first time, it downloads 1.5 GB.";
  } catch {
    ui.status.textContent = "Waiting for the server";
  }
  ui.status.dataset.busy = "";
  setTimeout(watchStatus, 1500);
}

/* Photos */

let toastTimer;
function toast(message) {
  ui.toast.textContent = message;
  ui.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (ui.toast.hidden = true), 6000);
}

function layout() {
  document.body.dataset.photos = photos.length;
  ui.slots.replaceChildren(...photos.map((p) => p.frame.node));
  photos.forEach((p, i) => (p.frame.name.textContent = `Photo ${i + 1}`));
  for (const entry of entries)
    for (const reply of entry.replies)
      reply.which.textContent = photos.length > 1 ? `Photo ${photos.indexOf(reply.photo) + 1}` : "";
  ui.second.hidden = photos.length > 1;
  ui.question.placeholder = photos.length > 1 ? "Ask about both photos" : "Ask about this photo";
}

function place(photo, ideas = IDEAS) {
  photo.frame = new Frame(photo, () => remove(photo));
  if (addingSecond && photos.length === 1) {
    photos.push(photo);
  } else {
    reset();
    photos = [photo];
    showIdeas(ideas);
  }
  addingSecond = false;
  layout();
  // On a phone, focusing would open the keyboard over the photo.
  if (matchMedia("(hover: hover)").matches) ui.question.focus();
}

function reset() {
  session++;
  stopScan();
  examining?.abort();
  for (const photo of photos) URL.revokeObjectURL(photo.src);
  photos = [];
  entries = [];
  ui.thread.replaceChildren();
  ui.save.disabled = true;
}

function remove(photo) {
  if (scan?.reply.photo === photo) stopScan();
  photos = photos.filter((p) => p !== photo);
  URL.revokeObjectURL(photo.src);
  for (const entry of entries) {
    entry.replies.filter((r) => r.photo === photo).forEach((r) => r.node.remove());
    entry.replies = entry.replies.filter((r) => r.photo !== photo);
    if (!entry.replies.length) entry.node.remove();
  }
  entries = entries.filter((e) => e.replies.length);
  layout();
}

async function addBlob(blob, ideas) {
  const saved = await upload(blob);
  place({ ...saved, id: saved.photo, blob, src: URL.createObjectURL(blob) }, ideas);
}

async function addFile(file) {
  if (!file) return;
  try {
    await addBlob(file);
  } catch (error) {
    addingSecond = false;
    toast(error.message);
  }
}

async function addLink(event) {
  event.preventDefault();
  const button = $("button", ui.link);
  button.disabled = true;
  try {
    const saved = await openLink(ui.url.value.trim());
    // Keep a copy, so that the photo can be sent again if the server forgets it.
    const blob = await (await fetch(`/api/photos/${saved.photo}`)).blob();
    place({ ...saved, id: saved.photo, blob, src: URL.createObjectURL(blob) });
    ui.url.value = "";
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

/* Questions */

function showIdeas(ideas) {
  ui.ideas.replaceChildren(
    ...ideas.map((text) => el("button", { type: "button", textContent: text, onclick: () => ask(text) })),
  );
}

function addEntry(question) {
  // Numbers match the markers on the photo, so they are never reused.
  const entry = new Entry((entries.at(-1)?.number ?? 0) + 1, question);
  entries.push(entry);
  ui.thread.append(entry.node);
  return entry;
}

const reveal = (entry) => entry.node.scrollIntoView({ block: "nearest" });

async function ask(question) {
  question = question.trim();
  if (!question || !photos.length) return;
  ui.ideas.replaceChildren();
  const entry = addEntry(question);
  const replies = photos.map((photo) => entry.add(photo, showEvidence));
  layout();
  reveal(entry);
  for (const reply of replies) await fill(reply);
}

async function fill(reply) {
  const mine = session;
  if (ui.status.dataset.busy !== undefined) reply.wait("Waiting for the model to load");
  await ready;
  try {
    for await (const event of request("ask", reply.photo, { question: reply.entry.question })) {
      if (mine !== session) return;
      if (event.type === "answer") reply.setAnswer(event);
      else finish(reply, event);
    }
  } catch (error) {
    if (mine === session) reply.fail(error.message, () => fill(reply));
  }
  reveal(reply.entry);
}

function finish(reply, check) {
  reply.setCheck(check);
  ui.save.disabled = false;
  ui.spoken.textContent = `${reply.entry.question} ${reply.answer.answer}. ${label(check)}.`;
}

async function examine() {
  if (examining) return examining.abort();
  const mine = session;
  const control = (examining = new AbortController());
  ui.examine.textContent = "Stop asking";
  ui.ideas.replaceChildren();
  try {
    await ready;
    for (const photo of [...photos]) {
      for await (const event of request("examine", photo, {}, control.signal)) {
        if (mine !== session || !photos.includes(photo)) return;
        const entry = addEntry(event.answer.question);
        const reply = entry.add(photo, showEvidence);
        reply.setAnswer(event.answer);
        finish(reply, event.check);
        layout();
        reveal(entry);
      }
    }
  } catch (error) {
    if (error.name !== "AbortError") toast(error.message);
  } finally {
    if (examining === control) examining = null;
    ui.examine.textContent = "Ask the basics for me";
  }
}

/* Evidence */

function stopScan() {
  if (!scan) return;
  scan.abort.abort();
  scan.reply.photo.frame.clear();
  scan.reply.button.textContent = "Show evidence";
  scan.reply.button.setAttribute("aria-pressed", "false");
  scan = null;
}

async function showEvidence(reply) {
  const again = scan?.reply === reply;
  stopScan();
  if (again) return; // a second click hides it
  const mine = (scan = { reply, abort: new AbortController() });
  const { frame } = reply.photo;
  reply.button.setAttribute("aria-pressed", "true");
  try {
    if (!reply.evidence) {
      reply.button.textContent = "Stop looking";
      frame.startScan();
      const body = { question: reply.entry.question };
      for await (const event of request("evidence", reply.photo, body, mine.abort.signal)) {
        if (scan !== mine) return;
        if (event.type === "step") frame.step(event.drops);
        else reply.evidence = event;
      }
    }
    frame.show(reply.evidence, reply.entry.number);
    reply.button.textContent = "Hide evidence";
    ui.spoken.textContent = frame.caption.textContent;
  } catch (error) {
    if (scan === mine) stopScan();
    if (error.name !== "AbortError") toast(error.message);
  }
}

/* Events */

ui.file.onchange = () => {
  addFile(ui.file.files[0]);
  ui.file.value = ""; // so that the same file can be chosen again
};
ui.file.oncancel = () => (addingSecond = false);
ui.replace.onclick = () => ((addingSecond = false), ui.file.click());
ui.second.onclick = () => ((addingSecond = true), ui.file.click());
ui.examine.onclick = examine;
ui.save.onclick = () => save(photos, entries).catch(() => toast("The report could not be saved."));
ui.link.onsubmit = addLink;
ui.composer.onsubmit = (event) => {
  event.preventDefault();
  ask(ui.question.value);
  ui.question.value = "";
};

let drags = 0;
addEventListener("dragenter", () => document.body.classList.toggle("dragging", ++drags > 0));
addEventListener("dragleave", () => document.body.classList.toggle("dragging", --drags > 0));
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  drags = 0;
  document.body.classList.remove("dragging");
  addFile(event.dataTransfer.files[0]);
});
addEventListener("paste", (event) => addFile(event.clipboardData?.files[0]));
addEventListener("keydown", (event) => {
  if (event.key === "/" && !/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName) && photos.length) {
    event.preventDefault();
    ui.question.focus();
  }
});

ui.samples.append(
  ...SAMPLES.map((sample) =>
    el(
      "li",
      {},
      el(
        "button",
        {
          type: "button",
          onclick: async () => {
            try {
              const blob = await (await fetch(`/samples/${sample.file}`)).blob();
              await addBlob(blob, []);
              await ask(sample.ask);
              if (entries.length === 1) showIdeas(sample.more);
            } catch (error) {
              toast(error.message);
            }
          },
        },
        el("img", { src: `/samples/${sample.file}`, alt: "", width: 76, height: 56 }),
        sample.ask,
      ),
    ),
  ),
);

watchStatus();
