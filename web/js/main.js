import { openLink, request, status, upload } from "./api.js";
import { $, choices, el, moves } from "./dom.js";
import { Entry, label } from "./entry.js";
import { SAMPLES, setupHome } from "./home.js";
import { openPalette, setupPalette } from "./palette.js";
import { save } from "./report.js";
import { blink } from "./ring.js";
import { Frame } from "./stage.js";

document.documentElement.dataset.started = "";

const IDEAS = ["What is in the photo?", "How many people are there?", "Is it day or night?"];

const ui = Object.fromEntries(
  ["status", "file", "slots", "views", "replace", "second", "examine", "save", "link", "url", "scroll", "empty",
    "thread", "composer", "question", "ideas", "toast", "spoken", "theme", "find", "resume", "brand", "drop"]
    .map((id) => [id, $(`#${id}`)]),
);

let photos = []; // each has {id, blob, src, width, height, frame}
let entries = [];
let ideas = [];
let addingSecond = false;
let scan = null; // the running or shown evidence: {reply, abort}
let examining = null; // AbortController while questions are asked automatically
// Changes with every new photo, so that late replies about the old one are ignored.
let session = 0;
let sessions = 0;

/* Model status */

let loading = "Waiting for the model to load"; // shown on answers until the model is ready
let markReady;
const ready = new Promise((resolve) => (markReady = resolve));

/** `state` is "busy", "failed", or empty for a plain note. Without a note, nothing is shown. */
function showStatus(note, short, state) {
  $("span", ui.status).textContent = note;
  $("#room-status").textContent = short;
  delete ui.status.dataset.busy;
  delete ui.status.dataset.failed;
  if (state) ui.status.dataset[state] = "";
  ui.status.hidden = !note;
}

function showLoading(text) {
  if (text === loading) return;
  loading = text;
  for (const entry of entries) for (const reply of entry.replies) if (!reply.answer) reply.wait(text);
}

/** The version that runs in the browser sends its own notes. */
async function watchStatus() {
  try {
    const now = await status();
    if (now.ready) {
      loading = null;
      showStatus("", "Model ready");
      return markReady();
    }
    if (now.error) {
      const note = now.note ?? "The model could not be loaded. The server log says why.";
      showStatus(note, "Model failed", "failed");
      showLoading(note);
    } else if (now.note) {
      showStatus(now.note, now.progress ?? "", now.progress && "busy");
      if (now.progress) showLoading(now.progress);
    } else showStatus("The model is still loading. The cover test below already works.", "Model loading", "busy");
  } catch {
    showStatus("Waiting for the server", "Waiting for the server", "busy");
  }
  setTimeout(watchStatus, 700);
}

/* Messages, with an optional way back */

let toastTimer;
let toastGone = () => {};

function toast(message, action, onGone = () => {}) {
  toastGone();
  toastGone = onGone;
  $("span", ui.toast).textContent = message;
  const button = $("button", ui.toast);
  button.textContent = action?.name ?? "";
  button.onclick = () => {
    toastGone = () => {};
    hideToast();
    action.run();
  };
  ui.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(hideToast, action ? 9000 : 6000);
}

function hideToast() {
  clearTimeout(toastTimer);
  ui.toast.hidden = true;
  toastGone();
  toastGone = () => {};
}

/* The start page and the workspace */

const inRoom = () => document.body.dataset.view === "room";

async function go(view, change = () => {}) {
  const swap = () => {
    change();
    document.body.dataset.view = view;
    ui.resume.hidden = !photos.length;
    scrollTo({ top: 0, behavior: "instant" });
  };
  if (document.startViewTransition && moves() && !document.hidden)
    await document.startViewTransition(swap).updateCallbackDone;
  else swap();
}

async function enterRoom(change) {
  if (inRoom()) return change?.();
  history.pushState({ room: true }, "", "#photo");
  await go("room", change);
}

addEventListener("popstate", () => {
  const room = Boolean(history.state?.room && photos.length);
  if (room !== inRoom()) go(room ? "room" : "home");
});
if (location.hash === "#photo") history.replaceState(null, "", location.pathname);

ui.resume.onclick = () => enterRoom();
ui.brand.onclick = (event) => {
  event.preventDefault();
  if (inRoom()) history.back();
  else scrollTo({ top: 0, behavior: "smooth" });
};

/* Photos */

function layout() {
  document.body.dataset.photos = photos.length;
  ui.slots.replaceChildren(...photos.map((p) => p.frame.node));
  photos.forEach((p, i) => (p.frame.name.textContent = `Photo ${i + 1}`));
  for (const entry of entries)
    for (const reply of entry.replies)
      reply.which.textContent = photos.length > 1 ? `Photo ${photos.indexOf(reply.photo) + 1}` : "";
  ui.empty.hidden = entries.length > 0;
  ui.second.hidden = photos.length > 1;
  ui.save.disabled = !entries.some((e) => e.replies.some((r) => r.check));
  ui.question.placeholder = photos.length > 1 ? "Ask about both photos" : "Ask about this photo";
}

async function place(photo, first = IDEAS) {
  photo.frame = new Frame(photo, () => remove(photo));
  await photo.frame.base.decode().catch(() => {});
  if (addingSecond && photos.length === 1) {
    photos.push(photo);
    layout();
  } else {
    await enterRoom(() => {
      startOver();
      photos = [photo];
      showIdeas(first);
      layout();
    });
  }
  addingSecond = false;
  // On a phone, focusing would open the keyboard over the photo.
  if (matchMedia("(hover: hover)").matches) ui.question.focus();
}

/** Clear the workspace. If there were answers in it, offer to bring them back. */
function startOver() {
  stopScan();
  examining?.abort();
  const before = { session, photos, entries, ideas };
  const forget = () => before.photos.forEach((p) => URL.revokeObjectURL(p.src));
  session = ++sessions;
  photos = [];
  entries = [];
  ui.thread.replaceChildren();
  if (!before.entries.length) return forget();
  toast("Started with a new photo.", { name: "Undo", run: () => bringBack(before) }, forget);
}

function bringBack(before) {
  stopScan();
  examining?.abort();
  photos.forEach((p) => URL.revokeObjectURL(p.src));
  ({ session, photos, entries } = before);
  ui.thread.replaceChildren(...entries.map((e) => e.node));
  showIdeas(before.ideas);
  layout();
  // Questions that were still being answered lost their connection.
  for (const entry of entries) for (const reply of entry.replies) if (!reply.check) fill(reply);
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

async function addBlob(blob, first) {
  const saved = await upload(blob);
  await place({ ...saved, id: saved.photo, blob, src: URL.createObjectURL(blob) }, first);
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
    const { photo: id, blob, ...size } = await openLink(ui.url.value.trim());
    await place({ ...size, id, blob, src: URL.createObjectURL(blob) });
    ui.url.value = "";
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

let opening = false;
async function openSample(sample, question) {
  if (opening) return;
  opening = true;
  try {
    const blob = await (await fetch(`samples/${sample.file}`)).blob();
    await addBlob(blob, sample.asks.filter((q) => q !== question));
    if (question) ask(question);
  } catch (error) {
    toast(error.message);
  } finally {
    opening = false;
  }
}

/* Questions */

function showIdeas(list) {
  ideas = [...new Set(list)].slice(0, 5);
  ui.ideas.replaceChildren(
    ...ideas.map((text, n) => {
      const button = el("button", { type: "button", textContent: text, onclick: () => ask(text) });
      button.style.setProperty("--n", n);
      return button;
    }),
  );
}

/** Questions that make sense after an answer. A guess is no ground for a follow-up. */
function followUps(question, answer, check) {
  if (check.verdict === "guess") return [];
  const text = question.toLowerCase();
  if (/people|person|anyone/.test(text))
    return /^(is|are) /.test(text) && answer === "yes" ? ["How many people are there?", "What are the people doing?"] : [];
  const seen = text.match(/^(?:is|are) there (?:an?|any) ([a-z ]+)\?$/);
  if (seen) return answer === "yes" ? [`What color is the ${seen[1]}?`, `Where is the ${seen[1]}?`] : [];
  if (/^what (is in|animal|object)/.test(text) && /^[a-z]+$/.test(answer) && !/^(yes|no|nothing)$/.test(answer))
    return [`What color is the ${answer}?`, `Where is the ${answer}?`];
  return [];
}

function addEntry(question) {
  // Numbers match the markers on the photo, so they are never reused.
  const entry = new Entry((entries.at(-1)?.number ?? 0) + 1, question);
  entries.push(entry);
  ui.thread.append(entry.node);
  return entry;
}

// On a phone the photo stays above the answers, so an answer starts right below it.
const narrow = matchMedia("(max-width: 900px)");
const reveal = (entry) =>
  entry.node.scrollIntoView({ block: narrow.matches ? "start" : "nearest", behavior: moves() ? "smooth" : "auto" });

async function ask(question) {
  question = question.trim();
  if (!question || !photos.length) return;
  showIdeas(ideas.filter((text) => text !== question));
  const entry = addEntry(question);
  const replies = photos.map((photo) => entry.add(photo, showEvidence));
  layout();
  reveal(entry);
  for (const reply of replies) await fill(reply);
}

async function fill(reply) {
  const mine = session;
  if (loading) reply.wait(loading);
  await ready;
  if (mine !== session) return;
  if (!reply.answer) reply.wait("Looking at the photo");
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
  if (check.verdict === "guess") blink();
  const asked = entries.map((e) => e.question.toLowerCase());
  const next = followUps(reply.entry.question, reply.answer.answer, check);
  showIdeas([...next, ...ideas].filter((text) => !asked.includes(text.toLowerCase())));
  ui.spoken.textContent = `${reply.entry.question} ${reply.answer.answer}. ${label(check)}.`;
}

async function examine() {
  if (examining) return examining.abort();
  const mine = session;
  const control = (examining = new AbortController());
  ui.examine.textContent = "Stop asking";
  try {
    if (loading) toast("The questions start when the model is loaded.");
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
    ui.examine.textContent = "Ask the basics";
  }
}

/* Evidence */

const VIEWS = ["", "found", "numbers"];
const pickView = choices(ui.views, ["Photo", "Evidence", "Numbers"], (i) => scan?.reply.photo.frame.view(VIEWS[i]));

function stopScan() {
  if (!scan) return;
  scan.abort.abort();
  scan.reply.photo.frame.clear();
  scan.reply.entry.node.classList.remove("shown");
  scan.reply.button.textContent = "Show evidence";
  scan.reply.button.setAttribute("aria-pressed", "false");
  ui.views.hidden = true;
  scan = null;
}

async function showEvidence(reply) {
  const again = scan?.reply === reply;
  stopScan();
  if (again) return; // a second click hides it
  const mine = (scan = { reply, abort: new AbortController() });
  const { frame } = reply.photo;
  reply.button.setAttribute("aria-pressed", "true");
  reply.entry.node.classList.add("shown");
  try {
    if (!reply.evidence) {
      reply.button.textContent = "Stop looking";
      frame.startScan();
      const drops = [];
      const body = { question: reply.entry.question };
      for await (const event of request("evidence", reply.photo, body, mine.abort.signal)) {
        if (scan !== mine) return;
        if (event.type === "done") reply.evidence = { ...event, drops };
        else frame.step(event.drops), drops.push(...event.drops);
      }
    }
    frame.show(reply.evidence, reply.entry.number);
    reply.button.textContent = "Hide evidence";
    ui.views.hidden = false;
    pickView(reply.evidence.localized ? 1 : 2);
    if (narrow.matches) reveal(reply.entry);
    ui.spoken.textContent = frame.caption.textContent;
  } catch (error) {
    if (scan === mine) stopScan();
    if (error.name !== "AbortError") toast(error.message);
  }
}

/* Light and dark. The new theme opens as a circle from the button. */

const dark = () => document.documentElement.dataset.theme === "dark";
const nameTheme = () => (ui.theme.textContent = dark() ? "Light" : "Dark");

function switchTheme() {
  const root = document.documentElement;
  const apply = () => {
    root.dataset.theme = dark() ? "light" : "dark";
    try {
      localStorage.setItem("theme", root.dataset.theme);
    } catch {} // private windows may refuse; the theme then lasts until the page is closed
    nameTheme();
  };
  if (!document.startViewTransition || !moves()) return apply();
  const box = ui.theme.getBoundingClientRect();
  const [x, y] = [box.left + box.width / 2, box.top + box.height / 2];
  const far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  root.classList.add("switching");
  const change = document.startViewTransition(apply);
  change.ready
    .then(() =>
      root.animate(
        { clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${far}px at ${x}px ${y}px)`] },
        { duration: 650, easing: "cubic-bezier(.65, 0, .2, 1)", pseudoElement: "::view-transition-new(root)" },
      ),
    )
    .catch(() => {});
  change.finished.finally(() => root.classList.remove("switching"));
}
nameTheme();
new MutationObserver(nameTheme).observe(document.documentElement, { attributeFilter: ["data-theme"] });
ui.theme.onclick = switchTheme;

/* Search */

function actions() {
  const list = [];
  const add = (name, hint, run, words = "") => list.push({ name, hint, run, words });
  if (inRoom()) {
    for (const text of ideas) add(text, "Ask", () => ask(text));
    const last = entries.at(-1)?.replies.find((r) => r.check);
    if (last && scan?.reply !== last) add(`Show evidence for “${last.entry.question}”`, "Photo", () => showEvidence(last));
    if (scan) add("Hide the evidence", "Photo", stopScan);
    add(examining ? "Stop asking the basics" : "Ask the basics", "Ask", examine, "automatic describe");
    if (photos.length === 1) add("Compare with another photo", "Photo", () => ui.second.click(), "second two");
    if (!ui.save.disabled) add("Save report", "File", () => ui.save.click(), "download export html");
    add("Back to the start page", "Go to", () => history.back(), "home");
  } else {
    if (photos.length) add("Back to your photo", "Go to", () => enterRoom(), "workspace");
    for (const link of $("#sections").querySelectorAll("a"))
      add(link.textContent, "Go to", () => $(link.hash).scrollIntoView(), "section");
  }
  add(inRoom() ? "Start with a new photo" : "Choose a photo", "Photo", () => ui.replace.click(), "open upload file");
  for (const sample of SAMPLES)
    add(`Open the ${sample.name.toLowerCase()} photo`, "Sample", () => openSample(sample), "example try");
  add(dark() ? "Switch to light" : "Switch to dark", "Look", switchTheme, "theme mode dark light");
  add("See the code on GitHub", "Link", () => open("https://github.com/chinmayy13/VQA", "_blank", "noopener"), "source");
  return list;
}

setupPalette((text) => {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  const hits = actions().filter((a) => words.every((w) => `${a.name} ${a.words}`.toLowerCase().includes(w)));
  if (!inRoom() || !text) return hits;
  const question = { name: `Ask “${text}”`, hint: "Ask", run: () => ask(text) };
  return [...hits, question]; // a real question hardly ever matches an action word for word
});
const search = () => openPalette(inRoom() ? "Ask a question or find an action" : "Find an action or a section");
ui.find.onclick = search;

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
$("#use-link").onclick = (event) => {
  ui.link.hidden = !ui.link.hidden;
  event.currentTarget.setAttribute("aria-expanded", String(!ui.link.hidden));
  if (!ui.link.hidden) ui.url.focus();
};
ui.composer.onsubmit = (event) => {
  event.preventDefault();
  ask(ui.question.value);
  ui.question.value = "";
};
ui.question.onkeydown = (event) => {
  if (event.key !== "ArrowUp" || ui.question.value || !entries.length) return;
  event.preventDefault();
  ui.question.value = entries.at(-1).question; // to reword it
};

let drags = 0;
const hasFile = (event) => event.dataTransfer?.types.includes("Files");
const markDrop = (event) => {
  for (const half of ui.drop.children) half.classList.toggle("over", half === event.target);
};
addEventListener("dragenter", (event) => {
  if (hasFile(event)) document.body.classList.toggle("dragging", ++drags > 0);
  markDrop(event);
});
addEventListener("dragleave", (event) => {
  if (hasFile(event)) document.body.classList.toggle("dragging", --drags > 0);
});
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  drags = 0;
  document.body.classList.remove("dragging");
  addingSecond = event.target.dataset?.as === "second";
  addFile(event.dataTransfer.files[0]);
});
addEventListener("paste", (event) => addFile(event.clipboardData?.files[0]));
addEventListener("keydown", (event) => {
  const typing = /^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName) && document.activeElement !== ui.file;
  const wants = (event.key === "/" && !typing) || (event.key.toLowerCase() === "k" && (event.metaKey || event.ctrlKey));
  if (!wants) return;
  event.preventDefault();
  search();
});

watchStatus();
setupHome(openSample);
