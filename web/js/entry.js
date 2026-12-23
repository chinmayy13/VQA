// One question in the list, with a reply for each photo it was asked about.
import { $, el, eye, percent } from "./dom.js";

const LABELS = { grounded: "Saw it", shaky: "Not sure", guess: "Guessing" };

export const label = (check) => LABELS[check.verdict];

export const verdict = (check) => el("span", { className: `verdict ${check.verdict}` }, eye(check.verdict), label(check));

export function explain(answer, check) {
  const without = percent(check.blind_probability);
  const sure = percent(answer.confidence);
  if (check.verdict === "grounded")
    return `The photo raised “${answer.answer}” from ${without} to ${sure}.`;
  if (check.verdict === "guess")
    return `“${answer.answer}” is ${sure} likely with the photo and ${without} without it.`;
  const other = check.rephrased.find((r) => !r.agrees);
  if (other) return `Asked in other words, it said “${other.answer}”.`;
  return `It puts this answer at only ${sure}.`;
}

/** The same in the list, where the two percentages are already on the card. */
function meaning(answer, check) {
  if (check.verdict === "grounded") return "The photo made this answer more likely.";
  if (check.verdict === "guess") return "The photo did not make this answer much more likely.";
  return explain(answer, check);
}

/** How likely the answer was with the photo (the bar) and without it (the tick). */
function lift(answer, check) {
  const fill = el("i");
  const tick = el("u");
  tick.style.setProperty("--at", percent(check.blind_probability));
  setTimeout(() => (fill.style.width = percent(answer.confidence)), 60);
  return el(
    "div",
    { className: `lift ${check.verdict}` },
    el("div", { className: "track" }, fill, tick),
    el(
      "p",
      {},
      el("span", {}, el("b", { textContent: percent(answer.confidence) }), " with the photo"),
      el("span", {}, el("b", { textContent: percent(check.blind_probability) }), " without it (the tick)"),
    ),
  );
}

const rows = (pairs) =>
  el("ul", {}, ...pairs.map(([name, value]) => el("li", {}, name, el("b", { textContent: value }))));

function details(answer, check) {
  const others = answer.candidates.slice(1).filter((c) => c.probability >= 0.01);
  const inside = el(
    "div",
    {},
    el("h3", { textContent: "Asked again without the photo" }),
    rows([[answer.question, check.blind_answer]]),
    el("h3", { textContent: "Asked again in other words" }),
    rows(check.rephrased.map((r) => [r.question, r.answer])),
  );
  if (others.length)
    inside.append(
      el("h3", { textContent: "Other answers it considered" }),
      rows(others.map((c) => [c.text, percent(c.probability)])),
    );
  return el("div", { className: "fold" }, inside);
}

export class Reply {
  constructor(entry, photo, onEvidence) {
    this.entry = entry;
    this.photo = photo;
    this.onEvidence = onEvidence;
    this.which = el("p", { className: "which" });
    this.body = el("div");
    this.node = el("div", { className: "reply" }, this.which, this.body);
    this.wait("Looking at the photo");
  }

  wait(text) {
    $(".waiting", this.body)?.remove();
    this.body.append(el("p", { className: "waiting", textContent: text }));
  }

  setAnswer(answer) {
    this.answer = answer;
    this.row = el("div", { className: "answer-row" }, el("p", { className: "answer", textContent: answer.answer }));
    this.body.replaceChildren(this.row);
    this.wait("Asking again without the photo, and in other words");
  }

  setCheck(check) {
    this.check = check;
    $(".waiting", this.body)?.remove();
    this.button = el("button", {
      type: "button",
      className: "pill",
      textContent: "Show evidence",
      onclick: () => this.onEvidence(this),
    });
    this.button.setAttribute("aria-pressed", "false");
    const fold = details(this.answer, check);
    const toggle = el("button", { type: "button", className: "text", textContent: "How it was checked" });
    toggle.setAttribute("aria-expanded", "false");
    toggle.onclick = () => {
      const open = fold.classList.toggle("open");
      toggle.setAttribute("aria-expanded", String(open));
      if (open) setTimeout(() => fold.scrollIntoView({ block: "nearest", behavior: "smooth" }), 300);
    };
    this.row.append(verdict(check));
    this.body.append(
      lift(this.answer, check),
      el("p", { className: "why", textContent: meaning(this.answer, check) }),
      el("div", { className: "actions" }, this.button, toggle),
      fold,
    );
  }

  fail(message, retry) {
    $(".waiting", this.body)?.remove();
    this.body.append(
      el("p", { className: "failed", textContent: message }),
      el("button", {
        type: "button",
        className: "pill",
        textContent: "Try again",
        onclick: () => {
          this.body.replaceChildren();
          this.wait("Looking at the photo");
          retry();
        },
      }),
    );
  }
}

export class Entry {
  constructor(number, question) {
    this.number = number;
    this.question = question;
    this.replies = [];
    this.list = el("div", { className: "replies" });
    this.node = el(
      "li",
      { className: "entry" },
      el(
        "div",
        { className: "entry-head" },
        el("span", { className: "marker", textContent: number }),
        el("h2", { textContent: question }),
      ),
      this.list,
    );
  }

  add(photo, onEvidence) {
    const reply = new Reply(this, photo, onEvidence);
    this.replies.push(reply);
    this.list.append(reply.node);
    return reply;
  }
}
