// One question in the list, with a reply for each photo it was asked about.
import { $, el, eye, percent } from "./dom.js";

const LABELS = { grounded: "Saw it", shaky: "Not sure", guess: "Guessing" };

export const label = (check) => LABELS[check.verdict];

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

function bars(rows) {
  return el(
    "div",
    { className: "bars" },
    ...rows.flatMap(([name, value, off]) => {
      const fill = el("i");
      fill.style.width = percent(value);
      return [
        el("b", { textContent: name }),
        el("span", { className: off ? "off" : "" }, fill),
        el("em", { textContent: percent(value) }),
      ];
    }),
  );
}

function proof(answer, check) {
  const others = answer.candidates.slice(1).filter((c) => c.probability >= 0.01);
  const box = el(
    "div",
    { className: "proof" },
    el("h3", { textContent: `How likely it was to say “${answer.answer}”` }),
    bars([
      ["With the photo", answer.confidence],
      ["Without it", check.blind_probability, true],
    ]),
    el("h3", { textContent: "Asked again in other words" }),
    el(
      "ul",
      {},
      ...check.rephrased.map((r) => el("li", {}, `${r.question} `, el("b", { textContent: r.answer }))),
    ),
  );
  if (others.length)
    box.append(
      el("h3", { textContent: "Other answers it considered" }),
      bars(others.map((c) => [c.text, c.probability])),
    );
  return box;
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
    this.body.replaceChildren(el("p", { className: "answer", textContent: answer.answer }));
    this.wait("Checking whether it guessed");
  }

  setCheck(check) {
    this.check = check;
    $(".waiting", this.body)?.remove();
    this.button = el("button", {
      type: "button",
      className: "plain",
      textContent: "Show evidence",
      onclick: () => this.onEvidence(this),
    });
    this.button.setAttribute("aria-pressed", "false");
    const details = proof(this.answer, check);
    details.hidden = true;
    const toggle = el("button", { type: "button", className: "plain", textContent: "How it was checked" });
    toggle.setAttribute("aria-expanded", "false");
    toggle.onclick = () => {
      details.hidden = !details.hidden;
      toggle.setAttribute("aria-expanded", String(!details.hidden));
      if (!details.hidden) details.scrollIntoView({ block: "nearest" });
    };
    this.body.append(
      el(
        "p",
        { className: "verdict" },
        eye(check.verdict),
        el("strong", { textContent: label(check) }),
        el("span", { textContent: explain(this.answer, check) }),
      ),
      el("div", { className: "actions" }, this.button, toggle),
      details,
    );
  }

  fail(message, retry) {
    $(".waiting", this.body)?.remove();
    this.body.append(
      el("p", { className: "failed", textContent: message }),
      el("button", {
        type: "button",
        className: "plain",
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
      el("span", { className: "marker", textContent: number }),
      el("h2", { textContent: question }),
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
