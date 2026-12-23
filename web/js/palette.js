// Search: every action in one list, opened with / or Ctrl+K.
import { $, el } from "./dom.js";

const box = $("#palette");
const input = $("#palette-q");
const list = $("#palette-list");
let find = () => [];
let hits = [];
let at = 0;

function mark() {
  [...list.children].forEach((row, i) => row.setAttribute("aria-selected", String(i === at)));
  list.children[at]?.scrollIntoView({ block: "nearest" });
  input.setAttribute("aria-activedescendant", hits.length ? `hit-${at}` : "");
}

function draw() {
  hits = find(input.value.trim());
  at = 0;
  list.replaceChildren(
    ...hits.map((hit, i) =>
      el(
        "li",
        { id: `hit-${i}`, role: "option", onclick: () => run(i), onpointermove: () => at !== i && ((at = i), mark()) },
        hit.name,
        el("small", { textContent: hit.hint ?? "" }),
      ),
    ),
  );
  if (!hits.length) list.append(el("li", { textContent: "Nothing matches." }));
  mark();
}

function run(index) {
  const hit = hits[index];
  if (!hit) return;
  box.close();
  hit.run();
}

export function openPalette(placeholder) {
  if (box.open) return;
  input.value = "";
  input.placeholder = placeholder;
  draw();
  box.showModal();
}

/** `search(text)` returns the matching actions as {name, hint, run}. */
export function setupPalette(search) {
  find = search;
  input.oninput = draw;
  input.onkeydown = (event) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (step && hits.length) {
      event.preventDefault();
      at = (at + step + hits.length) % hits.length;
      mark();
    } else if (event.key === "Enter") {
      event.preventDefault();
      run(at);
    }
  };
  box.onclick = (event) => event.target === box && box.close();
}
