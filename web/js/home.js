// The start page: stickers to drag onto a photo, the cover test, the three verdicts, scores.
import { $, choices, el, moves, percent } from "./dom.js";
import { explain, verdict } from "./entry.js";
import { GRID, points, putCover, squareAt } from "./stage.js";

export const SAMPLES = [
  {
    name: "Coffee", file: "coffee.png", alt: "A cup of coffee on a red saucer with a spoon",
    asks: ["Is there a spoon?", "What is in the cup?", "What color is the saucer?", "Is there a dog?"],
  },
  {
    name: "Cat", file: "cat.png", alt: "A close-up of a cat's face",
    asks: ["Is the cat asleep?", "What animal is this?", "What color are the eyes?", "How many legs?"],
  },
  {
    name: "Rocket", file: "rocket.jpg", alt: "A rocket on its launch pad at night",
    asks: ["What is in the middle?", "Is it day or night?", "Are there any people?", "How many towers?"],
  },
];

/* Things that start when they scroll into view */

function whenSeen(node, action, threshold = 0.15) {
  const watcher = new IntersectionObserver(
    (seen) => {
      if (!seen.some((s) => s.isIntersecting)) return;
      watcher.disconnect();
      action();
    },
    { threshold },
  );
  watcher.observe(node);
}

function raiseHeadlines() {
  for (const title of document.querySelectorAll("[data-rise]")) {
    const words = title.textContent.trim().split(/\s+/);
    title.setAttribute("aria-label", words.join(" "));
    title.replaceChildren(
      ...words.flatMap((word, i) => {
        const box = el("span", { className: "word", ariaHidden: "true" }, el("span", { textContent: word }));
        box.style.setProperty("--i", i);
        return i ? [" ", box] : [box];
      }),
    );
    // The words are inside the element that gets .in, so wrap them once more.
    title.replaceChildren(el("span", {}, ...title.childNodes));
    document.fonts.ready.then(() => whenSeen(title, () => title.firstChild.classList.add("in")));
  }
  for (const group of document.querySelectorAll("[data-in]"))
    whenSeen(group, () => group.classList.add("in"));
}

/* The photo with questions around it */

function setupStickers(openSample) {
  const [desk, print, image, area] = ["#desk", "#print", "#hero-img", "#stickers"].map((s) => $(s));
  let wait = 700;

  function sticker(sample, text, n) {
    const node = el("button", { type: "button", className: "sticker", textContent: text });
    node.style.setProperty("--n", n);
    node.style.setProperty("--wait", `${wait}ms`);
    node.dataset.say = "Drag me onto the photo";
    let moved = false;
    node.onpointerdown = (down) => {
      node.setPointerCapture(down.pointerId);
      moved = false;
      const over = (event) => {
        const box = print.getBoundingClientRect();
        return event.clientX > box.left && event.clientX < box.right && event.clientY > box.top && event.clientY < box.bottom;
      };
      node.onpointermove = (event) => {
        const [dx, dy] = [event.clientX - down.clientX, event.clientY - down.clientY];
        if (!moved && Math.hypot(dx, dy) < 6) return;
        moved = true;
        node.classList.add("held");
        node.style.setProperty("--dx", `${dx}px`);
        node.style.setProperty("--dy", `${dy}px`);
        desk.classList.toggle("over", over(event));
      };
      const drop = (event) => {
        node.onpointermove = node.onpointerup = node.onpointercancel = null;
        node.classList.remove("held");
        desk.classList.remove("over");
        node.style.removeProperty("--dx");
        node.style.removeProperty("--dy");
        if (moved && event.type === "pointerup" && over(event)) openSample(sample, text);
      };
      node.onpointerup = node.onpointercancel = drop;
    };
    node.onclick = () => moved || openSample(sample, text);
    return node;
  }

  const show = (index) => {
    const sample = SAMPLES[index];
    image.src = `/samples/${sample.file}`;
    image.alt = sample.alt;
    area.replaceChildren(...sample.asks.map((text, n) => sticker(sample, text, n)));
    wait = 0;
  };
  choices($("#samples"), SAMPLES.map((s) => s.name), show)(0);
  show(0);

  print.onpointermove = (event) => {
    if (event.pointerType !== "mouse" || !moves()) return;
    const box = print.getBoundingClientRect();
    print.style.setProperty("--ry", `${(((event.clientX - box.left) / box.width - 0.5) * 14).toFixed(1)}deg`);
    print.style.setProperty("--rx", `${((0.5 - (event.clientY - box.top) / box.height) * 14).toFixed(1)}deg`);
  };
}

/* The cover test */

function setupCover(tests) {
  const root = $("#cover-demo");
  const shot = $("#cover-shot");
  const patch = $(".patch", shot);
  const play = $("#cover-play");
  const map = $("#cover-map");
  map.append(...Array.from({ length: GRID * GRID }, () => el("i")));
  let test, tried, square, timer;

  function put(row, col) {
    square = [row, col];
    putCover(patch, row, col);
    const index = row * GRID + col;
    const drop = test.drops[index];
    const left = Math.min(1, Math.max(0, test.confidence - drop));
    const lost = test.said[index] !== test.answer;
    tried.add(index);
    root.classList.toggle("lost", lost);
    $("#cover-says").textContent = test.said[index];
    $("#cover-score").textContent = percent(left);
    $("#cover-of").textContent = `chance of “${test.answer}”`;
    $("#cover-fill").style.width = percent(left);
    $("#cover-count").textContent = `${tried.size} of ${GRID * GRID}`;
    [...map.children].forEach((node, i) => node.classList.toggle("here", i === index));
    map.children[index].classList.add("on");
    map.children[index].style.setProperty("--v", Math.min(1, Math.max(0, drop) * 1.6));
    $("#cover-line").textContent = lost
      ? `With this area hidden, it says “${test.said[index]}”. “${test.answer}” loses ${points(drop)} points.`
      : drop >= 0.1
        ? `Hiding this area lowers “${test.answer}” by ${points(drop)} points.`
        : `Hiding this area changes little. It still says “${test.answer}”.`;
  }

  function stop() {
    clearInterval(timer);
    play.textContent = "Scan it for me";
  }

  function scan() {
    let i = 0;
    play.textContent = "Stop";
    clearInterval(timer);
    timer = setInterval(() => {
      if (i < GRID * GRID) return put(Math.floor(i / GRID), i++ % GRID);
      stop();
      const worst = Math.max(...test.drops);
      const at = test.drops.indexOf(worst);
      put(Math.floor(at / GRID), at % GRID);
      if (worst < 0.1)
        $("#cover-line").textContent =
          `No single area decides it. Even here, the worst spot, “${test.answer}” loses only ${points(worst)} points.`;
    }, 70);
  }

  function open(index) {
    stop();
    test = tests[index];
    tried = new Set();
    $("img", shot).src = `/samples/${test.photo}`;
    $("img", shot).alt = SAMPLES.find((s) => s.file === test.photo).alt;
    for (const node of map.children) node.className = "";
    put(0, 0);
  }

  const name = (test) => test.question[0].toUpperCase() + test.question.slice(1);
  choices($("#cover-tabs"), tests.map(name), open)(0);
  open(0);
  play.onclick = () => (play.textContent === "Stop" ? stop() : scan());

  const follow = (event) => put(...squareAt(shot, event));
  shot.onpointerdown = (event) => {
    stop();
    // A finger may only drag the cover itself, so that the page can still be scrolled.
    if (event.pointerType !== "mouse" && event.target !== patch) return;
    shot.setPointerCapture(event.pointerId);
    follow(event);
    shot.onpointermove = follow;
    shot.onpointerup = shot.onpointercancel = () => (shot.onpointermove = null);
  };
  shot.onclick = (event) => event.detail && follow(event);
  patch.onkeydown = (event) => {
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[event.key];
    if (!step) return;
    event.preventDefault();
    stop();
    const keep = (n) => Math.min(GRID - 1, Math.max(0, n));
    put(keep(square[0] + step[0]), keep(square[1] + step[1]));
  };
  shot.dataset.say = "Drag the cover";
  if (moves()) whenSeen(root, scan, 0.5);
}

/* The three verdicts */

const NOTES = { "how many legs does the cat have?": " The legs are not in the photo." };

function setupVerdicts(checks) {
  const photo = $("#run-photo");
  const list = $("#run-steps");
  const end = $("#run-end");
  let timers = [];
  let current = 0;

  function show(index, play) {
    timers.forEach(clearTimeout);
    timers = [];
    current = index;
    const check = checks[index];
    const { answer } = check;
    const chance = percent(check.blind_probability);
    const steps = [
      ["With the photo", `${answer}, ${percent(check.confidence)} likely`, check.question],
      ["With a plain gray picture", check.blind_answer === answer ? `${answer}, ${chance} likely` : `${check.blind_answer} (“${answer}”: ${chance})`, check.question],
      ...check.rephrased.map((r, i) => [i ? "In other words again" : "In other words", r.answer, r.question]),
    ].map(([name, said, question]) =>
      el("li", {}, el("b", { textContent: name }), el("em", { textContent: said }), el("small", { textContent: question })),
    );
    list.replaceChildren(...steps);
    end.replaceChildren();
    const look = (blank) => {
      photo.classList.toggle("blank", blank);
      $("#run-tag").textContent = blank ? "Gray picture" : "The photo";
    };
    const finish = () =>
      end.replaceChildren(verdict(check), el("p", { textContent: explain(check, check) + (NOTES[check.question] ?? "") }));
    look(false);
    if (!play || !moves()) return finish();
    steps.forEach((step, i) => {
      step.classList.add("off");
      timers.push(setTimeout(() => (step.classList.remove("off"), look(i === 1)), 250 + i * 750));
    });
    timers.push(setTimeout(finish, 250 + steps.length * 750));
  }

  const names = ["How many eyes?", "How many legs?", "How old is it?"];
  choices($("#run-tabs"), names, (i) => show(i, true))(0);
  show(0, false);
  $("#run-play").onclick = () => show(current, true);
  whenSeen($("#run"), () => show(current, true), 0.5);
}

/* Scores, from adapters/blip-count-exists/results.json */

const SCORES = [
  ["Counting", "572 questions on photos", 69.9, 74.0],
  ["Is it there or not?", "1,000 questions on photos", 85.9, 87.7],
  ["General questions", "400 questions on photos", 77.2, 78.2],
  ["Drawings of simple shapes", "231 questions", 66.7, 94.8],
];

function setupScores() {
  const at = (value) => `${((value - 60) / 40) * 100}%`;
  $("#scores").append(
    ...SCORES.map(([name, about, was, now], k) => {
      const scale = el("td", { className: "scale" });
      scale.classList.toggle("near", now - was < 5);
      const values = { "--from": at(was), "--to": at(now), "--k": k };
      for (const [key, value] of Object.entries(values)) scale.style.setProperty(key, value);
      const dot = (kind, value) => {
        const node = el("span", { className: kind }, el("b", { textContent: `${value.toFixed(1)}%` }));
        node.style.left = `var(--${kind === "was" ? "from" : "to"})`;
        return node;
      };
      scale.append(el("i", { className: "gain" }), dot("was", was), dot("now", now));
      return el("tr", {}, el("th", { scope: "row" }, name, el("small", { textContent: about })), scale);
    }),
  );
}

/* The menu marks the section in view */

function setupSections() {
  const nav = $("#sections");
  const links = [...nav.querySelectorAll("a")];
  const zones = [...document.querySelectorAll("[data-zone]")];
  let last;
  const update = () => {
    if (!nav.offsetWidth) return;
    const zone = zones.findLast((z) => z.getBoundingClientRect().top <= innerHeight * 0.4) ?? zones[0];
    const on = links.find((a) => a.hash === `#${zone.dataset.zone}`);
    if (on === last && $(".ind", nav).offsetWidth) return;
    last = on;
    for (const link of links) {
      link.classList.toggle("on", link === on);
      if (link === on) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    }
    $(".ind", nav).style.transform = `translateX(${on.offsetLeft}px)`;
    $(".ind", nav).style.width = `${on.offsetWidth}px`;
  };
  addEventListener("scroll", update, { passive: true });
  new ResizeObserver(() => ((last = null), update())).observe(nav);
}

export async function setupHome(openSample) {
  setupStickers(openSample);
  setupScores();
  raiseHeadlines();
  setupSections();
  // Buttons lean a little toward the mouse.
  if (moves() && matchMedia("(hover: hover)").matches)
    for (const button of document.querySelectorAll(".home .btn")) {
      button.onpointermove = (event) => {
        const box = button.getBoundingClientRect();
        const lean = (at, from, size, much) => ((at - from - size / 2) * much).toFixed(1);
        button.style.transform = `translate(${lean(event.clientX, box.left, box.width, 0.14)}px, ${lean(event.clientY, box.top, box.height, 0.24)}px)`;
      };
      button.onpointerleave = () => (button.style.transform = "");
    }
  const recorded = await (await fetch("/recorded.json")).json();
  setupCover(recorded.covers);
  setupVerdicts(recorded.verdicts);
}
