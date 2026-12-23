// The ring that follows the mouse. It names what a click does, or what a spot on a photo is
// worth. Also moves the eye in the menu.
import { $, moves } from "./dom.js";

const ring = $("#ring");
const word = $("b", ring);
const brand = $("#brand");
let fixed = null; // text set by a photo, shown until it is cleared

function write(text) {
  word.textContent = text;
  ring.classList.toggle("word", Boolean(text));
}

export function say(text) {
  fixed = text;
  write(text ?? "");
}

export function blink() {
  if (!moves()) return;
  brand.classList.add("blink");
  setTimeout(() => brand.classList.remove("blink"), 150);
}

if (moves() && matchMedia("(hover: hover) and (pointer: fine)").matches) {
  let [x, y, atX, atY, running] = [0, 0, 0, 0, false];
  const follow = () => {
    atX += (x - atX) * 0.28;
    atY += (y - atY) * 0.28;
    ring.style.transform = `translate3d(${atX.toFixed(1)}px, ${atY.toFixed(1)}px, 0)`;
    running = Math.abs(x - atX) + Math.abs(y - atY) > 0.3;
    if (running) requestAnimationFrame(follow);
  };
  addEventListener(
    "pointermove",
    (event) => {
      if (event.pointerType !== "mouse") return;
      [x, y] = [event.clientX, event.clientY];
      const target = event.target.closest?.("[data-say], a, button, label, input");
      if (fixed === null) write(target?.dataset.say ?? "");
      const home = document.body.dataset.view === "home";
      if (!ring.classList.contains("on")) [atX, atY] = [x, y];
      ring.classList.toggle("on", home || fixed !== null);
      ring.classList.toggle("link", Boolean(target) && !target.dataset.say);
      ring.classList.toggle("flip", x > innerWidth - 220);
      const box = brand.getBoundingClientRect();
      const angle = Math.atan2(y - box.top - 20, x - box.left - 20);
      brand.style.setProperty("--ex", `${(Math.cos(angle) * 5).toFixed(1)}px`);
      brand.style.setProperty("--ey", `${(Math.sin(angle) * 2.4).toFixed(1)}px`);
      if (!running) (running = true), requestAnimationFrame(follow);
    },
    { passive: true },
  );
  document.documentElement.addEventListener("pointerleave", () => ring.classList.remove("on"));
}
setInterval(() => document.hidden || blink(), 5200);
