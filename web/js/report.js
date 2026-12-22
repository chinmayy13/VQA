// A single HTML file with the photos inside it, so it can be sent to someone as is.
import { el } from "./dom.js";
import { explain, label } from "./entry.js";

const STYLE = `body{font:17px/1.55 system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 20px;
color:#15191c;background:#fff}img{max-width:100%;border-radius:3px}h1{font-size:2rem;margin:0 0 20px}
section{border-top:1px solid #cdd5d2;padding:16px 0}h2{font-size:1rem;font-weight:500;color:#56605e;margin:0}
.a{font-size:1.6rem;font-weight:750;margin:2px 0}p{margin:4px 0}small{color:#56605e}`;

async function inline(photo) {
  const reply = await fetch(`/api/photos/${photo.id}`);
  const blob = reply.ok ? await reply.blob() : photo.blob;
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

export async function save(photos, entries) {
  const doc = document.implementation.createHTMLDocument("What the photo shows");
  doc.head.append(el("style", { textContent: STYLE }));
  doc.head.prepend(el("meta", { charset: "utf-8" }));
  doc.body.append(el("h1", { textContent: "What the photo shows" }));
  const name = (photo) => (photos.length > 1 ? `Photo ${photos.indexOf(photo) + 1}: ` : "");
  for (const photo of photos) {
    if (photos.length > 1) doc.body.append(el("p", { textContent: name(photo).slice(0, -2) }));
    doc.body.append(el("img", { src: await inline(photo), alt: "" }));
  }
  for (const entry of entries) {
    const done = entry.replies.filter((r) => r.check);
    if (!done.length) continue;
    const section = el("section", {}, el("h2", { textContent: `${entry.number}. ${entry.question}` }));
    for (const reply of done)
      section.append(
        el("p", { className: "a", textContent: name(reply.photo) + reply.answer.answer }),
        el("p", {}, el("b", { textContent: `${label(reply.check)}. ` }), explain(reply.answer, reply.check)),
      );
    doc.body.append(section);
  }
  doc.body.append(el("small", { textContent: "Answered by an AI model, which can be wrong." }));
  const file = new Blob([`<!doctype html>\n${doc.documentElement.outerHTML}`], { type: "text/html" });
  const link = el("a", { href: URL.createObjectURL(file), download: "photo-report.html" });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}
