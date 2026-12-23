// The same rules as vqa/text.py, for the version of the site that runs without a server.

const NUMBERS = new Map(
  "zero one two three four five six seven eight nine ten eleven twelve".split(" ").map((word, i) => [word, String(i)]),
);
NUMBERS.set("none", "0");
const ARTICLES = new Set(["a", "an", "the"]);
const words = (text) => text.split(/\s+/).filter(Boolean);

/** Reduce an answer to a comparable form ("Two." and "2" become the same). */
export function normalize(answer) {
  const text = answer
    .toLowerCase()
    .replace(/(?<=\d),(?=\d)/g, "")
    .replace(/(?<!\d)\.|\.(?!\d)/g, " ")
    .replace(/[^\p{L}\p{N}_\s.]/gu, " ");
  return words(text)
    .filter((word) => !ARTICLES.has(word))
    .map((word) => NUMBERS.get(word) ?? word)
    .join(" ");
}

/** Lower-case, collapse whitespace and end with a question mark. */
export function cleanQuestion(question) {
  const text = words(question).join(" ").toLowerCase().replace(/[?.! ]+$/, "");
  if (!text) throw new Error("The question is empty.");
  return `${text}?`;
}

// The first pattern that matches is used.
const RULES = [
  [
    /^how many (?<x>.+?) (?:are|is) (?:there|visible|shown)(?<rest>.*)$/,
    ({ x, rest }) => [`what is the number of ${x}${rest}?`, `how many ${x} can you see${rest}?`],
  ],
  [
    /^(?:is|are) there (?<x>(?:an?|any|some) .+)$/,
    ({ x }) => [`can you see ${x}?`, `does the picture show ${x}?`],
  ],
  [
    /^what colou?r (?<be>is|are) (?<x>.+)$/,
    ({ be, x }) => [`what is the color of ${x}?`, `${x} ${be} what color?`],
  ],
  [
    /^what (?<be>is|are) (?<x>.+) doing$/,
    ({ be, x }) => [`what activity ${be} ${x} doing?`, `what ${be} ${x} doing in this picture?`],
  ],
  [
    /^where (?<be>is|are) (?<x>.+)$/,
    ({ be, x }) => [`what is the location of ${x}?`, `in what place ${be} ${x}?`],
  ],
];

/** Two rewordings of a question that should have the same answer. */
export function paraphrase(question) {
  const q = cleanQuestion(question);
  for (const [pattern, rewrite] of RULES) {
    const match = q.slice(0, -1).match(pattern);
    if (match) return rewrite(match.groups);
  }
  return [`in this picture, ${q}`, `look at the image. ${q}`];
}
