// Splits text into the word pieces that the model was trained on (BERT, lower case).

const PUNCTUATION = /[!-/:-@[-`{-~\p{P}]/u;
const LONGEST_WORD = 100;
// Joining pieces leaves spaces before these.
const JOINED = [" .", " ?", " !", " ,", " n't", " 'm", " 's", " 've", " 're"];

export class Tokenizer {
  /** `vocabulary` is a list of word pieces. Their positions are the numbers the model uses. */
  constructor(vocabulary) {
    this.pieces = vocabulary;
    this.numbers = new Map(vocabulary.map((piece, i) => [piece, i]));
  }

  encode(text) {
    const body = this.split(text).flatMap((word) => this.cut(word));
    return ["[CLS]", ...body, "[SEP]"].map((piece) => this.numbers.get(piece));
  }

  split(text) {
    return text
      .replace(/[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]/g, " $& ")
      .toLowerCase()
      .normalize("NFD")
      .replace(/\p{Mn}/gu, "")
      .replace(/[^\S ]/g, " ")
      .replace(/[\p{Cc}\p{Cf}\ufffd]/gu, "")
      .replace(new RegExp(PUNCTUATION, "gu"), " $& ")
      .split(/\s+/)
      .filter(Boolean);
  }

  /** The longest known piece first, then the longest that continues it. */
  cut(word) {
    if (word.length > LONGEST_WORD) return ["[UNK]"];
    const pieces = [];
    for (let start = 0; start < word.length; ) {
      let end = word.length;
      const candidate = () => (start ? "##" : "") + word.slice(start, end);
      while (end > start && !this.numbers.has(candidate())) end--;
      if (end === start) return ["[UNK]"];
      pieces.push(candidate());
      start = end;
    }
    return pieces;
  }

  decode(numbers) {
    const pieces = numbers.map((n) => this.pieces[n]).filter((piece) => piece && !/^\[.*\]$/.test(piece));
    let text = pieces.join(" ").replaceAll(" ##", "");
    for (const end of JOINED) text = text.replaceAll(end, end.slice(1));
    return text.trim();
  }
}
