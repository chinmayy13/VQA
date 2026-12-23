# Visual Question Answering (VQA) with Deep Learning

**Eyewitness** is a website where you ask questions about a photo. It answers, then tells you whether the answer came from the photo or was a guess.

**Live demo:** [chinmayy13.github.io/VQA](https://chinmayy13.github.io/VQA/). The model runs in your browser, so the first photo downloads it once (272 MB with a graphics card, 445 MB without) and your photos stay on your device.

It runs on BLIP (Bootstrapping Language-Image Pre-training), a vision-language transformer, with a fine-tuned adapter that makes it better at counting and at telling whether something is in the photo.

![The start page, with questions that can be dragged onto a photo](docs/start.jpg)

![The website after answering a question, with a marker on the part of the photo that decided it](docs/app.jpg)

## The guess check

A VQA model can answer from habit. Shown a blank gray picture and asked "what is in the cup?", the model used here says "coffee". Shown the sample photo of a cup of coffee, it also says "coffee", so the answer alone does not tell you whether it looked.

The guess check asks again in two ways:

1. Without the image: the model gets a plain gray picture. If the same answer is still about as likely, the photo did not matter.
2. In other words: "is there a spoon?" becomes "can you see a spoon?", for example. If the answer changes, the verdict is "Not sure".

| On the website | In the code | Meaning |
|---|---|---|
| Saw it | `grounded` | The image raised the answer's probability by at least 15 points, and rewording did not change the answer |
| Not sure | `shaky` | Low confidence, or a different answer after rewording |
| Guessing | `guess` | About as likely without the image |

## Features

- Move a cover over a photo yourself and watch the answer change. The start page has this for three questions, recorded from the model, so it works while the model is still loading
- Ask about photos from your computer (iPhone HEIC files included), a link, or the clipboard
- See which part of the photo decided an answer, with a numbered marker on it. Point at any other spot to see what covering it did
- Ask about two photos at once
- Let the site ask the basic questions for you, with follow-ups based on earlier answers
- Save the photo, questions and answers as one HTML file
- Find any action or ask a question from the search box (`/` or Ctrl+K, Cmd+K on a Mac)
- Use it on a phone, in light or dark mode, or from the keyboard alone. Animations are off if your system asks for less motion

## Quick start

Needs Python 3.10 or newer. The first run downloads the model (about 1.5 GB). A GPU is optional, and Apple silicon Macs use theirs automatically.

```bash
git clone https://github.com/chinmayy13/VQA
cd VQA
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860. The page opens at once and shows when the model is ready.

### Command line

```bash
# Ask, and check whether the answer is a guess
python vqa_demo.py -i sample_images/coffee.png -q "is there a spoon?" --check

# Use a URL, and ask questions one after another
python vqa_demo.py -i https://example.com/photo.jpg

# Compare two images
python vqa_demo.py -i sample_images/cat.png --compare sample_images/rocket.jpg -q "is it day or night?"

# Save a picture of what mattered, and a full report
python vqa_demo.py -i sample_images/coffee.png -q "is there a spoon?" --heatmap spoon.png --report report.html
```

Add `--json` for output that other programs can read, or `--original` to skip the fine-tuning. `python vqa_demo.py --help` lists every option.

### Python

```python
from vqa import VQA, load_image

vqa = VQA.load()
image = load_image("sample_images/coffee.png")

answer = vqa.ask(image, "what is in the cup?")
print(answer.text, answer.confidence)

check = vqa.check(image, "is there a spoon?")
print(check.verdict, check.explanation)

vqa.heatmap(image, "is there a spoon?").overlay.save("spoon.png")
```

### Putting it online

There are two ways, and both use the same pages.

**Without a server.** The model runs in the visitor's browser, so any static host will do, and photos never leave the visitor's device. After every push to `main` that passes the tests, GitHub builds this version, asks it a question in a real browser, and publishes it at https://chinmayy13.github.io/VQA/. The `publish` workflow on the `gh-pages` branch does the last step, because GitHub lets only that branch publish this site. To build it yourself:

```bash
pip install -r requirements-site.txt
python tools/build_site.py site
python -m http.server --directory site
```

The first photo downloads the model, and the browser keeps it for later visits. There are two versions, because the small one is slow without a graphics card. Both were compared with the full model on 865 of the test questions described below:

| Model | Runs on | Download | Right answers |
|---|---|---|---|
| Full, 32 bits per number | the server version | | 82.9% |
| 8 bits | visitors' processors | 445 MB | 83.2% |
| 4 bits | visitors' graphics cards | 272 MB | 82.2% |

On a 4-core processor, an answer took about 2 seconds, the guess check 4 more, and finding the evidence nearly 2 minutes.

**With a server.** Visitors download nothing, but the host needs about 3 GB of memory:

```bash
docker build -t vqa .
docker run -p 7860:7860 -v vqa-models:/models vqa
```

## Fine-tuning

On 20 drawn scenes, the original model got 1 of 20 counts right and said "yes" to 7 of 20 shapes that were not there. The adapter in `adapters/` was trained on counting and on whether something is there. These scores are from pictures that were not used for training:

| Kind of question | Questions | Original | Fine-tuned |
|---|---:|---:|---:|
| Counting in photos (TallyQA) | 572 | 69.9% | 74.0% |
| Counting, off by one allowed | 572 | 91.4% | 93.2% |
| Is an object there? (POPE) | 1,000 | 85.9% | 87.7% |
| POPE, object is there | 417 | 81.5% | 84.7% |
| POPE, object is missing | 583 | 89.0% | 89.9% |
| General questions (VQAv2) | 400 | 77.2% | 78.2% |
| Drawn shapes | 231 | 66.7% | 94.8% |

The gains on real photos are modest. The large one is on drawn shapes, and the training included other drawings made by the same script.

General questions were tested because training on two skills can damage the others. They stayed about the same: up one point here, down about one point on the validation questions (77.2% to 76.3%). BLIP was itself trained on VQAv2, so expect lower general scores on new questions.

Training setup:

- Only LoRA adapters in the text layers are trained: 2.4 million numbers next to 361 million, in a 4.7 MB file.
- The image encoder is frozen, so each photo is encoded once. Training then took about 45 minutes on a 4-core CPU.
- On general questions the model is trained to keep the original model's answers. In a first attempt without this, they fell from 78% to 69% on the validation questions.
- Training photos that also appear in the test set are found by image fingerprint and removed.
- The checkpoint and the strength of the adapter were chosen on separate validation questions.

To repeat it, or to start from it with your own data:

```bash
pip install -r requirements-dev.txt
python -m training.finetune prepare
python -m training.finetune train
python -m training.finetune tune
python -m training.finetune test
```

## Guess check results

On 20 drawn scenes with 77 questions (seed 1, not used for training), by verdict:

| Verdict | Original: questions | Original: accuracy | Fine-tuned: questions | Fine-tuned: accuracy |
|---|---:|---:|---:|---:|
| `grounded` | 55 | 87% | 69 | 97% |
| `guess` | 3 | 100% | 3 | 100% |
| `shaky` | 19 | 0% | 5 | 80% |
| All | 77 | 66% | 77 | 96% |

For the original model, `shaky` caught 19 of its 26 mistakes. The fine-tuned model makes only 3 mistakes here, too few to say how well the check works on it.

To repeat this, or to test your own images with a `questions.json` in the same format:

```bash
python -m vqa.evaluate sample_images/questions.json
python -m vqa.scenes --out scenes --count 20 --seed 1
python -m vqa.evaluate scenes/questions.json
```

## How it works

1. A vision transformer turns the image into a grid of features. These are kept, so further questions about the same image are faster.
2. A text encoder reads the question while attending to those features.
3. A decoder searches for likely answers. Each one is then scored exactly, and different spellings ("2" and "two") are added together. The confidence shown is the probability that the model gives that answer.
4. To find the evidence, part of the image is covered with gray and the answer is scored again, at 49 positions. The parts that lower the probability most stay in color. If nothing lowers it by at least 10 points, nothing is highlighted.

![The spoon stays in color because the answer depended on it](docs/heatmap.jpg)

*"Is there a spoon?" Covering the spoon lowers the probability of "yes" by 64 points.*

## Project structure

```
app.py               web server: pages, uploads, streaming answers
web/                 the website: plain HTML, CSS and JavaScript, no build step
web/js/local/        the model and the guess check in JavaScript, for that version
vqa_demo.py          command line
vqa/
  backend.py         the only file that uses BLIP
  engine.py          asking, checking, finding the evidence
  images.py          loading files and links safely
  text.py            comparing answers, rewording questions
  report.py          the basic questions and their follow-ups
  evaluate.py        measuring accuracy
  scenes.py          drawing test scenes with known answers
tools/record_demo.py records the answers shown on the start page
tools/build_site.py  builds the version without a server
tools/check_site.cjs asks that version a question in a browser
training/            fine-tuning: data, training, choosing the strength, testing
adapters/            the result of the fine-tuning
sample_images/       three photos and 12 questions
tests/               run without downloading the model
```

To use a different model, write a class with the three methods in `backend.py` (`encode`, `propose`, `score`) and pass it to `VQA(...)`. The larger BLIP model needs no code: `--model Salesforce/blip-vqa-capfilt-large`.

## Limits

- A `grounded` answer can still be wrong. The verdict only says that the answer depended on the image.
- About one count in four is wrong on real photos, usually by one.
- The verdict thresholds in `engine.py` are rules of thumb. The confidence is the model's own probability and is not calibrated.
- Answers are a few words long, and questions should be in English.
- Finding the evidence runs the model 49 times. On a 4-core CPU, that took about 30 seconds with a server and nearly 2 minutes in a browser.
- With a server, the website has no login and no limit per visitor. It runs one model call at a time, and turns people away when eight requests are already waiting.
- Only your own computer can open the website unless you pass `--host 0.0.0.0`. Links to private networks are refused.
- With a server, photos stay in its memory for up to an hour and are never written to disk.

## Ideas for next steps

- Fine-tune on one subject, such as product photos or plant diseases, by adding a data source to `training/data.py`
- Answer "I don't know" for `shaky` and `guess`, and measure how accuracy changes as fewer questions are answered
- Add an object detector for counting, and send "how many" questions to it
- Add voice input and output for people with low vision. The guess check matters more there, because the listener cannot see that an answer is wrong
- Search a photo folder by question, such as "which of these have a dog?"

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

After changing the model or the sample photos, run `python tools/record_demo.py` to record the start page's answers again. It takes a few minutes.

The tests use a tiny untrained BLIP network and a simple stand-in, so they finish in under 20 seconds.

## Credits

- Typefaces: [Bricolage Grotesque](https://github.com/ateliertriay/bricolage) and [Geist](https://github.com/vercel/geist-font) (SIL Open Font License)
- Training data: [TallyQA](https://huggingface.co/datasets/vikhyatk/tallyqa-test), [POPE](https://huggingface.co/datasets/lmms-lab-encoder/POPE) and [VQAv2](https://huggingface.co/datasets/merve/vqav2-small)
- Model: [Salesforce/blip-vqa-base](https://huggingface.co/Salesforce/blip-vqa-base), from [BLIP (Li et al., 2022)](https://arxiv.org/abs/2201.12086)
- Photos, from the [scikit-image](https://github.com/scikit-image/scikit-image) sample data: cat by Stefan van der Walt (CC0), coffee by Rachel Michetti, courtesy of Pikolo Espresso Bar (CC0), rocket by SpaceX (public domain)
