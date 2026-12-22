# Visual Question Answering (VQA) with Deep Learning

Ask a question about an image and get an answer, plus a check on whether the answer came from the image or was a guess.

The project uses **BLIP** (Bootstrapping Language-Image Pre-training), a vision-language transformer, through PyTorch and Hugging Face Transformers.

![The web app answering a question about a photo](docs/app.jpg)

## The guess check

VQA models often answer from habit. Shown a blank gray picture and asked "how many eyes can you see?", the BLIP model used here says "2". Shown the sample photo of a cat, it also says "2", so the answer alone does not tell you whether it looked.

The guess check asks again in two ways:

1. **Without the image.** The model gets a plain gray picture. If the same answer is still about as likely, the photo did not matter.
2. **In other words.** "Is there a spoon?" becomes "can you see a spoon?". If the answer changes, it was not stable.

| Verdict | Meaning |
|---|---|
| `grounded` | The image raised the answer's probability, and rewording did not change the answer |
| `shaky` | Low confidence, or a different answer after rewording |
| `guess` | About as likely without the image |

## Features

- Ask about local images or image URLs, with several ranked answers and their probabilities
- Check whether an answer is a guess
- See which part of the image the answer depended on
- Ask the same question about two images
- Write an HTML report on an image, with follow-up questions based on earlier answers
- Use it from the command line, a web app or Python
- Measure accuracy on your own questions, with and without the image

## Quick start

Needs Python 3.10 or newer. The first run downloads the model (about 1.5 GB). A GPU is optional.

```bash
git clone https://github.com/chinmayy13/VQA
cd VQA
pip install -r requirements.txt
python vqa_demo.py
```

### Web app

```bash
python app.py
```

Then open http://127.0.0.1:7860.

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

Add `--json` for output that other programs can read. `python vqa_demo.py --help` lists every option.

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

### Docker

```bash
docker build -t vqa .
docker run -p 7860:7860 -v vqa-models:/models vqa
```

## Results

Measured with `Salesforce/blip-vqa-base`. "Without the image" is the score from the gray picture, so it shows how much can be guessed.

| Test | Questions | Accuracy | Without the image |
|---|---:|---:|---:|
| Three sample photos | 12 | 100% | 42% |
| Drawn scenes, all | 77 | 66% | 31% |
| Drawn scenes: color | 17 | 100% | 6% |
| Drawn scenes: yes/no | 40 | 82% | 50% |
| Drawn scenes: count | 20 | 5% | 15% |

The photo set is small and easy, so treat it as a check that everything works. The drawn scenes are colored shapes on a plain background, unlike the photos BLIP was trained on. The model counted correctly in only 1 of 20 scenes. It also says "yes" too easily: it found all 20 shapes that were there, but said "yes" to 7 of 20 that were not.

Accuracy by verdict, on the drawn scenes:

| Verdict | Questions | Accuracy |
|---|---:|---:|
| `grounded` | 55 | 87% |
| `guess` | 3 | 100% |
| `shaky` | 19 | 0% |

Every `shaky` answer was wrong, but all 19 were counting questions, so this only shows that the check catches counting mistakes. It missed the 7 false "yes" answers and marked them all `grounded`.

To repeat this:

```bash
python -m vqa.evaluate sample_images/questions.json
python -m vqa.scenes --out scenes --count 20 --seed 1
python -m vqa.evaluate scenes/questions.json
```

To test your own images, write a `questions.json` in the same format as the one in `sample_images`.

## How it works

1. A vision transformer turns the image into a grid of features. These are kept, so further questions about the same image are faster.
2. A text encoder reads the question while attending to those features.
3. A decoder searches for likely answers. Each one is then scored exactly, and different spellings ("2" and "two") are added together. The confidence shown is the probability that the model gives that answer.
4. For the heatmap, part of the image is covered with gray and the answer is scored again, at 49 positions. The parts that lower the probability most stay in color. If nothing lowers it by at least 10 points, nothing is highlighted.

![The spoon stays in color because the answer depended on it](docs/heatmap.jpg)

*"Is there a spoon?" Covering the spoon lowers the probability of "yes" by 42 points.*

## Project structure

```
vqa_demo.py          command line
app.py               web app
vqa/
  backend.py         the only file that uses BLIP
  engine.py          asking, checking, heatmaps
  images.py          loading files and URLs safely
  text.py            comparing answers, rewording questions
  report.py          the image report
  evaluate.py        measuring accuracy
  scenes.py          drawing test scenes with known answers
sample_images/       three photos and 12 questions
tests/               run without downloading the model
```

To use a different model, write a class with the three methods in `backend.py` (`encode`, `propose`, `score`) and pass it to `VQA(...)`. The larger BLIP model needs no code: `--model Salesforce/blip-vqa-capfilt-large`.

## Limits

- A `grounded` answer can still be wrong. The verdict only says that the answer depended on the image.
- Counting is unreliable.
- The verdict thresholds in `engine.py` are rules of thumb. The confidence is the model's own probability and is not calibrated.
- Answers are a few words long, and questions should be in English.
- A heatmap runs the model 49 times. That took about 30 seconds on a 4-core CPU.
- The web app has no login. It listens only on your own computer unless you pass `--host 0.0.0.0`. It refuses URLs that point to private networks, but put it behind a server that handles logins before opening it to the internet.

## Ideas for next steps

- Fine-tune on one subject, such as product photos or plant diseases, and use `evaluate.py` to show the change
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

The tests use a tiny untrained BLIP network and a simple stand-in, so they finish in under 20 seconds.

## Credits

- Model: [Salesforce/blip-vqa-base](https://huggingface.co/Salesforce/blip-vqa-base), from [BLIP (Li et al., 2022)](https://arxiv.org/abs/2201.12086)
- Photos, from the [scikit-image](https://github.com/scikit-image/scikit-image) sample data: cat by Stefan van der Walt (CC0), coffee by Rachel Michetti, courtesy of Pikolo Espresso Bar (CC0), rocket by SpaceX (public domain)
