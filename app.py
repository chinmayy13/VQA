"""Web app: python app.py, then open http://127.0.0.1:7860"""

from __future__ import annotations

import argparse
import tempfile
from html import escape
from pathlib import Path

import gradio as gr

from vqa import VQA, ImageError, load_image
from vqa.report import inspect, to_html

SAMPLES = Path(__file__).parent / "sample_images"
VERDICTS = {  # verdict: (icon, label)
    "grounded": ("✓", "Uses the image"),
    "shaky": ("!", "Not sure"),
    "guess": ("?", "Probably a guess"),
}
CSS = """
.ans{padding:4px 2px}.ans h3{font-size:1.9rem;margin:0 0 .6rem;line-height:1.15}
.ans .row{display:grid;grid-template-columns:minmax(90px,30%) 1fr 48px;gap:10px;
align-items:center;margin:5px 0}
.ans .track{height:10px;border-radius:4px;background:var(--border-color-primary)}
.ans .fill{height:10px;border-radius:0 4px 4px 0;background:#2a78d6;min-width:2px}
.ans .num{text-align:right;font-variant-numeric:tabular-nums}
.ans .check{margin-top:14px;padding-top:12px;border-top:1px solid var(--border-color-primary)}
.ans .icon{display:inline-grid;place-items:center;width:22px;height:22px;border-radius:50%;
background:#666;color:#fff;font-weight:700;margin-right:6px}
.ans .icon.grounded{background:#006c10}
"""


def answer_html(answer, check=None) -> str:
    rows = "".join(
        f'<div class="row"><span>{escape(c.text)}</span>'
        f'<div class="track"><div class="fill" style="width:{c.probability:.1%}"></div></div>'
        f'<span class="num">{c.probability:.0%}</span></div>'
        for c in answer.candidates
    )
    html = f'<div class="ans"><h3>{escape(answer.text)}</h3>{rows}'
    if check:
        icon, label = VERDICTS[check.verdict]
        html += (
            f'<div class="check"><span class="icon {check.verdict}">{icon}</span><b>{label}.</b> '
            f"{escape(check.explanation)}<br>With no image it says "
            f"<b>{escape(check.blind_answer)}</b>. The image moved the probability of "
            f"<b>{escape(answer.text)}</b> from {check.blind_probability:.0%} to "
            f"{answer.confidence:.0%}.</div>"
        )
    return html + "</div>"


def build(vqa: VQA) -> gr.Blocks:
    def need(image, question=None):
        if image is None:
            raise gr.Error("Add an image first.")
        if question is not None and not question.strip():
            raise gr.Error("Type a question first.")
        try:
            return load_image(image)
        except ImageError as exc:
            raise gr.Error(str(exc)) from exc

    def fetch(url):
        try:
            return load_image(url, allow_private=False)
        except ImageError as exc:
            raise gr.Error(str(exc)) from exc

    def ask(image, question, checked, history):
        image = need(image, question)
        check = vqa.check(image, question) if checked else None
        answer = check.answer if check else vqa.ask(image, question)
        verdict = VERDICTS[check.verdict][1] if check else ""
        row = [answer.question, answer.text, f"{answer.confidence:.0%}", verdict]
        history = [row, *history]
        # The last two clear a heatmap that belongs to an earlier question.
        return answer_html(answer, check), history, history, None, ""

    def heatmap(image, question, progress=gr.Progress()):  # noqa: B008 (Gradio's convention)
        image = need(image, question)
        heat = vqa.heatmap(image, question, progress=lambda p: progress(p, "Covering regions"))
        if heat.localized:
            note = (
                f"The colored parts mattered most for **{heat.answer.text}**. Covering the "
                f"strongest one lowers its probability by {heat.max_drop * 100:.0f} points."
            )
        else:
            note = (
                f"Covering any one part barely changes **{heat.answer.text}** "
                f"(at most {max(heat.max_drop, 0) * 100:.0f} points), so nothing is highlighted."
            )
        return heat.overlay, note

    def compare(first, second, question):
        first, second = need(first, question), need(second, question)
        return answer_html(vqa.ask(first, question)), answer_html(vqa.ask(second, question))

    def report(image):
        image = need(image)
        findings = inspect(vqa, image)
        table = [
            [f.topic, f.check.answer.question, f.check.answer.text,
             f"{f.check.answer.confidence:.0%}", VERDICTS[f.check.verdict][1]]
            for f in findings
        ]  # fmt: skip
        path = Path(tempfile.mkdtemp()) / "image-report.html"
        path.write_text(to_html(image, findings), encoding="utf-8")
        return table, str(path)

    # What one person sees must not depend on another's session, so history is a gr.State.
    with gr.Blocks(title="Ask an image", analytics_enabled=False) as demo:
        gr.Markdown("# Ask an image\nAsk about a picture, and see if the answer came from it.")
        with gr.Tab("Ask"), gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Image", height=360)
                with gr.Row():
                    url = gr.Textbox(placeholder="or paste an image URL", show_label=False, scale=4)
                    fetch_button = gr.Button("Load", scale=1, min_width=70)
                question = gr.Textbox(label="Question", placeholder="what color is the cup?")
                checked = gr.Checkbox(True, label="Check whether the answer is a guess")
                with gr.Row():
                    ask_button = gr.Button("Ask", variant="primary")
                    heat_button = gr.Button("Show what mattered")
                gr.Examples(
                    [
                        [str(SAMPLES / "cat.png"), "what color are the eyes?"],
                        [str(SAMPLES / "coffee.png"), "is there a spoon?"],
                        [str(SAMPLES / "rocket.jpg"), "is it day or night?"],
                    ],
                    [image, question],
                )
            with gr.Column():
                result = gr.HTML(label="Answer")
                heat_image = gr.Image(label="What mattered", height=320, interactive=False)
                heat_note = gr.Markdown()
                history = gr.State([])
                log = gr.Dataframe(
                    headers=["Question", "Answer", "Confidence", "Check"],
                    label="Asked about this image",
                    interactive=False,
                    wrap=True,
                )
        with gr.Tab("Compare"):
            with gr.Row():
                first = gr.Image(type="pil", label="First image", height=300)
                second = gr.Image(type="pil", label="Second image", height=300)
            both = gr.Textbox(label="Question for both", placeholder="is it day or night?")
            compare_button = gr.Button("Compare", variant="primary")
            with gr.Row():
                first_result, second_result = gr.HTML(), gr.HTML()
        with gr.Tab("Report"):
            gr.Markdown(
                "Asks up to 11 questions about the image, with follow-ups based on earlier answers."
            )
            subject = gr.Image(type="pil", label="Image", height=300)
            report_button = gr.Button("Write the report", variant="primary")
            table = gr.Dataframe(
                headers=["Topic", "Question", "Answer", "Confidence", "Check"],
                interactive=False,
                wrap=True,
            )
            download = gr.File(label="Report to download")

        fetch_button.click(fetch, url, image)
        url.submit(fetch, url, image)
        ask_inputs = [image, question, checked, history]
        ask_outputs = [result, history, log, heat_image, heat_note]
        ask_button.click(ask, ask_inputs, ask_outputs)
        question.submit(ask, ask_inputs, ask_outputs)
        heat_button.click(heatmap, [image, question], [heat_image, heat_note])
        # Old answers would be misleading next to a new image.
        image.change(
            lambda: ("", None, "", [], []), None, [result, heat_image, heat_note, history, log]
        )
        compare_button.click(compare, [first, second, both], [first_result, second_result])
        report_button.click(report, subject, [table, download])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the web app.")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 allows other computers")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    demo = build(VQA.load(args.model, args.device))
    demo.launch(server_name=args.host, server_port=args.port, css=CSS)


if __name__ == "__main__":
    main()
