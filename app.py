from html import escape
from pathlib import Path

import gradio as gr

from src.ranker import CommentRanker


LANGUAGES = {"English": "en", "Persian": "fa"}
EXAMPLES = Path(__file__).parent / "examples"

CSS = """
html { scrollbar-gutter: stable; }
.gradio-container { max-width: 1150px !important; margin-inline: auto; }
#intro { padding: 24px 0 12px; }
#comments textarea { unicode-bidi: plaintext; text-align: start; }
#results-title { margin: 0; padding: 12px 14px; font-size: 1rem; font-weight: 600; }
#results { height: 440px; overflow-y: auto; scrollbar-gutter: stable; }
#results table { width: 100%; table-layout: fixed; border-collapse: collapse; }
#results th, #results td { padding: 10px; border-bottom: 1px solid var(--border-color-primary); }
#results th { position: sticky; top: 0; background: var(--background-fill-secondary); }
#results th:first-child { width: 4rem; }
#results th:last-child { width: clamp(6rem, 23%, 9rem); }
#results td { text-align: center; font-variant-numeric: tabular-nums; }
#results td:nth-child(2) { text-align: start; overflow-wrap: anywhere; }
#results .score { font-weight: 600; }
#results .score::after {
    content: "";
    display: block;
    height: 6px;
    margin-top: 6px;
    border-radius: 6px;
    background: linear-gradient(90deg, #4f46e5, #818cf8) left / var(--fill) 100% no-repeat,
                rgba(129, 140, 248, 0.18);
}
"""


def load_sample(language):
    path = EXAMPLES / f"sample_{LANGUAGES[language]}.txt"
    return path.read_text(encoding="utf-8").strip()


def submit_comments(text, language):
    comments = [line.strip() for line in text.splitlines() if line.strip()]
    if not comments:
        raise gr.Error("Enter a comment or load a sample first.")

    try:
        ranked = CommentRanker(LANGUAGES[language]).rank(comments)
    except ValueError as error:
        if "empty vocabulary" in str(error):
            raise gr.Error("No words to rank. Check the language and comments.") from error
        raise

    top_score = ranked[0][1]
    rows = []
    for rank, (comment, score) in enumerate(ranked, start=1):
        percent = 100 * score / top_score if top_score else 0
        rows.append(
            f'<tr><td>{rank}</td><td dir="auto">{escape(comment)}</td>'
            f'<td class="score" style="--fill: {percent:.2f}%" '
            f'title="{percent:.1f}% of the highest score">{score:.5f}</td></tr>'
        )
    return "".join(rows)


with gr.Blocks(title="Comment Informativeness Ranker") as demo:
    gr.Markdown(
        "# Comment Informativeness Ranker\n"
        "Compare comments using TF-IDF. Each bar shows the score relative to the highest score in this list.",
        elem_id="intro",
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=2):
            language = gr.Radio(list(LANGUAGES), value="English", label="Language")
            comments = gr.Textbox(
                label="Comments",
                placeholder="Enter one comment per line",
                lines=10,
                max_lines=10,
                elem_id="comments",
            )
            with gr.Row():
                sample = gr.Button("Load sample")
                clear = gr.ClearButton(value="Clear")
            submit = gr.Button("Rank comments", variant="primary")

        with gr.Column(scale=3):
            results = gr.HTML(
                value="",
                label="Ranked comments",
                show_label=False,
                container=True,
                apply_default_css=False,
                html_template="""
                    <h2 id="results-title">Ranked comments</h2>
                    <div id="results">
                        <table aria-labelledby="results-title">
                            <thead><tr><th>Rank</th><th>Comment</th><th>Score</th></tr></thead>
                            <tbody>${value || ""}</tbody>
                        </table>
                    </div>
                """,
            )

    clear.add([comments, results])
    sample.click(load_sample, language, comments)
    submit.click(submit_comments, [comments, language], results)


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo"), css=CSS, footer_links=[])
