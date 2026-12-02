"""Gradio demo: check any answer against its sources, or chat with a verified RAG bot.

    python app.py                                  # HHEM verifier, threshold 0.5
    python app.py --config configs/verifier.json   # your calibrated / fine-tuned verifier

Other programs can call it through Gradio's API (pip install gradio_client):
    Client("http://127.0.0.1:7860").predict(sources, answer, api_name="/verify")
"""
import argparse

import gradio as gr

from halludet.verifier import Verifier, VerifierConfig

EXAMPLE_SOURCE = ("The Eiffel Tower in Paris was completed in 1889 for the World's Fair. It is 330 "
                  "metres tall and was designed by the engineering company of Gustave Eiffel. About "
                  "7 million people visit it every year.")
EXAMPLE_ANSWER = ("The Eiffel Tower was finished in 1889 for the World's Fair. It is 530 metres tall. "
                  "It was designed by Gustave Eiffel's company and was painted gold in 2010.")


def highlighted(sentences):
    return [(s["text"] + " ", None if s["supported"] else f"unsupported ({s['score']:.2f})")
            for s in sentences]


def table(sentences):
    return [[s["text"], round(s["score"], 3), "yes" if s["supported"] else "NO", s["evidence"][:300]]
            for s in sentences]


def build(verifier):
    bot = {}

    def verify(sources, answer):
        result = verifier.verify(sources, answer)
        verdict = "✅ All sentences are supported." if result["supported"] else \
            "⚠️ Some sentences are not found in the sources."
        return highlighted(result["sentences"]), verdict, table(result["sentences"])

    def chat(question, policy):
        if "rag" not in bot:  # load the generator and corpus on first use only
            from halludet.rag import Generator, RAGBot, Retriever, load_mini_wikipedia
            bot["rag"] = RAGBot(Retriever(load_mini_wikipedia()), Generator(), verifier)
        rag = bot["rag"]
        rag.policy = policy
        r = rag.ask(question)
        notes = {"accepted": "✅ Answer verified against the sources.",
                 "regenerated": "🔁 The first answer had unsupported sentences; regenerated once and it now passes.",
                 "highlighted": "⚠️ Still unsupported after one retry; unsupported sentences are highlighted.",
                 "removed": "✂️ Still unsupported after one retry; unsupported sentences were removed."}
        shown = [s for s in r["sentences"] if s["supported"]] if r["action"] == "removed" else r["sentences"]
        sources = "\n\n".join(f"**Source {i + 1}.** {p}" for i, p in enumerate(r["passages"]))
        return (highlighted(shown), f"{notes[r['action']]}  ({r['seconds']:.1f} s)",
                r["first_answer"], sources)

    colors = {"unsupported": "red"}
    with gr.Blocks(title="Hallucination Detector") as demo:
        gr.Markdown("# Hallucination Detector\nChecks each sentence of an answer against its source "
                    "documents. Red means *not found in the sources*, which is not always the same as false.")
        with gr.Tab("Check an answer"):
            sources = gr.Textbox(label="Source documents", lines=8, value=EXAMPLE_SOURCE)
            answer = gr.Textbox(label="Answer to check", lines=4, value=EXAMPLE_ANSWER)
            go = gr.Button("Check", variant="primary")
            out = gr.HighlightedText(label="Result", color_map=colors, combine_adjacent=False)
            verdict = gr.Markdown()
            details = gr.Dataframe(headers=["sentence", "score", "supported", "best evidence"], wrap=True)
            go.click(verify, [sources, answer], [out, verdict, details], api_name="verify")
        with gr.Tab("Chat with sources"):
            gr.Markdown("Answers questions from a small Wikipedia corpus with a 0.5B-parameter model "
                        "(first question downloads it, about 1 GB). Every answer is verified before it's shown.")
            question = gr.Textbox(label="Question", value="Who was the sixteenth President of the United States?")
            policy = gr.Radio(["highlight", "remove"], value="highlight", label="If still unsupported after one retry")
            ask = gr.Button("Ask", variant="primary")
            reply = gr.HighlightedText(label="Verified answer", color_map=colors, combine_adjacent=False)
            status = gr.Markdown()
            with gr.Accordion("First (unverified) answer", open=False):
                first = gr.Markdown()
            with gr.Accordion("Retrieved sources", open=False):
                src = gr.Markdown()
            ask.click(chat, [question, policy], [reply, status, first, src], api_name="chat")
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", help="verifier config JSON")
    p.add_argument("--share", action="store_true", help="create a temporary public link")
    a = p.parse_args()
    config = VerifierConfig.load(a.config) if a.config else VerifierConfig()
    build(Verifier(config)).launch(share=a.share)
