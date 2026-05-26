import gradio as gr
from transformers import pipeline

# Load summarization pipeline
summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

# Function to generate summary
def summarize_article(article, max_len, min_len):
    if not article.strip():
        return "Please enter an article."

    summary = summarizer(
        article,
        max_length=max_len,
        min_length=min_len,
        do_sample=False
    )

    return summary[0]["summary_text"]

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("# AI Article Summarizer")
    gr.Markdown(
        "Summarize long articles using Hugging Face Transformers and Gradio."
    )

    article_input = gr.Textbox(
        lines=15,
        placeholder="Paste your article here...",
        label="Article Input"
    )

    max_length = gr.Slider(
        minimum=50,
        maximum=300,
        value=120,
        step=10,
        label="Max Summary Length"
    )

    min_length = gr.Slider(
        minimum=20,
        maximum=100,
        value=40,
        step=5,
        label="Min Summary Length"
    )

    summarize_button = gr.Button("Summarize")

    summary_output = gr.Textbox(
        lines=8,
        label="Generated Summary"
    )

    summarize_button.click(
        fn=summarize_article,
        inputs=[article_input, max_length, min_length],
        outputs=summary_output
    )

# Launch app
demo.launch()