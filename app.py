import os
import gradio as gr
from mistralai import Mistral

# ---------------------------------------------------------------------------
# Mistral client & Setup
# ---------------------------------------------------------------------------
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    raise ValueError("MISTRAL_API_KEY missing. Set it as a Secret in Space Settings.")

client = Mistral(api_key=MISTRAL_API_KEY)

# Define the missing system message
system_message = {"role": "system", "content": "You are MacroBot, an intelligent and minimal assistant."}


def user_msg(user_message, history):
    if not user_message.strip():
        return "", history
    # Append the user message and None for the bot's pending response
    return "", history + [[user_message, None]]


def bot_msg(history):
    if not history or history[-1][0] is None:
        return history

    user_message = history[-1][0]

    # Reconstruct the dict-style messages array for the Mistral API
    messages = [system_message]
    for user_text, bot_text in history[:-1]:
        if user_text:
            messages.append({"role": "user", "content": str(user_text)})
        if bot_text:
            messages.append({"role": "assistant", "content": str(bot_text)})
    
    # Append the latest user message
    messages.append({"role": "user", "content": str(user_message)})

    # Initialize the bot's response slot in the history tuple
    history[-1][1] = ""

    try:
        for chunk in client.chat.stream(model="mistral-large-latest", messages=messages):
            raw_delta = (
                chunk.data.choices[0].delta.content
                if hasattr(chunk, "data")
                else chunk.choices[0].delta.content
            )
            
            if raw_delta:
                history[-1][1] += str(raw_delta)
                yield history
    except Exception as e:
        history[-1][1] = f"I'm not sure I can answer that. Ask a medical professional for that advice.: {str(e)}"
        yield history


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
macrobot_theme = gr.themes.Default(
    primary_hue="blue",
    secondary_hue="emerald",
    neutral_hue="slate",
    font=[
        gr.themes.GoogleFont("Inter"),
        "-apple-system",
        "BlinkMacSystemFont",
        "sans-serif",
    ],
).set(
    body_background_fill="#ffffff",
    body_background_fill_dark="#ffffff",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_border_color="#e8e8ea",
    block_radius="16px",
    button_primary_background_fill="#2563eb",
    button_primary_background_fill_hover="#1d4ed8",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#f4f6f5",
    button_secondary_border_color="#e2e4e8",
    button_secondary_text_color="#111111",
)

custom_css = """
:root {
    --mb-black: #111111;
    --mb-gray: #6b7280;
    --mb-line: #e8e8ea;
    --mb-blue: #2563eb;
    --mb-green: #10b981;
}

* {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: var(--mb-black) !important;
}

body, .gradio-container {
    background: #ffffff !important;
}

body {
    overflow-x: hidden !important;
    position: relative;
}

/* Soft floating gradient blobs drifting behind everything */
body::before,
body::after {
    content: "";
    position: fixed;
    border-radius: 50%;
    filter: blur(50px);
    pointer-events: none;
    z-index: 0;
}

body::before {
    top: -12%;
    left: -12%;
    width: 42vw;
    height: 42vw;
    background: radial-gradient(circle, rgba(37, 99, 235, 0.16), transparent 70%);
    animation: floatBlobOne 20s ease-in-out infinite;
}

body::after {
    bottom: -16%;
    right: -12%;
    width: 46vw;
    height: 46vw;
    background: radial-gradient(circle, rgba(16, 185, 129, 0.16), transparent 70%);
    animation: floatBlobTwo 24s ease-in-out infinite;
}

@keyframes floatBlobOne {
    0%, 100% { transform: translate(0, 0) scale(1); }
    50% { transform: translate(50px, 70px) scale(1.12); }
}

@keyframes floatBlobTwo {
    0%, 100% { transform: translate(0, 0) scale(1); }
    50% { transform: translate(-40px, -50px) scale(1.15); }
}

@keyframes fadeInPage {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

.gradio-container {
    max-width: 760px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 20px 16px !important;
    min-height: 100vh !important;
    display: flex;
    flex-direction: column;
    position: relative;
    z-index: 1;
    animation: fadeInPage 0.6s ease both;
}

.brand-title h1 {
    font-weight: 700 !important;
    font-size: clamp(1.5rem, 4vw, 2.1rem) !important;
    letter-spacing: -0.02em;
    text-align: center;
    margin-bottom: 2px !important;
    background: linear-gradient(90deg, var(--mb-blue), var(--mb-green), var(--mb-blue)) !important;
    background-size: 200% auto !important;
    -webkit-background-clip: text !important;
    background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    color: transparent !important;
    animation: shimmerText 5s linear infinite;
}

@keyframes shimmerText {
    to { background-position: 200% center; }
}

/* Decorative gradient divider under the subtitle */
.glow-divider {
    height: 3px;
    width: 100%;
    max-width: 200px;
    margin: 0 auto 20px auto;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--mb-blue), var(--mb-green), var(--mb-blue));
    background-size: 200% auto;
    animation: shimmerText 4s linear infinite;
}

.brand-subtitle p {
    font-weight: 500 !important;
    font-size: 12px !important;
    color: var(--mb-black) !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    text-align: center;
    margin-bottom: 18px !important;
}

.brand-subtitle p::before {
    content: "";
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--mb-green);
    margin-right: 6px;
    vertical-align: middle;
    animation: pulseGlowGreen 2s ease-in-out infinite;
}

@keyframes pulseGlowGreen {
    0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }
    50% { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
}

@keyframes pulseGlowBlue {
    0%, 100% { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0.55); }
    50% { box-shadow: 0 0 0 6px rgba(37, 99, 235, 0); }
}

#chatbot {
    background: #f2f2f3 !important;
    border: 1px solid var(--mb-line) !important;
    border-radius: 20px !important;
    flex-grow: 1 !important;
    min-height: 55vh !important;
    animation: fadeInPage 0.7s ease both;
}

#chatbot .message {
    border-radius: 14px !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
    color: var(--mb-black) !important;
    animation: messageIn 0.35s ease both;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

#chatbot .message:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(17, 17, 17, 0.06);
}

@keyframes messageIn {
    from { opacity: 0; transform: translateY(10px) scale(0.98); }
    to { opacity: 1; transform: translateY(0) scale(1); }
}

#chatbot .user {
    background-color: #e4e5e7 !important;
    color: var(--mb-black) !important;
    border: 1px solid #d3d4d7 !important;
    border-left: 3px solid var(--mb-blue) !important;
}

#chatbot .bot {
    background-color: #ffffff !important;
    color: var(--mb-black) !important;
    border: 1px solid #dcdcde !important;
    border-left: 3px solid var(--mb-green) !important;
}

#input-container {
    border: 1.5px solid var(--mb-line) !important;
    border-radius: 26px !important;
    padding: 6px 14px !important;
    background: #ffffff !important;
    align-items: center !important;
    box-shadow: 0 2px 10px rgba(17, 17, 17, 0.04) !important;
    margin-top: 14px !important;
    position: sticky !important;
    bottom: 10px !important;
    z-index: 10;
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
    animation: fadeInPage 0.8s ease both;
}

#input-container:focus-within {
    border-color: var(--mb-blue) !important;
    box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.14) !important;
    transform: translateY(-1px);
    animation: focusPulse 1.6s ease-in-out infinite;
}

@keyframes focusPulse {
    0%, 100% { box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.14); }
    50% { box-shadow: 0 0 0 6px rgba(37, 99, 235, 0.08); }
}

#input-box textarea {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    color: var(--mb-black) !important;
    font-size: 15px !important;
}

#input-box textarea::placeholder {
    color: #111111 !important;
    opacity: 0.45;
}

button.primary {
    border-radius: 20px !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

button.primary:hover {
    transform: translateY(-2px) scale(1.03);
    box-shadow: 0 8px 18px rgba(37, 99, 235, 0.3) !important;
}

button.primary:active {
    transform: translateY(0) scale(0.97);
}

button.secondary {
    border-radius: 20px !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

button.secondary:hover {
    transform: translateY(-2px) scale(1.03);
    box-shadow: 0 6px 14px rgba(17, 17, 17, 0.08) !important;
}

button.secondary:active {
    transform: translateY(0) scale(0.97);
}

.system-tag span {
    font-weight: 500 !important;
    color: var(--mb-black) !important;
    font-size: 11px !important;
}

.system-tag span::before {
    content: "";
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--mb-blue);
    margin-right: 6px;
    vertical-align: middle;
    animation: pulseGlowBlue 2s ease-in-out infinite;
}

footer { display: none !important; }

@media (max-width: 600px) {
    .gradio-container {
        padding: 10px 8px !important;
        max-width: 100% !important;
    }
    #chatbot {
        min-height: 60vh !important;
        border-radius: 14px !important;
    }
    #chatbot .message {
        font-size: 14px !important;
    }
    .brand-title h1 {
        font-size: 1.5rem !important;
    }
    #input-container {
        padding: 4px 10px !important;
        bottom: 6px !important;
    }
}

@media (min-width: 601px) and (max-width: 1024px) {
    .gradio-container {
        max-width: 680px !important;
    }
}

@media (min-width: 1025px) {
    .gradio-container {
        max-width: 900px !important;
        padding-top: 32px !important;
    }
    #chatbot {
        min-height: 65vh !important;
    }
    #chatbot .message {
        font-size: 16px !important;
    }
}
"""

with gr.Blocks(title="MacroBot") as demo:
    with gr.Column():
        gr.Markdown("# MacroBot", elem_classes=["brand-title"])
        gr.Markdown("Intelligent · Minimal · Core", elem_classes=["brand-subtitle"])
        gr.HTML('<div class="glow-divider"></div>')

        # Type omitted here to ensure compatibility with older Gradio versions
        chatbot = gr.Chatbot(
            show_label=False,
            elem_id="chatbot",
            visible=True,
        )

        with gr.Row(elem_id="input-container"):
            textbox = gr.Textbox(
                placeholder="Ask MacroBot anything...",
                container=False,
                scale=9,
                lines=1,
                max_lines=5,
                elem_id="input-box",
            )
            submit_btn = gr.Button("Send", variant="primary", scale=1, min_width=70)

        with gr.Row():
            gr.Markdown("System model: Mistral Large", elem_classes=["system-tag"])
            clear_btn = gr.Button("Clear", variant="secondary", size="sm", scale=0)

    submit_event = textbox.submit(
        fn=user_msg,
        inputs=[textbox, chatbot],
        outputs=[textbox, chatbot],
        queue=False,
    ).then(
        fn=bot_msg,
        inputs=[chatbot],
        outputs=[chatbot],
        api_name="chat",  # Exposes endpoint for external API targets (e.g., SwiftUI)
    )

    submit_btn.click(
        fn=user_msg,
        inputs=[textbox, chatbot],
        outputs=[textbox, chatbot],
        queue=False,
    ).then(
        fn=bot_msg,
        inputs=[chatbot],
        outputs=[chatbot],
    )

    clear_btn.click(lambda: [], outputs=[chatbot], queue=False)

if __name__ == "__main__":
    demo.queue().launch(theme=macrobot_theme, css=custom_css)