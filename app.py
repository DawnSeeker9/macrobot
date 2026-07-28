import os
import gradio as gr
from mistralai import Mistral

# Secure API hook from Hugging Face Secrets
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    raise ValueError("Mistral_Ai_Key missing. Set it as a Secret in Space Settings.")

client = Mistral(api_key=MISTRAL_API_KEY)

def user_msg(user_message, history):
    if not user_message.strip():
        return "", history
    return "", history + [{"role": "user", "content": user_message}]

def bot_msg(history):
    if not history or history[-1]["role"] != "user":
        return history

    messages = []
    for msg in history:
        content = msg.get("content", "")
        if isinstance(content, list):
            text_content = "".join([block.get("text", "") for block in content if block.get("type") == "text"])
        else:
            text_content = content
        messages.append({"role": msg.get("role", "user"), "content": text_content})
    
    history.append({"role": "assistant", "content": ""})
    
    try:
        for chunk in client.chat.stream(model="mistral-large-latest", messages=messages):
            token = chunk.data.choices[0].delta.content if hasattr(chunk, 'data') else chunk.choices[0].delta.content
            if token:
                history[-1]["content"] += token
                yield history
    except Exception as e:
        history[-1]["content"] = f"Error: {str(e)}"
        yield history

# 1. Exact Theme mapping from the website UI
macrobot_gemini_theme = gr.themes.Default(
    primary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"]
).set(
    body_background_fill="#161c2c",        # Core deep dark cream-navy palette
    block_background_fill="#212840",       # Card container background
    block_border_width="1px",
    block_border_color="rgba(240,230,210,0.10)",
    block_radius="20px",
    button_primary_background_fill="#7c9bff",  # Website signature soft blue
    button_primary_text_color="#161c2c",
    button_secondary_background_fill="#28345c",
    button_secondary_text_color="#f0e6d2"
)

# 2. Advanced Responsive CSS mimicking the site's animations and Gemini's layout
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,600;0,700;1,500&family=JetBrains+Mono:wght@400;500&display=swap');

/* Main Container Optimization for Mobile/Web Viewports */
.gradio-container {
    max-width: 800px !important;
    margin: 0 auto !important;
    padding: 12px !important;
    min-height: 100vh !important;
    display: flex;
    flex-direction: column;
    background-image: 
        radial-gradient(circle at 12% 8%, rgba(59,91,219,0.07), transparent 40%),
        radial-gradient(circle at 90% 15%, rgba(59,91,219,0.06), transparent 45%) !important;
}

/* Typography Overrides */
.brand-title h1 {
    font-family: 'Fraunces', serif !important;
    font-weight: 700 !important;
    color: #f0e6d2 !important;
    font-size: clamp(2rem, 5vw, 3rem) !important;
    text-align: center;
    margin-bottom: 2px !important;
}
.brand-subtitle p {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    color: #b9c4e0 !important;
    letter-spacing: .05em;
    text-transform: uppercase;
    text-align: center;
    margin-bottom: 16px !important;
}

/* Gemini-inspired Clean Borderless Chat Canvas */
#chatbot {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    flex-grow: 1 !important;
}
#chatbot .message {
    border-radius: 18px !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
}

/* Specific bubble adjustments for dark mode uniformity */
#chatbot .user {
    background-color: #28345c !important;
    color: #f0e6d2 !important;
    border: 1px solid rgba(240,230,210,0.12) !important;
}
#chatbot .bot {
    background-color: #212840 !important;
    color: #f0e6d2 !important;
    border: 1px solid rgba(240,230,210,0.08) !important;
}

/* Gemini Floating Bottom Input Bar Setup */
#input-container {
    border: 1.5px solid rgba(240,230,210,0.14) !important;
    border-radius: 30px !important;
    padding: 6px 14px !important;
    background: #212840 !important;
    align-items: center !important;
    box-shadow: 0 8px 24px rgba(0,0,0,0.3) !important;
    margin-top: auto !important;
    position: sticky !important;
    bottom: 10px !important;
    z-index: 10;
}
#input-container:focus-within {
    border-color: #7c9bff !important;
    animation: waveGlow 1.6s ease-in-out infinite;
}

#input-box textarea {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    color: #f0e6d2 !important;
    font-size: 15px !important;
}

/* Brand Button Glow Keyframe directly from target source website */
@keyframes waveGlow {
    0% { box-shadow: 0 0 0 0 rgba(124,155,255,0.4), 0 0 12px rgba(59,91,219,0.2); }
    50% { box-shadow: 0 0 0 6px rgba(124,155,255,0.1), 0 0 20px rgba(124,155,255,0.3); }
    100% { box-shadow: 0 0 0 0 rgba(124,155,255,0.4), 0 0 12px rgba(59,91,219,0.2); }
}

/* Fine-tuning Tag Label Footer */
.system-tag span {
    font-family: 'JetBrains Mono', monospace !important;
    color: #b9c4e0 !important;
    font-size: 11px !important;
    opacity: 0.7;
}

/* Responsive Overrides for Compact Mobile Views */
@media (max-width: 600px) {
    .gradio-container {
        padding: 8px !important;
    }
    #input-container {
        bottom: 5px !important;
        padding: 4px 10px !important;
    }
}
footer { display: none !important; }
"""

with gr.Blocks(title="MacroBot", theme=macrobot_gemini_theme, css=custom_css) as demo:
    # Sticky Header Layout
    with gr.Column():
        gr.Markdown("# MacroBot", elem_classes=["brand-title"])
        gr.Markdown("INTELLIGENT · MINIMAL · CORE", elem_classes=["brand-subtitle"])
        
    # High Chat Window Area
    chatbot = gr.Chatbot(
        show_label=False, 
        elem_id="chatbot",
        visible=True
    )
    
    # Pill-shaped Gemini Action Dock Layout
    with gr.Row(elem_id="input-container"):
        textbox = gr.Textbox(
            placeholder="Ask MacroBot anything...",
            container=False,
            scale=9,
            lines=1,
            max_lines=5,
            elem_id="input-box"
        )
        submit_btn = gr.Button("Send", variant="primary", scale=1, min_width=70)

    # Subtext Control Bar
    with gr.Row():
        gr.Markdown("⚡ SYSTEM MODEL: MISTRAL LARGE", elem_classes=["system-tag"])
        clear_btn = gr.Button("🗑️ CLEAR", variant="secondary", size="sm", scale=0)

    # Functional Event Interlocking Execution
    submit_event = textbox.submit(
        fn=user_msg, 
        inputs=[textbox, chatbot], 
        outputs=[textbox, chatbot], 
        queue=False
    ).then(
        fn=bot_msg, 
        inputs=[chatbot], 
        outputs=[chatbot]
    )
    
    submit_btn.click(
        fn=user_msg, 
        inputs=[textbox, chatbot], 
        outputs=[textbox, chatbot], 
        queue=False
    ).then(
        fn=bot_msg, 
        inputs=[chatbot], 
        outputs=[chatbot]
    )

    clear_btn.click(lambda: [], outputs=[chatbot], queue=False)

if __name__ == "__main__":
    demo.queue().launch()