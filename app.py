import os
import gradio as gr
from mistralai import Mistral

# Fetch the API key from Hugging Face Secrets
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    raise ValueError("Mistral_Ai_Key not set. Add it as a Secret in Space Settings.")

# Initialize client using the secure environment variable
client = Mistral(api_key=MISTRAL_API_KEY)

def user_msg(user_message, history):
    # Filter out empty submissions
    if not user_message.strip():
        return "", history
    # Append the user message to the conversation history
    return "", history + [{"role": "user", "content": user_message}]

def bot_msg(history):
    if not history or history[-1]["role"] != "user":
        return history

    messages = []
    # Parse the history securely for the Mistral API
    for msg in history:
        content = msg.get("content", "")
        if isinstance(content, list):
            text_content = "".join([block.get("text", "") for block in content if block.get("type") == "text"])
        else:
            text_content = content
        messages.append({"role": msg.get("role", "user"), "content": text_content})
    
    # Set up the assistant's response placeholder
    history.append({"role": "assistant", "content": ""})
    
    try:
        # Stream the response from Mistral
        for chunk in client.chat.stream(model="mistral-large-latest", messages=messages):
            if hasattr(chunk, 'data'):
                token = chunk.data.choices[0].delta.content
            else:
                token = chunk.choices[0].delta.content
            if token:
                history[-1]["content"] += token
                yield history
    except Exception as e:
        history[-1]["content"] = f"Error: {str(e)}"
        yield history

# Custom Theme: White base interface, Inter font, Green/Blue accents
macrobot_theme = gr.themes.Default(
    primary_hue="emerald",  # Vibrant green accent
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"]
).set(
    body_background_fill="*white",
    block_background_fill="*white",
    block_border_width="1px",
    block_border_color="#E5E5E7",
    block_radius="16px",
    button_primary_background_fill="#34C759", # Clean green for primary buttons
    button_primary_text_color="*white",
    button_secondary_background_fill="#F2F2F7",
    button_secondary_text_color="#1D1D1F"
)

# Custom CSS for the premium input area and layout
custom_css = """
.gradio-container {
    max-width: 850px !important;
    margin: 40px auto !important;
    padding: 20px !important;
}
.header-container {
    text-align: center;
    margin-bottom: 24px;
}
.header-container h1 {
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #007AFF; /* Modern Electric Blue Header */
    margin-bottom: 6px;
}
.header-container p {
    font-size: 1.1rem;
    color: #34C759; /* Vibrant Green Subtitle */
    font-weight: 500;
}
#chatbot {
    border: 1px solid #E5E5E7 !important;
    background-color: #FFFFFF !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.03) !important;
    margin-bottom: 16px !important;
}
/* Style the new input bar container row */
#input-container {
    border: 1.5px solid #007AFF !important; /* Blue boundary highlight for the input area */
    border-radius: 24px !important;
    padding: 6px 12px !important;
    background-color: #FFFFFF !important;
    align-items: center !important;
}
/* Clean up the text input box itself */
#input-box textarea {
    border: none !important;
    box-shadow: none !important;
    padding-left: 8px !important;
    background: transparent !important;
    font-size: 1rem !important;
}
footer {
    display: none !important;
}
"""

with gr.Blocks(title="MacroBot") as demo:
    # Header Section
    with gr.Column(elem_classes=["header-container"]):
        gr.Markdown("# MacroBot")
        gr.Markdown("Intelligent. Minimal. Simple.")
        
    # The Chat Display
    chatbot = gr.Chatbot(
        show_label=False, 
        elem_id="chatbot", 
        height=550,
        avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=MacroBot")
    )
    
    # The New Modern Input Area
    with gr.Row(elem_id="input-container"):
        textbox = gr.Textbox(
            placeholder="Message MacroBot...",
            container=False,
            scale=8,
            lines=1,
            max_lines=6,  # Automatically expands upwards if typing long paragraphs
            elem_id="input-box"
        )
        submit_btn = gr.Button("Send", variant="primary", scale=1, min_width=80)

    # Secondary Controls Row
    with gr.Row():
        # Fixed line: Used an HTML span tag for clean text styling instead of elem_styles
        gr.Markdown("<span style='color: #86868B; font-size: 0.85rem;'>⚡ Powered by Mistral AI</span>")
        clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary", size="sm", scale=0)

    # Logic to tie actions together
    # 1. When hitting 'Enter' in the text box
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
    
    # 2. When clicking the 'Send' button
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

    # 3. When clicking the 'Clear Chat' button
    clear_btn.click(lambda: [], outputs=[chatbot], queue=False)

if __name__ == "__main__":
    demo.queue().launch(theme=macrobot_theme, css=custom_css)