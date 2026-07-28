import os
import gradio as gr
from mistralai import Mistral

# Fetch the API key from Hugging Face Secrets
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    raise ValueError("Mistral_Ai_Key not set. Add it as a Secret in Space Settings.")

# Initialize client using the secure environment variable
client = Mistral(api_key=MISTRAL_API_KEY)

def predict(message, history):
    response = ""
    try:
        messages = []
        for msg in history:
            if isinstance(msg, dict):
                content = msg.get("content", "")
                # Gradio 6 sends content as a list of blocks, extract text safely
                if isinstance(content, list):
                    text_content = "".join([block.get("text", "") for block in content if block.get("type") == "text"])
                else:
                    text_content = content
                messages.append({"role": msg.get("role", "user"), "content": text_content})
            elif isinstance(msg, (list, tuple)):  
                # Legacy fallback support
                messages.append({"role": "user", "content": msg[0]})
                messages.append({"role": "assistant", "content": msg[1]})
        
        messages.append({"role": "user", "content": message})
        
        # Stream the response
        for chunk in client.chat.stream(model="mistral-large-latest", messages=messages):
            if hasattr(chunk, 'data'):
                token = chunk.data.choices[0].delta.content
            else:
                token = chunk.choices[0].delta.content
            if token:
                response += token
                yield response
    except Exception as e:
        yield f"Error: {str(e)}"

# Custom Apple-esque Theme
apple_theme = gr.themes.Default(
    primary_hue="neutral",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("SF Pro Display"), "Inter", "sans-serif"]
).set(
    body_background_fill="*neutral_50",
    block_background_fill="*white",
    block_border_width="1px",
    block_border_color="*neutral_200",
    block_radius="12px",
    button_primary_background_fill="*neutral_900",
    button_primary_text_color="*white"
)

# Custom CSS
custom_css = """
.gradio-container {
    max-width: 800px !important;
    margin: 40px auto !important;
    padding: 20px !important;
}
.header-container {
    text-align: center;
    margin-bottom: 32px;
}
.header-container h1 {
    font-size: 2.5rem;
    font-weight: 600;
    letter-spacing: -0.022em;
    color: #1D1D1F;
    margin-bottom: 8px;
}
.header-container p {
    font-size: 1.1rem;
    color: #86868B;
    font-weight: 400;
}
#chatbot {
    border: 1px solid #E5E5E7 !important;
    background-color: #FFFFFF !important;
    margin-bottom: 20px !important;
}
footer {
    display: none !important;
}
"""

# Theme and CSS removed from gr.Blocks constructor
with gr.Blocks(title="MacroBot") as demo:
    with gr.Column(elem_classes=["header-container"]):
        gr.Markdown("# MacroBot")
        gr.Markdown("Intelligent. Minimal. Simple.")
        
    gr.ChatInterface(
        fn=predict,
        chatbot=gr.Chatbot(show_label=False, elem_id="chatbot", height=500), # type="messages" removed
        textbox=gr.Textbox(placeholder="Ask MacroBot anything...", container=False, scale=9),
        submit_btn=gr.Button("Send", variant="primary"),
        clear_btn=None,
        undo_btn=None,
        retry_btn=None
    )

if __name__ == "__main__":
    # Theme and CSS configurations passed here instead
    demo.queue().launch(theme=apple_theme, css=custom_css)