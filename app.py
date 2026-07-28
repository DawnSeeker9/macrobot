import os
import gradio as gr
from mistralai import Mistral

# Fetch the API key from Hugging Face Secrets
MISTRAL_API_KEY = os.environ.get("Mistral_Ai_Key")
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
                # Safe text extraction for newer Gradio structural format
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

# Custom Theme: White interface with Inter font and Green/Blue accents
macrobot_theme = gr.themes.Default(
    primary_hue="emerald",  # Pure green for primary action buttons
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"] # Using Inter Font
).set(
    body_background_fill="*white",             # Crisp white background
    block_background_fill="*white",            # Clean white blocks
    block_border_width="1px",
    block_border_color="#E5E5E7",
    block_radius="12px",
    button_primary_background_fill="*primary_600", # Green submit button
    button_primary_text_color="*white",
    slider_color="#007AFF"                     # Blue accent for internal sliders/toggles
)

# Custom CSS for specific Blue & Green UI enhancements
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
    font-weight: 700;
    letter-spacing: -0.022em;
    color: #007AFF; /* Electric Blue Header */
    margin-bottom: 8px;
}
.header-container p {
    font-size: 1.1rem;
    color: #34C759; /* Vibrant Green Subtitle */
    font-weight: 500;
}
#chatbot {
    border: 1.5px solid #007AFF !important; /* Electric Blue Chatbot Border */
    background-color: #FFFFFF !important;
    margin-bottom: 20px !important;
    border-radius: 12px !important;
}
/* Style user message bubbles with a subtle blue tint */
.user {
    background-color: #E8F4FF !important; 
    border-left: 4px solid #007AFF !important;
}
footer {
    display: none !important;
}
"""

with gr.Blocks(title="MacroBot") as demo:
    with gr.Column(elem_classes=["header-container"]):
        gr.Markdown("# MacroBot")
        gr.Markdown("Intelligent. Minimal. Simple.")
        
    gr.ChatInterface(
        fn=predict,
        chatbot=gr.Chatbot(show_label=False, elem_id="chatbot", height=500),
        textbox=gr.Textbox(placeholder="Ask MacroBot anything...", container=False, scale=9),
        submit_btn="Send"
    )

if __name__ == "__main__":
    demo.queue().launch(theme=macrobot_theme, css=custom_css)