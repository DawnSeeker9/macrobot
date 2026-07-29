import os
import gradio as gr
from mistralai import Mistral

with open("knowledge.txt","r",encoding="utf-8")as file
knowledge_base = file.read()
pritn(knowledge_base)
def preprocess_text(text):
  # Strip extra whitespace from the beginning and the end of the text
  cleaned_text = text.strip()

  # Split the cleaned_text by every newline character (\n)
  chunks = cleaned_text.split("\n")

  # Create an empty list to store cleaned chunks
  cleaned_chunks = []

  # Write your for-in loop below to clean each chunk and add it to the cleaned_chunks list
  for chunk in chunks:
    stripped_chunk = chunk.strip()
    cleaned_chunks.append(stripped_chunk)

  # Print cleaned_chunks
  print(cleaned_chunks)

  # Print the length of cleaned_chunks
  print(len(cleaned_chunks))

  # Return the cleaned_chunks
  return cleaned_chunks

# Call the preprocess_text function and store the result in a cleaned_chunks variable
cleaned_chunks = preprocess_text(knowledge_base)
# This is the same pattern from the Generative AI lesson! It uses the
# Inference Provider API to send your messages to an AI model and get
# a response back. Swap out the model below for a different one if
# Note: if this Space doesn't already have one, you'll need to add an
# HF_TOKEN secret in the Space's Settings tab for this to work
# (Settings -> Variables and secrets -> New secret).
# Load the pre-trained embedding model that converts text to vectors
model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(text_chunks):
  # Convert each text chunk into a vector embedding and store as a tensor
  chunk_embeddings = model.encode(text_chunks, convert_to_tensor=True) # Replace ... with the text_chunks list

  # Print the chunk embeddings
  print(chunk_embeddings)

  # Print the shape of chunk_embeddings
  print(chunk_embeddings.shape)

  # Return the chunk_embeddings
  return chunk_embeddings

# Call the create_embeddings function and store the result in a new chunk_embeddings variable
chunk_embeddings = create_embeddings(cleaned_chunks) # Complete this line

# Define a function to find the most relevant text chunks for a given query, chunk_embeddings, and text_chunks
def get_top_chunks(query, chunk_embeddings, text_chunks):
  # Convert the query text into a vector embedding
  query_embedding = model.encode(query, convert_to_tensor=True) # Complete this line

  # Normalize the query embedding to unit length for accurate similarity comparison
  query_embedding_normalized = query_embedding / query_embedding.norm()

  # Normalize all chunk embeddings to unit length for consistent comparison
  chunk_embeddings_normalized = chunk_embeddings / chunk_embeddings.norm(dim=1, keepdim=True)

  # Calculate cosine similarity between all chunks and the query using matrix multiplication
  similarities = torch.matmul(chunk_embeddings_normalized,query_embedding_normalized) # Complete this line

  # Print the similarities
  print(similarities)

  # Find the indices of the 3 chunks with highest similarity scores
  top_indices = torch.topk(similarities, k=3).indices

  # Print the top indices
  print(top_indices)

  # Create an empty list to store the most relevant chunks
  top_chunks = []

  # Loop through the top indices and retrieve the corresponding text chunks
  for i in top_indices:
    relevant_info = text_chunks[i]
    top_chunks.append(relevant_info)


  # Return the list of most relevant chunks
  return top_chunks


client = InferenceClient("Qwen/Qwen2.5-7B-Instruct")


def respond(message, history):
    rag_info = get_top_chunks(message, chunk_embeddings, cleaned_chunks)
    system_message=f"You are a friendly chatbot who uses {rag_info} to answer questions about Kode with Klossy."
    messages = [{"role": "system", "content": system_message}]

    if history:
        messages.extend(history)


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
            text_content = "".join(
                [block.get("text", "") for block in content if block.get("type") == "text"]
            )
        else:
            text_content = content
        messages.append({"role": msg.get("role", "user"), "content": text_content})

    history.append({"role": "assistant", "content": ""})

    try:
        for chunk in client.chat.stream(model="mistral-large-latest", messages=messages):
            token = (
                chunk.data.choices[0].delta.content
                if hasattr(chunk, "data")
                else chunk.choices[0].delta.content
            )
            if token:
                history[-1]["content"] += token
                yield history
    except Exception as e:
        history[-1]["content"] = f"Error: {str(e)}"
        yield history


# 1. Clean, minimalistic light theme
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

# 2. Minimalistic, responsive CSS — black on white, blue + green accents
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

/* Container: fluid on phones, capped and centered on large screens */
.gradio-container {
    max-width: 760px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 20px 16px !important;
    min-height: 100vh !important;
    display: flex;
    flex-direction: column;
}

/* Header */
.brand-title h1 {
    font-weight: 700 !important;
    color: var(--mb-black) !important;
    font-size: clamp(1.5rem, 4vw, 2.1rem) !important;
    letter-spacing: -0.02em;
    text-align: center;
    margin-bottom: 2px !important;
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
}

/* Chat canvas */
#chatbot {
    background: #f2f2f3 !important;
    border: 1px solid var(--mb-line) !important;
    border-radius: 20px !important;
    flex-grow: 1 !important;
    min-height: 55vh !important;
}

#chatbot .message {
    border-radius: 14px !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
    color: var(--mb-black) !important;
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

/* Input bar */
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
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

#input-container:focus-within {
    border-color: var(--mb-blue) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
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

/* Buttons */
button.primary {
    border-radius: 20px !important;
}

button.secondary {
    border-radius: 20px !important;
}

/* Footer tag */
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
}

footer { display: none !important; }

/* -------- Responsive breakpoints -------- */

/* Phones: compact, edge-to-edge, smaller type */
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

/* Tablets */
@media (min-width: 601px) and (max-width: 1024px) {
    .gradio-container {
        max-width: 680px !important;
    }
}

/* Large monitors: wider, roomier chat window */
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

with gr.Blocks(title="MacroBot", theme=macrobot_theme, css=custom_css) as demo:
    with gr.Column():
        gr.Markdown("# MacroBot", elem_classes=["brand-title"])
        gr.Markdown("Intelligent · Minimal · Core", elem_classes=["brand-subtitle"])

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
    demo.queue().launch()