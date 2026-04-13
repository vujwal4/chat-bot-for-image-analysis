import streamlit as st
import base64

from langchain_aws import ChatBedrock
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationChain
from langchain_core.messages import HumanMessage

# -------------------- LLM SETUP --------------------
def chatbot():
    return ChatBedrock(
        credentials_profile_name="default",
        model_id="amazon.nova-lite-v1:0",  # ✅ Best for image
        model_kwargs={
            "temperature": 0.3,
            "top_p": 0.9,
            "max_tokens": 2000,
        },
    )

def chat_memory():
    llm = chatbot()
    return ConversationBufferMemory(llm=llm, max_token_limit=500)

# -------------------- CHAT FUNCTION --------------------
def chat_conversation(input_text, memory, image_b64=None, media_type=None):
    llm = chatbot()

    # ✅ MULTIMODAL (image + text)
    if image_b64:
        message = HumanMessage(
            content=[
                {"type": "text", "text": input_text},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,  # dynamic type
                        "data": image_b64,         # ✅ base64 string
                    },
                },
            ]
        )

        response = llm.invoke([message])
        return response.content

    # ✅ TEXT ONLY
    else:
        chain = ConversationChain(llm=llm, memory=memory, verbose=True)
        return chain.predict(input=input_text)

# -------------------- STREAMLIT UI --------------------
st.set_page_config(page_title="Multimodal Chatbot", layout="wide")
st.title("🤖 Multimodal Chatbot (Text + Image)")

# Session state
if "chats" not in st.session_state:
    st.session_state.chats = {}

if "current_chat" not in st.session_state:
    st.session_state.current_chat = None

if "memories" not in st.session_state:
    st.session_state.memories = {}

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## 💬 Chats")

    if st.button("➕ New Chat", use_container_width=True):
        chat_id = f"Chat {len(st.session_state.chats) + 1}"
        st.session_state.chats[chat_id] = []
        st.session_state.memories[chat_id] = chat_memory()
        st.session_state.current_chat = chat_id
        st.rerun()

    st.markdown("---")

    for chat_id in st.session_state.chats:
        if st.button(chat_id, use_container_width=True):
            st.session_state.current_chat = chat_id
            st.rerun()

# Default chat
if not st.session_state.chats:
    chat_id = "Chat 1"
    st.session_state.chats[chat_id] = []
    st.session_state.memories[chat_id] = chat_memory()
    st.session_state.current_chat = chat_id

# Active chat
chat_id = st.session_state.current_chat
chat_history = st.session_state.chats[chat_id]
memory = st.session_state.memories[chat_id]

# ---------------- Display Chat ----------------
for msg in chat_history:
    with st.chat_message(msg["role"]):
        if "text" in msg:
            st.markdown(msg["text"])
        if "image" in msg:
            st.image(msg["image"], use_container_width=True)

# ---------------- Input Section ----------------
uploaded_file = st.file_uploader("📎 Upload Image", type=["png", "jpg", "jpeg"])
input_text = st.chat_input("Type your message...")

# ---------------- Handle Input ----------------
if input_text or uploaded_file:

    # Show text
    if input_text:
        chat_history.append({"role": "user", "text": input_text})
        with st.chat_message("user"):
            st.markdown(input_text)

    # Show image
    if uploaded_file:
        chat_history.append({"role": "user", "image": uploaded_file})
        with st.chat_message("user"):
            st.image(uploaded_file, caption="Uploaded Image")

    # ✅ Convert image to base64 STRING (FIXED)
    if uploaded_file:
        image_b64 = base64.b64encode(uploaded_file.read()).decode("utf-8")
        media_type = uploaded_file.type
    else:
        image_b64 = None
        media_type = None

    # Default prompt if only image
    if not input_text:
        input_text = "Describe this image"

    # Get response
    response = chat_conversation(
        input_text=input_text,
        memory=memory,
        image_b64=image_b64,
        media_type=media_type
    )

    # Store assistant response
    chat_history.append({"role": "assistant", "text": response})

    with st.chat_message("assistant"):
        st.markdown(response)