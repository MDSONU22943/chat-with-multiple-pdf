import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter

from langchain.llms.base import LLM
from typing import Optional, List
from pydantic import BaseModel
from groq import Groq

# from langchain.embeddings import OpenAIEmbeddings
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import FAISS

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI

from htmlTemplates import css, bot_template, user_template

import os

# Load .env for local run
load_dotenv()

# Hybrid API key loader (Local .env OR Streamlit Secrets)
API_KEY = os.getenv("GROQ_API_KEY") or st.secrets["GROQ_API_KEY"]

# Groq client with API key
client = Groq(api_key=API_KEY)

# ✅ Custom LLM Wrapper for Groq API
class GroqLLM(LLM, BaseModel):
    model_name: str = "llama-3.1-8b-instant"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        # client = Groq()
        response = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=1,
            max_completion_tokens=1701,
            top_p=1,
            stream=False,  # Important: stream = False
            stop=stop
        )

        # Directly access the response
        return response.choices[0].message.content


    @property
    def _identifying_params(self):
        return {"model_name": self.model_name}

    @property
    def _llm_type(self):
        return "groq"
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text


def get_text_chunks(raw_text):
    test_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    chunks = test_splitter.split_text(raw_text)
    return chunks


def get_vectorestore(text_chunks):
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    # vectorstore.save_local("faiss_index")
    return vectorstore


def get_conversation_chain(vectorstore):
    # llm = ChatOpenAI()
    llm = GroqLLM()
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever = vectorstore.as_retriever(),
        memory=memory
    )

    return conversation_chain

def handle_userinput(user_question):
    response=st.session_state.conversation({"question":user_question})
    # st.write(response)
    st.session_state.chat_history=response["chat_history"]

    # Reverse the chat history to show newest first
    # reversed_history = st.session_state.chat_history[::-1]


    # for i, message in enumerate(reversed_history):
    #     if i%2==0:
    #         st.write(user_template.replace("{{MSG}}",message.content), unsafe_allow_html=True)
    #     else:
    #         st.write(bot_template.replace("{{MSG}}",message.content), unsafe_allow_html=True)

     # Create list of (user_message, bot_message) pairs
    pairs = []
    history = st.session_state.chat_history
    for i in range(0, len(history), 2):
        user_msg = history[i].content
        bot_msg = history[i + 1].content if i + 1 < len(history) else ""
        pairs.append((user_msg, bot_msg))

    # Reverse the list of pairs
    pairs = pairs[::-1]

    # Display in correct order: user message on top, bot message below
    for user_msg, bot_msg in pairs:
        st.write(user_template.replace("{{MSG}}", user_msg), unsafe_allow_html=True)
        st.write(bot_template.replace("{{MSG}}", bot_msg), unsafe_allow_html=True)









def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with multiple PDFs", page_icon=":books:")

    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    st.header("Chat with multiple PDFs :books:")


    # user_question=st.text_input("Ask a question about your documents:", key="question")
    # if user_question:
        # handle_userinput(user_question)
        # clear the input box after handling user question
        # st.session_state.question=""   

    # Using st.form to handle user input
    with st.form(key="question_form", clear_on_submit=True):
        user_question = st.text_input("Ask a question about your documents:")
        submit_button = st.form_submit_button(label="Send")

        if submit_button and user_question:
            handle_userinput(user_question)

    with st.sidebar:
        st.subheader("Your Documents")
        pdf_docs=st.file_uploader("Upload your PDFs here and click on 'Process'", accept_multiple_files=True)
        if st.button("Process"):
            with st.spinner("Processing"):

                # get pdf text
                raw_text = get_pdf_text(pdf_docs)
                # st.write(raw_text)

                # get the text chunks
                text_chunks = get_text_chunks(raw_text)
                # st.write(text_chunks)


                # create vector store
                vectorstore = get_vectorestore(text_chunks)
                # st.write(vectorstore)


                # create conversation chain
                st.session_state.conversation = get_conversation_chain(vectorstore)
    
    
    




if __name__ == "__main__":
    main()