import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="Study Assistant")
st.title("Context-Aware Study Assistant")
st.write("Upload a study document (PDF), and I will answer questions strictly based on its content.")

api_key = st.text_input("Enter your Gemini API Key:", type="password")

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key
    
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash") 
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    uploaded_file = st.file_uploader("Upload your PDF material", type=["pdf"])
    
    if uploaded_file is not None:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getvalue())
            
        with st.spinner("Chunking data and creating vector embeddings..."):
            loader = PyPDFLoader("temp.pdf")
            docs = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(docs)
            
            vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            
            system_prompt = (
                "You are an intelligent study assistant. "
                "Use the following pieces of retrieved context to answer the question. "
                "If the answer isn't in the context, strictly say 'I cannot find this in the provided study material.' "
                "Keep the answer concise.\n\n"
                "{context}"
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}"),
            ])
            
            question_answer_chain = create_stuff_documents_chain(llm, prompt)
            rag_chain = create_retrieval_chain(retriever, question_answer_chain)
            st.success("Database ready! Ask away.")
            
            if "messages" not in st.session_state:
                st.session_state.messages = []
                
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    
            user_input = st.chat_input("Ask a question about the document...")
            
            if user_input:
                st.session_state.messages.append({"role": "user", "content": user_input})
                with st.chat_message("user"):
                    st.markdown(user_input)
                    
                with st.chat_message("assistant"):
                    response = rag_chain.invoke({"input": user_input})
                    answer = response["answer"]
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
