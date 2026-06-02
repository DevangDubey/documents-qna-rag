import langchain_community
import json
import os
import sys
import boto3
import faiss
import streamlit as st


from langchain_community.embeddings import BedrockEmbeddings
from langchain_community.llms.bedrock import Bedrock

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader

from langchain_community.vectorstores import FAISS


from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA

bedrock = boto3.client(service_name="bedrock-runtime")
bedrock_embeddings = BedrockEmbeddings(model_id="amazon.titan-embed-text-v2.0", client=bedrock)

# Data Ingestion

def data_ingestion():
    loader = PyPDFDirectoryLoader("data")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    docs = text_splitter.split_documents(documents)
    return docs

def get_vector_store(docs):
    vectorstore_faiss = FAISS.from_documents(docs, bedrock_embeddings)
    vectorstore_faiss.save_local('faiss_index')

def fet_claude_llm():
    llm = Bedrock(model_id="anthropic.claude-v3-sonnet-20240229-v1:0", client=bedrock)
    return llm

prompt_template = """
Human: us the given document as the context and to provide information about user question 
from the provided document. If you don't know the answer or unable to find any answer
from the given context then simply say you are not able to find answer, don't give any random answers
<context>
{context}
</context>

question: {question}

Assistant: """

prompt = PromptTemplate(
    input_variables = ["context","question"],
    template = prompt_template
)

def get_response_llm(llm,vectorstore_faiss,query):
    qa = RetrievalQA.from_chain_type(
        llm = llm,
        chain_type = "stuff",
        retriever = vectorstore_faiss.as_retriever(
            search_type="similarity",
            search_kwargs={"k":3}
        ),
        return_source_documents = True,
        chain_type_kwargs={"prompt":prompt},
    )

    answer = qa({'query':query})
    return answer['result']
    
def main():
    st.set_page_config("Ask Docs")
    st.header("Ask Document using Amazon Bedrock")
    
    user_question = st.text_input("Enter your query")

    with st.sidebar:
        st.title("Update or create vector store")

        if st.button("vector update"):
            with st.spinner("Processing....."):
                docs = data_ingestion()
                get_vector_store(docs)
                st.success("Done")


    if st.button("claude output"):
        with st.spinner("processing....."):
            faiss_index = FAISS.load_local("faiss_index", bedrock_embeddings)
            llm = fet_claude_llm()
            st.write(get_response_llm(llm,faiss_index,user_question))
            st.success("Done")
        

if __name__ == "__main__":
    main()