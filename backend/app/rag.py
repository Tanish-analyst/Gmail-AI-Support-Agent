from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

def load_retriever():
    embeddings = OpenAIEmbeddings()

    vectorstore = FAISS.load_local(
        folder_path="app/mamaearth_vectors",
        embeddings=embeddings,
        index_name="index",
        allow_dangerous_deserialization=True,
    )

    return vectorstore.as_retriever(search_kwargs={"k": 2})

retriever = load_retriever()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

retrieve_docs = RunnableLambda(retriever.invoke)

prompt = ChatPromptTemplate.from_template(
    """
You are a Mamaearth customer support assistant.

Use the context below to answer the question accurately.

{context}

Question: {question}
"""
)

rag_chain = (
    {"context": retrieve_docs | format_docs, "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI(model="gpt-3.5-turbo")
    | StrOutputParser()
)