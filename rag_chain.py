from langchain_openai import ChatOpenAI
from langchain_classic.prompts import ChatPromptTemplate
from langchain_classic.schema.runnable import RunnableLambda, RunnablePassthrough
from chromb_db import retrieve_from_chromadb
import os
from dotenv import load_dotenv

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(model_name="gpt-4", temperature=0)


prompt_template = ChatPromptTemplate.from_template("""
You are a question-answering assistant.
You must answer the question using ONLY the information provided in the context.
Do NOT use any external knowledge.
If the answer is not present in the context, say exactly:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer (only from context):
""")

retriever=RunnableLambda(
    lambda question:"\n".join(retrieve_from_chromadb(question))
)

rag_chain=(
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt_template
    | llm   
)