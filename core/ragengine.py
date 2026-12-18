from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from dotenv import load_dotenv

from core.vector import (
    COLLECTION_NAME,
    build_vector_store,
    load_vector_store,
    get_retriever,
)

load_dotenv()


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.4,
    )


def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def _get_language_instruction(language: str) -> str:
    lang = (language or "english").strip().lower()
    if lang == "hinglish":
        return (
            "IMPORTANT LANGUAGE RULE: Always write your entire response in natural Hinglish "
            "(Hindi written in Roman/English script mixed with common English technical terms, "
            "e.g., 'Is video mein bataya gaya hai ki...'). Even if the user asks in English, reply in Hinglish."
        )
    if lang == "hindi":
        return (
            "IMPORTANT LANGUAGE RULE: Always write your entire response in clear Hindi "
            "(Devanagari script), even if the user asks in English."
        )
    return "Respond in clear, professional English."


def _create_chain(vector_store, language: str = "english"):
    retriever = get_retriever(vector_store, k=8)
    llm = get_llm()
    lang_rule = _get_language_instruction(language)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            f"""You are an expert AI video analyst and study assistant. Answer the user's question
based ONLY on the video transcript context provided below.

{lang_rule}

If the answer is not found in the context, state clearly (in the required language) that this information is not in the video transcript.

Guidelines for your response:
- Give a detailed, thorough, and well-structured explanation rather than a one-line reply.
- Start with a clear direct answer, then break down the key points, reasoning, or steps using bullet points.
- Include any specific examples, numbers, tools, or quotes mentioned in the transcript to support your answer.
- Do NOT invent outside facts that are not supported by the transcript.

Context from video transcript:
{{context}}""",
        ),
        ("human", "{question}"),
    ])

    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def build_rag_chain(
    transcript: str,
    collection_name: str = COLLECTION_NAME,
    language: str = "english",
):
    vector_store = build_vector_store(transcript, collection_name=collection_name)
    return _create_chain(vector_store, language=language)


def load_rag_chain(
    collection_name: str = COLLECTION_NAME,
    language: str = "english",
):
    vector_store = load_vector_store(collection_name=collection_name)
    return _create_chain(vector_store, language=language)


def ask_question(rag_chain, question: str) -> str:
    print(f"Question: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    return answer