
from langchain_core.prompts import PromptTemplate

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)

from langchain_core.output_parsers import StrOutputParser

from llm import load_llm


def create_rag_chain(vector_store):

    # 1. Load LLM
    llm = load_llm()

    # 2. Create Retriever
    retriever = vector_store.as_retriever(
       search_type="mmr",
       search_kwargs={
           "k": 4,
           "lambda_mult": 0.5
    }
    )

    # 3. Create Prompt Template
    prompt = PromptTemplate(
        template="""
        You are a helpful assistant.

        Answer ONLY from the provided context.
        If the context is insufficient, just say you don't know.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """,
        input_variables=["context", "question"]
    )

    # 4. Format Retrieved Documents
    def format_docs(retrieved_docs):

        context_text = "\n\n".join(
            doc.page_content for doc in retrieved_docs
        )

        return context_text

    # 5. Create Parallel Chain
    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })

    # 6. Create Main Chain
    parser = StrOutputParser()

    main_chain = (
        parallel_chain
        | prompt
        | llm
        | parser
    )

    return main_chain