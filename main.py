from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = MistralAIEmbeddings(model= "mistral-embed")
vector_store = Chroma(
    persist_directory="Chroma_for_main",
    embedding_function= embedding_model
)
retreiver = vector_store.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k" :4,
        "fetch_k" :10,
        "lambda_mult" : 0.5
    }
)
llm = ChatMistralAI(model = "mistral-small-2506")


# propmpt template
prompt =ChatPromptTemplate.from_messages(
    [
        ("system", """
        you are a helpful ai assistant . you only use provided context to answer the question.
        if the answer is not present in context , say: i could not find answer in the document
        
        """),
        ("human", 
        """
        context: {context}
        Question: {question}

        """)
    ]
)

print("Rag system activated")
print("press 0 to exit")
while True:
    query = input("you:")
    if query=="0":
        break
    docs= retreiver.invoke(query)
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    final_prompt = prompt.invoke({
        "context": context,
        "question": query})
    response= llm.invoke(final_prompt)
    print(f"\nAI:{response.content}")
    
    
