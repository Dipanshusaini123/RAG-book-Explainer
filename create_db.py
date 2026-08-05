# load
# chunks
# embedding
# store in chroma
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
load_dotenv()

data = PyPDFLoader("Document_loaders/Hands-On-Large-Language-Models.pdf")
docs = data.load()
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap  =200
)
chunk = splitter.split_documents(docs)

embedding_model = MistralAIEmbeddings(model= "mistral-embed")
vectorstore = Chroma.from_documents(
    documents=chunk,
    embedding=embedding_model,
    persist_directory="Chroma_for_main"
)
