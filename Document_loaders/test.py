from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter 
splitter = CharacterTextSplitter(
    separator="",
    chunk_size= 10,
    chunk_overlap=3
)
data = TextLoader("Document_loaders/test.txt")

docs = data.load()
chunks = splitter.split_documents(docs)
print (chunks)