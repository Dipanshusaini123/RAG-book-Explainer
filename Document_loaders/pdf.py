from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
data = PyPDFLoader("Document_loaders/Dipanshu_report.pdf")


docs= data.load()
print(len(docs))
splitter = TokenTextSplitter(
    chunk_size = 100,
    chunk_overlap = 10
    
)

chunk = splitter.split_documents(docs)
print(chunk[1].page_content)
