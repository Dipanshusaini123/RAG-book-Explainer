from langchain_community.document_loaders import WebBaseLoader
url = "https://www.ibm.com/think/ai-agents?lnk=thinkhphub1us"
data = WebBaseLoader(url)
docs = data.load()
print (docs[0])