from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(top_k_results=2, lang="en")

query = "Why Virat Kohli is considered GOAT"
docs = retriever.invoke(query)

for i, doc in enumerate(docs):
    print("------------------------------------------------")
    print(f"Document {i+1}:\n{doc.page_content}\n")
    