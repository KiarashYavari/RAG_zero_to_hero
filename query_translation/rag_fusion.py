    #               User Question
    #                     |
    #                     v
    #              Gemini LLM
    #                     |
    #            Generate 4 Queries
    #                     |
    #       +-------------+-------------+
    #       |             |             |
    #       v             v             v
    #    Query 1       Query 2       Query 3      Query 4
    #       |             |             |             |
    #       v             v             v             v
    #    ChromaDB      ChromaDB      ChromaDB      ChromaDB
    #       |             |             |             |
    #       v             v             v             v
    #     Docs 1        Docs 2        Docs 3        Docs 4
    #       |             |             |             |
    #       +-------------+-------------+-------------+
    #                     |
    #                     v
    #           Reciprocal Rank Fusion
    #                     |
    #                     v
    #            Reranked Documents
    #                     |
    #                     v
    #             RAG Prompt + Gemini
    #                     |
    #                     v
    #               Final Answer
    
"""
    Multi-Query Retrieval focuses on finding documents from multiple perspectives.

    RAG-Fusion takes those retrieved documents and ranks them according to their positions across the different result lists.

    A document that consistently appears near the top of multiple searches receives a higher score.
"""
import config
import tiktoken
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import WebBaseLoader
import bs4
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.load import dumps, loads
from operator import itemgetter

# Load Documents
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            # We are instructing BeautifulSoup to parse elements matching any
            # of these three HTML classes, along with their nested content.
            class_=("post-content", "post-title", "post-header")
        )
    ),
)

blog_docs = loader.load()

# Split
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=300, 
    chunk_overlap=50)

# Make splits
splits = text_splitter.split_documents(blog_docs)


embd = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embd
)

# initialize the retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4} # k nearest neighbors
)

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

# RAG-Fusion query generation
template = """
You are an AI assistant that generates multiple search queries
to improve retrieval from a vector database.

Generate 4 different search queries related to the user's question.

Each query should approach the topic from a different perspective.

Return exactly 4 queries, one per line.
Do not include numbering, bullets, or explanations.

Original question: {question}
"""

prompt_rag_fusion = ChatPromptTemplate.from_template(template)

def parse_queries(text: str) -> list[str]:
    queries = []

    for line in text.splitlines():
        line = line.strip()
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line)

        if line:
            queries.append(line)

    return queries[:4]


generate_queries = (
    prompt_rag_fusion
    | llm
    | StrOutputParser()
    | RunnableLambda(parse_queries)
)

# Let's understand this chain.

# 1. prompt_rag_fusion

# Receives the user's question and creates the prompt.

# 2. llm

# Sends the prompt to Gemini.

# 3. StrOutputParser()

# Converts Gemini's response into a Python string.

# 4. RunnableLambda(parse_queries)

# Converts the string into a list of search queries and removes common numbering or bullet prefixes.

# test generate queries chain
question = "What is task decomposition for LLM agents?"

queries = generate_queries.invoke({
    "question": question
})

for query in queries:
    print(query)
# Expected output (actual wording varies):
"""
    What is task decomposition in AI agents?
    How do LLM agents split complex tasks?
    What are the different approaches to task decomposition?
    How does task decomposition support autonomous AI planning?
"""
# Reciprocal Rank Fusion (RRF)
# rand documents and keep top k ranked document to pass to LLM for final answer generation

# Imagine these results:
# Document	Query 1	    Query 2	    Query 3	    Query 4
# Doc A	    Rank 1	    Rank 2	    Rank 1	    Not found
# Doc B	    Rank 2	    Rank 1	    Not found	Rank 3
# Doc C	    Rank 3	    Not found	Rank 2	    Rank 1
# Doc D	    Not found	Rank 3	    Rank 3	    Rank 2

# Implement Reciprocal Rank Fusion


# Instead of serializing documents with dumps() and loads(), 
# we'll keep the original Document objects and identify duplicates using their text and metadata.
def reciprocal_rank_fusion(
    results: list[list[Document]],
    k: int = 60
) -> list[tuple[Document, float]]:
    # fused_scores stores each document's accumulated RRF score.
    # documents stores the actual LangChain Document objects.
    fused_scores = {}
    documents = {}
    
    # Iterate over search results
    for docs in results:

        # The input contains multiple lists.
        # results = [
        #     [doc_A, doc_B, doc_C],
        #     [doc_B, doc_A, doc_D],
        #     [doc_A, doc_C, doc_D],
        #     [doc_C, doc_B, doc_D]
        # ]
        # Each inner list contains documents retrieved using one generated query.
        # use start=1 because RRF commonly defines ranks beginning at 1.
        for rank, doc in enumerate(docs, start=1):

            # Identify the document by its content and metadata
            # This generates a key containing the document text and metadata.
            # use it to recognize the same document across multiple searches
            doc_key = (
                doc.page_content,
                repr(sorted(doc.metadata.items()))
            )
            # NOTE >>> For production, a stable chunk ID assigned when indexing is preferable.
            # This implementation is sufficient for the learning example, 
            # assuming the metadata values are consistently represented.

            if doc_key not in fused_scores:
                fused_scores[doc_key] = 0.0
                documents[doc_key] = doc

            # Calculate RRF score
            # Every time the document appears in a result list, we add its rank contribution.
            fused_scores[doc_key] += 1 / (rank + k)

    # Sort documents by their RRF scores
    reranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )
    # Each result contains:
    # (Document, RRF_score)
    # For example:
    # [
    #     (Document(page_content="..."), 0.0489),
    #     (Document(page_content="..."), 0.0484),
    #     (Document(page_content="..."), 0.0323)
    # ]

    return [
        (documents[doc_key], score)
        for doc_key, score in reranked_results
    ]

# Build the RAG-Fusion retrieval chain
retrieval_chain_rag_fusion = (
    generate_queries
    | retriever.map()
    | RunnableLambda(reciprocal_rank_fusion)
)
# retriever.map()
# This applies the retriever to every query in our list.
# The result is a nested list:
"""
[
    [doc1, doc2, doc3, doc4],  # Query 1 results
    [doc2, doc5, doc1, doc6],  # Query 2 results
    [doc3, doc1, doc7, doc8],  # Query 3 results
    [doc1, doc5, doc2, doc9]   # Query 4 results
]
"""
# execute retrieval chain
question = "What is task decomposition for LLM agents?"

docs = retrieval_chain_rag_fusion.invoke({
    "question": question
})

print("Total unique retrieved documents:", len(docs))

# inspect the top results
for rank, (doc, score) in enumerate(docs[:5], start=1):
    print(f"\nRank: {rank}")
    print(f"RRF Score: {score:.5f}")
    print(f"Content: {doc.page_content[:200]}")
# should see the retrieved documents sorted by their RRF scores

# to do: Build the final RAG chain
# pass our reranked documents to Gemini so it can answer the original question
