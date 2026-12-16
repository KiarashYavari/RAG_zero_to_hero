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
    search_kwargs={"k": 1} # k nearest neighbors
)
