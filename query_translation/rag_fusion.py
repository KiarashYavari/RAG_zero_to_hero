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
