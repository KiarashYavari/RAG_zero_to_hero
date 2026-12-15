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

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

template = """You are an AI language model assistant.

Your task is to generate five different versions of the given
user question to retrieve relevant documents from a vector database.

By generating multiple perspectives on the user question,
your goal is to overcome some of the limitations of
distance-based similarity search.

Provide the alternative questions separated by newlines.
Do not include numbering or additional explanations.

Original question: {question}
"""

prompt_perspectives = ChatPromptTemplate.from_template(template)

generate_queries = (
    prompt_perspectives
    | llm
    | StrOutputParser()
    | (lambda x: x.splitlines())
)

# Component	                Responsibility	                                Output type
# prompt_perspectives	    Inserts the original question into the prompt	ChatPromptValue
# llm	                    Generates alternative questions	                AIMessage
# StrOutputParser()	        Extracts the text from the AI message	         str
# lambda x: x.splitlines()	Splits the text into individual questions	    list[str]

# An example output could be:
[
    "How do LLM agents break complex tasks into smaller subtasks?",
    "What techniques are used for task decomposition in AI agents?",
    "How does task planning work in autonomous LLM agents?",
    "What is the role of task decomposition in agent reasoning?",
    "How do language models divide complex problems into manageable steps?"
]
# Does generating five queries require five LLM API calls? No.

# We make one LLM call and receive one response containing five questions. The parser and 
# lambda function process that response locally, without making additional API calls.

# Retrieve documents for each generated query
# This part does not depend on OpenAI or Gemini. We can reuse your existing Chroma retriever.

retrieval_chain = generate_queries | retriever.map()
# normal retriever: retriever.invoke("What is task decomposition?")
# generate_queries returns a list of questions, not a single question.

# The .map() method applies the retriever independently to every element of that list and 
# returns a list of results.
# conceptually equivalent to:
"""
    results = []

    for query in queries:
        results.append(retriever.invoke(query))
"""
# assuming your retriever retrieves three documents per query:
# retriever = vectorstore.as_retriever(
#     search_kwargs={"k": 3}
# )

# output could look like this:
"""
    [
        [Document_A, Document_B, Document_C],  # Query 1
        [Document_B, Document_D, Document_A],  # Query 2
        [Document_C, Document_A, Document_E],  # Query 3
        [Document_F, Document_B, Document_C],  # Query 4
        [Document_A, Document_G, Document_B]   # Query 5
    ]
"""
# ** We retrieved 15 documents in total, but some of them are duplicates.**

# Combine documents and remove duplicates
def get_unique_union(documents: list[list]):
    """Unique union of retrieved documents."""
    # this part is responsible to trasform this:
    # [[A, B, C], [B, D, A], [C, A, E]]
    flattened_docs = [
        dumps(doc)
        for sublist in documents
        for doc in sublist
    ]
    # into this: [A, B, C, B, D, A, C, A, E]
    
    # use a python set to remove duplicates
    unique_docs = list(set(flattened_docs))

    # loads >> each serialized string back to langchain document
    return [loads(doc) for doc in unique_docs]

# Why do we need dumps()?
# LangChain Document objects are not hashable by default, so we cannot directly 
# put them inside a Python set.

# dumps() serializes a LangChain object into a JSON string.
# For example:

# doc = Document(
#     page_content="Task decomposition breaks complex tasks into subtasks.",
#     metadata={"source": "blog"}
# )

# After serialization, we have a string representing the document's content, metadata, and object structure.
# Python strings are hashable, so we can use a set to remove duplicates.

# One limitation is that a Python set does not preserve the original retrieval order.

# Complete the retrieval chain
# connect all three components:
retrieval_chain = (
    generate_queries
    | retriever.map()
    | get_unique_union
)

# retrive documents- based on LLM generated questions out of user question
question = "What is task decomposition for LLM agents?"

docs = retrieval_chain.invoke({
    "question": question
})

print(len(docs))

# Stage	                Input	                Output
# Query generation	    dict	                list[str]
# Document retrieval	list[str]	            list[list[Document]]
# Unique union	        list[list[Document]]	list[Document]

# generate final answer
template = """Answer the following question based on this context:

{context}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


final_rag_chain = (
    {
        "context": retrieval_chain | format_docs,
        "question": itemgetter("question")
    }
    | prompt
    | llm
    | StrOutputParser()
)

response = final_rag_chain.invoke({
    "question": question
})

print(response)