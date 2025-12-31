import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

load_dotenv()

# #1 setup dummy data 
print("--- [1] Setup Dummy Data ---")
with open("secret_policy.txt","w") as f:
    f.write("""
    SuperCorp Internal Policy 2024:
    1. All employees must wear mismatched socks on Fridays.
    2. Coffee breaks are limited to 12 minutes, unless you are discussing LangChain.
    3. The secret password to the server room is 'GraphCycles'.
    """)
print("Data written to secret_policy.txt")

# #2 load and split data
print("\n--- [2] Load and Split Data ---")
loader = TextLoader("secret_policy.txt")
docs = loader.load()
print(f"Loaded {len(docs)} document(s).")

# split into chunks 
text_splitter = RecursiveCharacterTextSplitter(chunk_size=40, chunk_overlap=10)
splits = text_splitter.split_documents(docs)
print(f"Split into {len(splits)} chunks.")
if splits:
    print(f"Sample chunk: {splits[0].page_content!r}...")

# #3 embed and store
print("\n--- [3] Embed and Store ---")
# free local embedding model from huggingface
print("Initializing HuggingFaceEmbeddings...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# create vector store
print("Creating VectorStore (Chroma)...")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)

# create a retriever
print("Creating Retriever...")
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# #4 model 
llm = ChatOpenAI(
    base_url= os.getenv("OPENROUTER_BASE_URL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    model_name="google/gemini-2.5-flash-lite",
    temperature=0,
)

# #5 chain
print("\n--- [5] Define RAG Chain ---")
# This function formats the docs found by the retriever
def format_docs(docs):
    print("\n[Retrieval Step] Retrieved following documents:")
    for i, doc in enumerate(docs):
        print(f"  Doc {i+1}: {doc.page_content!r} (Metadata: {doc.metadata})")
    return "\n\n".join(doc.page_content for doc in docs)

prompt = ChatPromptTemplate.from_template("""
Answer the question based ONLY on the following context:
{context}

Question: {question}
""")

# The RAG Chain logic:
# 1. Take 'question'. 
# 2. Pass 'question' to retriever -> get docs -> format them -> assign to 'context'.
# 3. Pass 'question' directly to the prompt.
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# --- EXECUTION ---
print("\n--- [6] Execution ---")
# Let's ask about the secret password. The LLM shouldn't know this unless it reads the file.
print("--- Q: What is the server password? ---")
response = rag_chain.invoke("What is the secret password to the server room?")
print(response)

print("\n--- Q: Can I take a 15 minute coffee break? ---")
response2 = rag_chain.invoke("Can I take a 15 minute coffee break?")
print(response2)