import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

#Atom A : the model 
model = ChatOpenAI(
    base_url=os.getenv("OPENROUTER_BASE_URL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    model_name="google/gemini-2.5-flash-lite",
    temperature=0,
)

#Atom B : the prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
    ("user", "{text}")
])

#Atom C : The Parser
parser = StrOutputParser()

# the chain
chain = prompt | model | parser

# run the chain
result = chain.invoke({
    "input_language": "English",
    "output_language": "Spanish",
    "text": "you dont seem to understand, i am not locked in here with you, you are locked in here with me"
})

print(result)