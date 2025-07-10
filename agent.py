# Import relevant functionality
from langchain_ollama import ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()

memory = MemorySaver()
model = ChatOllama(
    model="deepseek-r1:14b",
    temperature=0,
    # other parameters...
)

search = TavilySearchResults(max_results=2)
tools = [search]
agent_executor = create_react_agent(model, tools, checkpointer=memory)

config = {"configurable": {"thread_id": "abc123"}}
for step in agent_executor.stream(
    {"messages": [HumanMessage(content="I'm looking for all the ecommerce sites that sell 'Mulyungarie Fleece' by 'RM Willians' it's a mens clothing item. Please supply links to items you find, here's an example of it https://www.theiconic.com.au/mulyungarie-fleece-2328834.html")]},
    config,
    stream_mode="values",
):
    step["messages"][-1].pretty_print()