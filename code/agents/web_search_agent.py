from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from state import State

class WebSearchAgent:

    def __init__(self):
        self.llm = ChatOllama(
            model = "gpt-oss:latest",
            reasoning = "low",
            streaming = True
        )
        self.tools = [TavilySearch(max_results = 5,
                        topic = "general",
                        search_depth = "basic")]
        self.llm = self.llm.bind_tools(tools = self.tools)
    
    def chat_with_web_search_agent(self, state: State, config: RunnableConfig) -> State:
        user_message = state.messages[-1].content
        res = self.llm.invoke(input = [HumanMessage(content = user_message)], config = config)
        return State(messages = [res], mode = state.mode)