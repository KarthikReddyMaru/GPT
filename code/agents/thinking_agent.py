from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from state import State

class ThinkingAgent:

    def __init__(self):
        self.llm = ChatOllama(
            model = "gpt-oss:latest",
            reasoning = "high",
            streaming = True
        )
    
    def chat_with_thinking_agent(self, state: State, config: RunnableConfig) -> State:
        query = state.messages[-1].content
        res = self.llm.invoke(input = [HumanMessage(content = query)], config = config)
        return State(messages = [res], mode = state.mode)