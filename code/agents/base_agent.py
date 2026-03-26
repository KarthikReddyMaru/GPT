from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from state import State
from typing import Iterator
import time

class BaseAgent:

    def __init__(self):
        self.llm = ChatOllama(
            model = "gpt-oss:latest",
            reasoning = "low",
            streaming = True
        )
    
    def chat_with_base_agent(self, state: State, config: RunnableConfig) -> Iterator[State]:
        query = state.messages[-1].content
        res = self.llm.invoke(input = [HumanMessage(content = query)], config = config)
        return State(messages = [res], mode = state.mode)