from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.constants import START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tracers import LangChainTracer
from langchain_core.messages import HumanMessage, AIMessageChunk
from langchain_tavily import TavilySearch

from typing import Literal, Annotated

from state import State
from agents.base_agent import BaseAgent
from agents.thinking_agent import ThinkingAgent
from agents.web_search_agent import WebSearchAgent

import logging

class Graph:

    def __init__(self):
        self.graph = self._buildGraph()

    def _buildGraph(self):
        memory = MemorySaver()
        graph_builder = StateGraph(State)
        graph_builder.add_node("normal", BaseAgent().chat_with_base_agent)
        graph_builder.add_node("thinking", ThinkingAgent().chat_with_thinking_agent)
        graph_builder.add_node("web_search", WebSearchAgent().chat_with_web_search_agent)
        graph_builder.add_node("web_search_tools", ToolNode(tools = [TavilySearch(max_results = 5, 
                                                                    topic = "general", 
                                                                    search_depth = "basic")]))

        graph_builder.add_conditional_edges(source = START, 
                                                path = self._route_to_respective_agent,
                                                path_map = ["normal", "thinking", "web_search"]
                                            )
        graph_builder.add_conditional_edges(source = "web_search", 
                                            path = tools_condition, path_map = {
                                                "tools": "web_search_tools",
                                                END: END
                                            })
        graph_builder.add_edge("web_search_tools", END)    

        return graph_builder.compile(checkpointer = memory)

    @staticmethod
    def _route_to_respective_agent(state: State) -> Literal["normal", "thinking", "web_search"]:    
        return state.mode.lower()
    
    def invoke(self, message: str, state: Annotated[str, "Session state"], mode):

        logging.info(state)

        config = {
            "configurable": {
                "thread_id": state
            },
            "callbacks": [LangChainTracer(project_name = "Something")]
        }

        thinking_response = ''
        actual_response = ''
        is_thinking_completed = False
        formatted_response = ''

        for chunk, metadata in self.graph.stream(input = {
                "messages": [HumanMessage(content=message)],
                "mode": mode
            }, stream_mode = "messages", config = config):

            if isinstance(chunk, AIMessageChunk):
                if chunk.additional_kwargs.get("reasoning_content"):
                    thinking_response += chunk.additional_kwargs.get("reasoning_content")
                
                if chunk.content:
                    is_thinking_completed = True
                    actual_response += chunk.content

            if thinking_response and not is_thinking_completed:
                formatted_response = (
                    "<details open>"
                        "<summary>Thinking...</summary>"
                        '<div style = "font-style: italic; font-size: 12px; color: grey">'
                            f"{thinking_response}"
                        "</div>"
                    "</details>\n\n"
                )
            else:
                formatted_response = (
                    "<details>"
                        "<summary>Thinking...</summary>"
                        '<div style = "font-style: italic; font-size: 12px; color: grey">'
                            f"{thinking_response}"
                        "</div>"
                    "</details>\n\n"
                )
            
            if actual_response:
                formatted_response += actual_response
            
            if formatted_response:
                yield formatted_response