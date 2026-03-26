from pydantic import BaseModel
from typing import Annotated, Literal
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage

class State(BaseModel):
    messages: Annotated[list[BaseMessage], add_messages]
    mode: Annotated[Literal['NORMAL', 'THINKING', 'WEB_SEARCH'], "Type of request"]