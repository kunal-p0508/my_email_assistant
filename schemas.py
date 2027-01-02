from pydantic import BaseModel, Field
from typing_extensions import Literal, TypedDict, Annotated, NotRequired
from langgraph.graph import add_messages 

Label = Literal["ignore", "notify", "respond"]
APPROVAL = Literal["approve", "reject"]

class Router(BaseModel):
    """Analye unread email and route it according to its content"""
    reasoning: str = Field(description="Step-by-step reasoning behind the routing decision")
    classification: Label = Field(
        description="Classification of the email: 'ignore' for irrelevant emails, " \
        "'notify' the user for emails that the user needs to know, 'respond' for emails that need a reply to the sender")

class State(TypedDict):
    email_input: dict
    label: NotRequired[Label]  # set by the router
    approval: NotRequired[APPROVAL] # set when the email is approved or rejected
    messages: Annotated[list, add_messages]
