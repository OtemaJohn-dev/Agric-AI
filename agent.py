import streamlit as st
from datetime import datetime
from langchain_core.tools import tool
from dotenv import dotenv_values
from langchain_core.messages import (
    BaseMessage,
    ToolMessage,
    SystemMessage,
    AIMessage,
    HumanMessage,
)
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langchain_tavily import TavilySearch

config = dotenv_values(".env")

if "llm" not in st.session_state:
    llm = ChatGroq(
        api_key=config["GROQ_API_KEY"],
        model=config["GROQ_API_MODEL"],
        temperature=0.1,
        max_tokens=131_072,
    )
    st.session_state.llm = llm
else:
    llm = st.session_state.llm

search = TavilySearch(tavily_api_key=config["TAVILY_API_KEY"], max_results=2)
tools = search
agents = llm.bind_tools(tools)


@tool
def get_weather_update(city: str) -> str:
    """Get the current weather in a city"""
    res_1 = ["https://www.weather-forecast.com/countries/Uganda"]
    return res_1


@tool
def get_best_planting_time() -> str:
    """Get the current time"""
    resp_1 = ["https://www.timeanddate.com/worldclock/uganda"]
    return resp_1


@tool
def get_agric_product_price() -> str:
    """Get farmer prices"""
    resp_2 = ["https://www.agric-care.com/kampalamarket"]
    return resp_2
    
    
class State(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]
    thread_id: str


def agent_node(state: State) -> State:
    return {"message": llm.invoke(state["message"])}


def tool_node(state: State) -> State:
    if tool_calls := state["message"][-1].tool_calls:
        tool_result = []
        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            if tool_name == "get_weather":
                tool_result = get_weather_update.invoke(tool_args)
            elif tool_name == "get_time":
                tool_result = get_best_planting_time.invoke(tool_args)
            elif tool_name == "get_agric_product_price":
                tool_result == get_agric_product_price.invoke(tool_args)
            tool_result.append(
                ToolMessage(
                    content=tool_result, tool_call_id=tool_call["id"]
                )
            )
    return {"message": [tool_result]}


def agent_router(state: State) -> State:
    if state["message"][-1].tool_calls:
        return tool_node
    return END


def main_node(state: State) -> State:
    agents = llm.bind_tools(
        [
            get_weather_update, get_best_planting_time, get_agric_product_price
        ]
    )
    response: AIMessage = agents.invoke(
        [
            SystemMessage(
                content="""
                You are a helpful assistant,
                that only advises farmers when to plant,
                the best time to release product
                and the fertilizer to use.
                """
            )
        ] + state["message"]
    )
    return response
    
    
def main_router(state: State) -> State:
    last_msg: AIMessage = state["message"][-1]
    if last_msg.tool_calls:
        return "tool"
    return END
    
    
graph_builder = StateGraph(State)


graph_builder.add_node("main", main_node)
graph_builder.add_node("tool", tool_node)


graph_builder.add_edge(START, "main")
graph_builder.add_conditional_edges("main", main_router)
graph_builder.add_edge("main", "tool")


compiled = graph_builder.compile() 
    

def generate_response(state: State) -> State:
    return compiled.invoke(
        state,
        config={"configurable": {"thread_id": state["thread_id"]}}
        )  


if __name__ == "__main__":
    state = {"message": []}
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    while True:
        try:
            user_input = input("Enter a message: ")
            if user_input.lower() in ["quit", "exit", "bye"]:
                print("Assistant: Goodbye!")
                break
        
            if not user_input:
                continue
            
            state["message"].append(HumanMessage(content=user_input))
        
            state = graph_builder.invoke(
                state, config={"configurable": {"thread_id": ts}}
            )
            print("\n\n")
            print(state["message"][-1].content)
        except KeyboardInterrupt:
            print("\n Keyboard Interrupt Goodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue