import streamlit as st
from langchain_core.messages import HumanMessage, BaseMessage
from agent import generate_response, State

st.title("AI AGRICULTURE ADVISORY AGENT")
if "graph_state" not in st.session_state:
    st.session_state.graph_state: State = {"message": []}
for message in st.session_state.graph_state["message"]:
    message: list[BaseMessage]
    with st.chat_message(message.type):
        st.write(message.content)    


if msgs := st.chat_input("How can I help you today?"):
    new_msgs = HumanMessage(content=msgs)
    st.session_state.graph_state["message"].append(new_msgs)
    with st.chat_message("user"):
        st.write(msgs)
    with st.spinner("Please wait......."):
        st.session_state.graph_state = generate_response(
            st.session_state.graph_state
            )
        # st.session_state.state.append(response)
        st.rerun()
        