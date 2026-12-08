import streamlit as st
from rag_chain import ask

st.title("Peter Lynch Chatbot")
if "history" not in st.session_state:
    st.session_state.history = []

for m in st.session_state.history:
    st.chat_message(m["role"]).write(m["content"])

if q := st.chat_input("Ask about Peter Lynch..."):
    st.chat_message("user").write(q)
    result = ask(q, st.session_state.history)
    st.chat_message("assistant").write(result["answer"])
    with st.expander("Sources"):
        for s in result["sources"]:
            st.caption(s["content"][:300])
    st.session_state.history += [{"role": "user", "content": q},
                                 {"role": "assistant", "content": result["answer"]}]