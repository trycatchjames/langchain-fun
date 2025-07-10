# book_graph.py  –  LangGraph + DeepSeek-R1:14B via Ollama
import json, os
from typing import List
from langchain_ollama import ChatOllama           # ⬅ new import
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from typing import TypedDict


# ───── LLM CONFIG ────────────────────────────────────────────────
llm = ChatOllama(
    model="deepseek-r1:14b",              # must match the tag you pulled
    base_url="http://localhost:11434",    # default Ollama endpoint
    temperature=0.8,
    model_kwargs={"num_ctx": 8192}        # optional: larger context window
)

# ───── NODES ─────────────────────────────────────────────────────
def author_node(state: MessagesState):
    last = state.messages[-1]
    if last.content.startswith("IDEA:"):
        prompt = f"""You are a children's book author.
Idea: {last.content[5:].strip()}
Write EXACTLY 20 pages, 1–2 sentences each, return as a JSON list of strings."""
    else:  # editor feedback
        prompt = f"""You are revising a 20-page children's story.
Feedback: {last.content}
Return the new 20-item JSON list."""
    draft = llm.invoke(prompt).content
    return MessagesState(messages=state.messages + [AIMessage(content=draft)])

def editor_node(state: MessagesState):
    draft = state.messages[-1].content
    prompt = f"""You are a meticulous children's book editor.
Review the JSON list. If the story flows, reply ONLY 'APPROVED'.
Otherwise, give concise rewrite instructions."""
    verdict = llm.invoke(prompt).content
    return MessagesState(messages=state.messages + [HumanMessage(content=verdict)])

# ───── ROUTING ───────────────────────────────────────────────────
def after_editor(state: MessagesState) -> str:
    return END if state.messages[-1].content.upper().startswith("APPROVED") else "author"

# ───── BUILD GRAPH ───────────────────────────────────────────────
workflow = StateGraph(MessagesState)
workflow.add_node("author", author_node)
workflow.add_node("editor", editor_node)
workflow.set_entry_point("author")
workflow.add_edge("author", "editor")
workflow.add_conditional_edges("editor", after_editor, {"author": "author", END: END})
graph = workflow.compile()

# ───── HELPER FUNCTION ───────────────────────────────────────────
def write_book(idea: str) -> List[str]:
    init = MessagesState(messages=[HumanMessage(content=f"IDEA: {idea}")])
    final_state = graph.invoke(init)
    # last AI message before approval is the finished draft
    pages_json = [m.content for m in final_state.messages if isinstance(m, AIMessage)][-1]
    return json.loads(pages_json)

class BookIdea(TypedDict):
    idea: str   # what the UI will prompt for

def invoke(input: BookIdea, config: RunnableConfig = {}) -> list[str]:
    """
    Wraps the compiled graph so Studio can call it with
    {"idea": "A shy dinosaur learns to roar"}.
    """
    init_state = MessagesState(
        messages=[HumanMessage(content=f"IDEA: {input['idea']}")]
    )
    final_state = graph.invoke(init_state, config=config)

    # last AI message before APPROVED holds the finished book
    pages = [
        m.content for m in final_state.messages if isinstance(m, AIMessage)
    ][-1]
    return json.loads(pages)