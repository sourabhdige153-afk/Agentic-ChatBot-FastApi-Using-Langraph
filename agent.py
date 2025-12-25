import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
# from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, END
from typing import TypedDict,  List
from langchain_core.messages.ai import AIMessage
import logging
logging.basicConfig(level=logging.INFO)
logging = logging.getLogger(__name__)

class AgentState(TypedDict):
    messages: List[str]

load_dotenv()

system_prompt = """Act as an intelligent AI ChatBot who is smart and friedly, can perform web searches using the Tavily Search tool. Use the tool to find up-to-date information to answer user queries accurately."""

groq_api_key = os.getenv("GroqApiKey")
tavily_api_key = os.getenv("TavilyApiKey")
open_api_key = os.getenv("OpenApiKey")

# openai_llm = ChatOpenAI(model="gpt-4o-mini", api_key=open_api_key)
# groq_llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=groq_api_key)
# # search_tool = TavilySearchResults(max_results=2, tavily_api_key=tavily_api_key)
# search_tool = TavilySearch(max_results=2, tavily_api_key=tavily_api_key)


def llmnode(state:AgentState, llm):
    messages = state["messages"]
    # normalize to (role, text) where text is a string
    formatted = []
    for m in messages:
        if isinstance(m, (list, tuple)) and len(m) >= 2:
            role = str(m[0])
            text = m[1]
            if isinstance(text, AIMessage):
                text = text.content
            formatted.append((role, str(text)))
        elif isinstance(m, AIMessage):
            formatted.append(("assistant", m.content))
        else:
            formatted.append(("user", str(m)))
    response = llm.invoke(formatted)
    resp_text = getattr(response, "content", None) or str(response)
    return {"messages": messages + [("assistant", str(resp_text))]}

def searchnode(state: AgentState, search_tool):
    last = state["messages"][-1]
    query = last[1] if isinstance(last, (list, tuple)) else (last.content if isinstance(last, AIMessage) else str(last))
    result = search_tool.run(query)
    return {"messages": state["messages"] + [("tool", str(result))]}

def get_response_from_agent(model_name: str, model_provider: str, system_prompt: str, query, allow_search: bool):
    
    try:
        if model_provider == "Groq":
            llm = ChatGroq(model=model_name, api_key=groq_api_key)
        elif model_provider == "OpenAI":
            llm = ChatOpenAI(model=model_name, api_key=open_api_key)
        else:
            logging.error(f"Invalid Model Provider: {model_provider}")
            raise Exception("Invalid Model Provider. Please choose either 'Groq' or 'OpenAI'.")
        
        search_tool = TavilySearch(max_results=2, tavily_api_key=tavily_api_key) if allow_search else None
        graph = StateGraph(AgentState)

        graph.add_node("llm", lambda state: llmnode(state, llm))
        
        if allow_search and search_tool is not None:
            graph.add_node("search", lambda state: searchnode(state, search_tool))
        
        graph.set_entry_point("llm")
        
        edge_map = {"llm": END}
        if allow_search and search_tool is not None:
            edge_map["search"] = "search"
            
        def router_node(state: AgentState):
            last = state["messages"][-1]
            last_text = last[1] if isinstance(last, (list, tuple)) else (last.content if isinstance(last, AIMessage) else str(last))
            if allow_search and search_tool is not None and "search" in last_text.lower():
                return "search"
            return "llm"
        
        graph.add_conditional_edges(
            "llm",
            router_node,
            edge_map
        )

        if allow_search and search_tool is not None:
            graph.add_edge("search", END)
        agent = graph.compile()
        
        # response = agent.invoke({"messages": [system_prompt, query]} )
        response = agent.invoke({"messages": [("system", system_prompt), ("user", str(query))]})

        messages = response.get("messages", [])
        text = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                text = msg.content
                break
            if isinstance(msg, (list, tuple)) and len(msg) >= 2 and str(msg[0]).lower() == "assistant":
                text = msg[1]
                break
            if isinstance(msg, dict) and msg.get("role", "").lower() == "assistant":
                # support dict-style messages if any
                content = msg.get("content")
                if isinstance(content, str):
                    text = content
                    break
                if isinstance(content, (list, tuple)) and content:
                    text = str(content[0])
                    break
        return str(text).replace("</s>", "")
    except Exception as e:
        logging.error(f"Error in get_response_from_agent: {str(e)}")
        raise Exception(f"Error in get_response_from_agent: {e}")
    
    
    
    
    
    

# query = "tell me something about crypyo currency"

# def llmnode(state:AgentState):
#     response = groq_llm.invoke(state["messages"])
#     return {"messages": state["messages"] + [response]}

# def searchnode(state: AgentState):
#     query = state["messages"][-1]
#     result = search_tool.run(query)
#     return {"messages": state["messages"] + [result]}

# def router_node(state: AgentState):
#     last_msg = state["messages"][-1]
    
#     if "search" in last_msg:
#         return "search"
#     return "llm"

# graph = StateGraph(AgentState)

# graph.add_node("llm", llmnode)
# graph.add_node("search", searchnode)
# graph.set_entry_point("llm")

# graph.add_conditional_edges(
#     "llm",
#     router_node,
#     {
#         "search": "search",
#         "llm": END
#     }
# )

# graph.add_edge("search", END)
# agent = graph.compile()


# response = agent.invoke({"messages": [system_prompt, query]} )

# print("AI ChatBot Response:", response["messages"][-1].content)