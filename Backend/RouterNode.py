from KnowledgeBase import search_kb
from WebSearch import mcp_solver

def route_query(query):
    kb_result = search_kb(query)
    if kb_result:
        return "(From Knowledge Base)\n" + kb_result
    else:
        result = mcp_solver(query)
        return "(Solved Via MCP)\n" + result