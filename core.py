import json
import copy
from typing import List

import openai
from qdrant_client import QdrantClient


# NOTE: client setup
LLM_CLIENT = openai.OpenAI(
    api_key="missing",
    base_url="http://127.0.0.1:1234/v1"
)
EMBEDDINGS_MODEL = "text-embedding-qwen3-embedding-4b"
CHAT_MODEL = "google/gemma-3n-e4b"
CHAT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_info_from_db",
            "description": "Get's information from the database about specific topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text to look-up in database.",
                    },
                },
                "required": ["text"],
            },
        },
    },
]

STORAGE_CLIENT = QdrantClient(url="http://localhost:6333")



def get_embedding(text: str, *, model: str = "") -> List[float]:
    _model = model if model else EMBEDDINGS_MODEL
    resp = LLM_CLIENT.embeddings.create(
        model=_model,
        input=text,
    )
    return resp.data[0].embedding


def tool_query_storage(collection_name: str, query: str, limit: int = 5) -> list:
    results = STORAGE_CLIENT.search(
        collection_name=collection_name,
        query_vector=get_embedding(query),
        limit=limit,
    )
    return [{"id": item.id, "payload": item.payload} for item in results]


def call_tools(tool_name: str, tool_arugments: str) -> str:
    res = ""
    args = json.loads(tool_arugments)

    if tool_name == "get_info_from_db":
        res = tool_query_storage(collection_name="animals", query=args["text"])
        res = json.dumps({"animals": [item["payload"] for item in res]})

    return res


def get_chat_response(messages: list, collection: str, *, tools: list | None = None, model: str = "") -> dict:
    _model = model if model else CHAT_MODEL
    _tools = tools if tools else CHAT_TOOLS

    # copy messages object in order to extend it later
    _messages = copy.deepcopy(messages)
    # first llm call
    response = LLM_CLIENT.chat.completions.create(
        model=_model,
        tools=_tools,
        tool_choice="auto",
        messages=_messages,
    )
    resp_message = response.choices[0].message

    # limiting the tool call recursion
    max_iter = 10
    iter = 0
    # process all possible tool calls
    while resp_message.tool_calls and iter < max_iter:
        _messages.append(resp_message.to_dict())

        for call in resp_message.tool_calls:
            _messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": call_tools(call.function.name, call.function.arguments),
            })

        # call to llm with tool results
        response = LLM_CLIENT.chat.completions.create(
            model=_model,
            tools=_tools,
            messages=_messages,
        )
        resp_message = response.choices[0].message
        iter += 1

    return resp_message.content

