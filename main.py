"""
A module for embedding documents, managing a Qdrant vector store, and
offering AI tools for smartphone data retrieval and session management.

This module provides functionalities to load JSON data,
embed it into a Qdrant vector store, and integrate this data with tools
for AI-assisted retrieval of smartphone-related information. Additionally,
it includes utilities for handling Langfuse prompts and managing user
sessions with conversational AI models.
"""
import json
import os, time
import sys

import dotenv
from langchain_community.docstore.document import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_redis import RedisChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_core.messages import trim_messages

# ---------------------------
from langfuse.decorators import observe, langfuse_context
from langfuse.callback import CallbackHandler
from langfuse import Langfuse
from datetime import datetime, timedelta

import uuid

# --------------------------
from nemoguardrails import RailsConfig
from nemoguardrails.integrations.langchain.runnable_rails import RunnableRails

import logging
logging.getLogger("nemoguardrails").setLevel(logging.ERROR)
logging.getLogger("nemoguardrails.actions").setLevel(logging.ERROR)
logging.getLogger("nemoguardrails.colang").setLevel(logging.ERROR)

# from langchain_core.globals import set_debug
# set_debug(True)

# Load environment variables from .env file
dotenv.load_dotenv()

# Initialize Langfuse
langfuse_client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST"),
)

session_name = f"session-{uuid.uuid4().hex[:8]}"
trace_name = "ai-response"
user_name = "HyperUser"
langfuse_handler = CallbackHandler(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST"),
    trace_name=trace_name,
    user_id=user_name,
    # other params such as trace_name, user_id, version, etc.
)

# Initialize the LLM with OpenAI API credentials (substitute for other models)
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)

# Initialize the "embeddings" model with OpenAI API credentials
embeddings_model = OpenAIEmbeddings(
    model="text-embedding-ada-002",
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    show_progress_bar=True,
)

REDIS_URL = "redis://localhost:6380/0"

# ---------------------------
# Load JSON Data and Build Qdrant Vector Store
# ---------------------------
@observe
def embed_documents(json_path: str):
    """
    Load JSON data from the smartphones.json file and convert each entry to a Document.
    :param
        json_path (str): Path to the JSON file containing smartphone data.

    :returns
        Qdrant vector store A Qdrant vector store built from the smartphone documents,
                or an empty list if an error occurs.
    """
    langfuse_context.update_current_trace(
        session_id=session_name,
    )
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file {json_path} was not found.")
        return []
    except json.JSONDecodeError as jde:
        print(f"Error decoding JSON from file {json_path}: {jde}")
        return []
    except Exception as e:
        print(f"An unexpected error occurred while reading {json_path}: {e}")
        return []

    documents = []
    for entry in data:
        # Build a readable content string from the JSON entry
        content = (
            f"Model: {entry.get('model', '')}\n"
            f"Price: {entry.get('price', '')}\n"
            f"Rating: {entry.get('rating', '')}\n"
            f"SIM: {entry.get('sim', '')}\n"
            f"Processor: {entry.get('processor', '')}\n"
            f"RAM: {entry.get('ram', '')}\n"
            f"Battery: {entry.get('battery', '')}\n"
            f"Display: {entry.get('display', '')}\n"
            f"Camera: {entry.get('camera', '')}\n"
            f"Card: {entry.get('card', '')}\n"
            f"OS: {entry.get('os', '')}\n"
            f"In Stock: {entry.get('in_stock', '')}"
        )
        documents.append(Document(page_content=content))

    try:
        collection_name = "smartphones"
        qdrant_client = QdrantClient("http://localhost:6333")

        collection_exists = qdrant_client.collection_exists(collection_name=collection_name)
        if not collection_exists:
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=1536,
                    distance=Distance.COSINE,
                ),
            )

            qdrant_store = QdrantVectorStore(
                client=qdrant_client,
                collection_name=collection_name,
                embedding=embeddings_model
            )

            qdrant_store.add_documents(documents=documents)

            return qdrant_store

        # no need to create a vector store every time
        else:
            qdrant_store = QdrantVectorStore.from_existing_collection(
                embedding=embeddings_model,
                collection_name=collection_name,
            )

            return qdrant_store

    except Exception as e:
        print(f"Error initializing the vector store: {e}")
        return []


# ---------------------------
# Tool Definitions
# ---------------------------
@tool("SmartphoneInfo")
def smartphone_info_tool(model: str) -> str:
    """
    Retrieves information about a smartphone model from the product database.

    :param
        model (str): The smartphone model to search for.

    :returns
        str: The smartphone's specifications, price, and availability,
             or an error message if not found or if an error occurs.
    """
    try:
        results = product_db.similarity_search(model, k=1)
        if not results:
            print(f"Info: No results found for model: {model}")
            return "Could not find information for the specified model."
        info = results[0].page_content
        return info
    except Exception as e:
        print(f"Error during smartphone information retrieval for model {model}: {e}")
        return f"Error during smartphone information retrieval: {e}"

# @observe
def get_langfuse_prompt(prompt_name, **variables):
    langfuse_prompt = langfuse_client.get_prompt(
        prompt_name,
    )
    langfuse_prompt.metadata={"langfuse_prompt": langfuse_prompt}
    # Get production prompt
    prompt = ChatPromptTemplate.from_messages(
        langfuse_prompt.get_langchain_prompt(),
    )
    prompt = prompt.format(
        **variables,
        # user_id=user_id,
        # chat_history="chat_history_value",
        # user_input="user_input_value"
    )

    return prompt


@tool("EndSession")
def end_session_tool(session_status: str):
    """
    Ends the current session and outputs a goodbye message when the user
    expresses gratitude, or it is clear they would like to end the
    current conversation

    :param
        session_status (str): The status message indicating the end of session
        Should always be "exit"

    :returns
        Exits the system after printing the goodbye message.
    """

    prompt = get_langfuse_prompt(
        prompt_name="goodbye-prompt",
        user_id=user_name,
    )

    try:
        # update the trace
        langfuse_context.update_current_trace(
            session_id=session_name,
            user_id=user_name,
        )
        # get the current Langfuse handler
        from_context_langfuse_handler = langfuse_context.get_current_langchain_handler()
        config = RunnableConfig(
            callbacks=[from_context_langfuse_handler],
            run_name="goodbye",
        )
        goodbye_message = llm.invoke(
            prompt,
            config=config,
        ).content
        print(goodbye_message)

    except Exception as e:
        print("Thank you for visiting. Goodbye!")
    sys.exit(0)


# ---------------------------
# Tool Call Handling and Response Generation
# ---------------------------
def generate_context_v1(llm_tools):
    """
    Process tool calls from the language model and collect their responses.

    :param llm_tools: The language model instance with bound tools.

    :returns list: A list of responses generated by tool calls.
    """
    generated_context = []

    # Process each tool call based on its name
    for tool_call in llm_tools.tool_calls:
        if tool_call["name"] == "SmartphoneInfo":
            tool_response = smartphone_info_tool.invoke(tool_call).content
            return tool_response
        elif tool_call["name"] == "EndSession":
            tool_response = end_session_tool.invoke(tool_call).content
            generated_context.append(tool_response)
        else:
            generated_context.append("No tool found for this query.")
            sys.exit(0)
    return generated_context


def generate_context(llm_tools):
    # Check if there are any tool calls
    if not hasattr(llm_tools, 'tool_calls') or not llm_tools.tool_calls:
        return ""

    # Process each tool call based on its name
    for tool_call in llm_tools.tool_calls:
        if tool_call["name"] == "SmartphoneInfo":
            tool_response = smartphone_info_tool.invoke(tool_call)
            return tool_response.content if hasattr(tool_response, 'content') else str(tool_response)
        elif tool_call["name"] == "EndSession":
            tool_response = end_session_tool.invoke(tool_call)
            return tool_response.content if hasattr(tool_response, 'content') else str(tool_response)

    return ""

def calculate_amount_spent(
        name="main",
        user_id=None,
        from_timestamp=None,
        to_timestamp=None,
):
    # Create a filter dictionary with only the parameters that are provided
    filter_params = {"name": name}

    # Add optional parameters only if they are not None
    if user_id is not None:
        filter_params["user_id"] = user_id
    if from_timestamp is not None:
        filter_params["from_timestamp"] = from_timestamp
    if to_timestamp is not None:
        filter_params["to_timestamp"] = to_timestamp

    traces = langfuse_client.fetch_traces(
        **filter_params,
    ).data

    total_spent = 0.000000
    for trace in traces:
        # print(f"trace.total_cost = {trace.total_cost}")
        total_spent += trace.total_cost

    return total_spent


def assure_budget(
        name="main",
        previous_cost=0,
        user_id=None,
        from_timestamp=None,
        to_timestamp=None,
):
    user_overall_budget = 0.001000

    # Current timestamp
    now_timestamp = datetime.now()
    if to_timestamp is None:
        to_timestamp = now_timestamp
    if from_timestamp is None:
        # Timestamp for one minute ago
        from_timestamp = to_timestamp - timedelta(minutes=1)

    # Create a filter dictionary with only the parameters that are provided
    filter_params = {"name": name}

    # Add optional parameters only if they are not None
    if user_id is not None:
        filter_params["user_id"] = user_id
    if to_timestamp is not None:
        to_timestamp = now_timestamp
        filter_params["to_timestamp"] = to_timestamp
    if from_timestamp is not None:
        from_timestamp = to_timestamp - timedelta(minutes=1)
        filter_params["from_timestamp"] = from_timestamp

    current_spent = calculate_amount_spent(
        **filter_params,
    )

    current_cost = previous_cost
    if current_spent > 0:
        current_cost = previous_cost + current_spent

    if current_cost > user_overall_budget:
        print(f"Unfortunately, you've exceeded your current usage."
              f" Please try again later.")
        end_session_tool.invoke({"session_status": "exit"})

    return current_cost


def get_redis_history(session_id: str) -> BaseChatMessageHistory:
    return RedisChatMessageHistory(session_id, redis_url=REDIS_URL)


def get_langchain_prompt_from_langfuse_prompt(
        langfuse_prompt_name: str,
        chat_history_variable: str = "chat_history",
        user_input_variable: str = "user_input"
) -> ChatPromptTemplate:
    """ 
    Get a LangChain ChatPromptTemplate from a 
    Langfuse prompt with history and user input.

    :param langfuse_prompt_name: Langfuse prompt name
    :type langfuse_prompt_name: str
    :param chat_history_variable: Chat history var
    :type chat_history_variable: str 
    :param user_input_variable: User input var
    :type user_input_variable: str
    :return: ChatPromptTemplate from Langfuse 
    :rtype: ChatPromptTemplate
    """
    langfuse_prompt = langfuse_client.get_prompt(
        name=langfuse_prompt_name,
    )
    langfuse_prompt.metadata={
        "langfuse_prompt": langfuse_prompt
    }
    langchain_prompt = langfuse_prompt.get_langchain_prompt()
    system_message = langchain_prompt[0][1]
    user_message = langchain_prompt[1][1]
    chat_langchain_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("user", user_message),
            MessagesPlaceholder(variable_name=chat_history_variable),
            ("human", f"{user_input_variable}"),
        ]
    )
    return chat_langchain_prompt


# ---------------------------
# Main Conversation Loop
# ---------------------------
@observe
def main():
    previous_cost = 0
    current_cost = assure_budget()
    if current_cost > previous_cost:
        print(f"Your usage so far: {current_cost}")

    # update the trace
    langfuse_context.update_current_trace(
        session_id=session_name,
        user_id=user_name
    )
    # get the current Langfuse handler
    from_context_langfuse_handler = langfuse_context.get_current_langchain_handler()
    config = {
        "callbacks": [from_context_langfuse_handler],
    }
    # List of available tools
    tools = [smartphone_info_tool, end_session_tool]

    # Bind the tools to the language model instance
    llm_with_tools = llm.bind_tools(tools)

    chat_history = RedisChatMessageHistory(
        session_id=session_name,
        redis_url=REDIS_URL,
        ttl=120,
    )

    context_chat_langchain_prompt = get_langchain_prompt_from_langfuse_prompt(
        langfuse_prompt_name="context-prompt",
        chat_history_variable="chat_history",
        user_input_variable="user_input",
    )

    review_chat_langchain_prompt = get_langchain_prompt_from_langfuse_prompt(
        langfuse_prompt_name="context-prompt",
        chat_history_variable="chat_history",
        user_input_variable="user_input",
    )

    try:
        print("Welcome to the Smartphone Assistant! I can help you with smartphone features and comparisons.")
        while True:
            user_input = input("User: ").strip()
            chat_history.add_message(HumanMessage(content=user_input)) # to add the user's input

            trimmer = trim_messages(
                strategy="last", # keep either the last or first messages
                token_counter=llm, # use your LLM to count tokens or create a special function
                max_tokens=400, # the maximum number of tokens
                start_on="human", # the first message type in the trimmed history
                end_on=("human", "tool"), # the last message type in the trimmed history
                include_system=True, # always include the system message
            )

            context_chain_1 = context_chat_langchain_prompt | trimmer | llm_with_tools | generate_context
            context_chain_1_with_message_history = RunnableWithMessageHistory(
                context_chain_1,
                get_redis_history,
                input_messages_key="user_input",
                history_messages_key="chat_history"
            )

            config = RailsConfig.from_path("config/config.yml")
            # create a runnable instance of the guardrails
            my_rails = RunnableRails(config, input_key="user_input")
            # create a chain
            chain_with_rails = my_rails | context_chain_1_with_message_history
            guard_block_response = chain_with_rails.invoke(
                {"user_input": user_input},
                config={
                    "configurable": {"session_id": session_name},
                    "callbacks": [from_context_langfuse_handler], "run_name": "context"
                }
            )

            if not isinstance(guard_block_response, dict):
                print(f"System: I'm sorry, I can't respond to that.")
                print(f"Your usage so far: {current_cost}")
                break


            # @link:https://langfuse.com/docs/integrations/langchain/example-python
            review_chain_2 = review_chat_langchain_prompt | llm
            review_chain_2_message_history = RunnableWithMessageHistory(
                review_chain_2,
                get_redis_history,
                input_messages_key="user_input",
                history_messages_key="chat_history"
            )
            config["run_name"] = ["final_response"]
            response = review_chain_2_message_history.invoke(
                {
                    "user_id": user_name,
                    "user_input": user_input,
                    "context": context_chain_1_with_message_history,
                },
                config=RunnableConfig(
                    run_name="final_response",
                    callbacks=[langfuse_handler],
                    configurable={
                        "session_id": session_name,
                    },
                )
            )
            # to add an AI response
            chat_history.add_ai_message(AIMessage(content=response.content))
            print(f"System: {response.content}")

            previous_cost = current_cost
            current_cost = assure_budget(
                name="main",
                previous_cost=previous_cost,
            )
            if current_cost > previous_cost:
                print(f"Your usage so far: {current_cost}")

    except KeyboardInterrupt:
        end_session_tool.invoke({"session_status": "exit"})
        sys.exit(0)
    except Exception as e:
        print(f"An unexpected error occurred in the main loop: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # Build the product database vector store
    product_db = embed_documents("smartphones.json")

    main()
