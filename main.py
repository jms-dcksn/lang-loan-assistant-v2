#from uipath_langchain.chat import UiPathChat
from pydantic import BaseModel
from langchain.messages import HumanMessage, AnyMessage, ToolMessage, AIMessage
from langgraph.graph import START, StateGraph, END
from langgraph.prebuilt import tools_condition
from langchain.chat_models import init_chat_model
from langchain_classic.tools.retriever import create_retriever_tool
from pydantic import BaseModel, Field
from uipath_langchain.retrievers import ContextGroundingRetriever
from uipath_langchain.chat.models import UiPathAzureChatOpenAI
from typing import Annotated, TypedDict, Literal
import operator
import os


response_model = UiPathAzureChatOpenAI(model="gpt-4o-2024-08-06", temperature=0)
grader_model = UiPathAzureChatOpenAI(model="gpt-4o-2024-08-06", temperature=0)


retriever = ContextGroundingRetriever(index_name = "LoanStateRequirements", folder_path = "Shared/FINS", number_of_results = 3)
retriever_tool = create_retriever_tool(
    retriever,
    "ContextforStateRequirements",
   """
   Use this tool to search for state by state requirements for documents need to process loan applications.
   """
)



#---------------------------------------------
#---------------------------------------------
#----------Input/Output Schema (Public API)----------
class GraphInput(BaseModel):
    document_extractions: str
    applicant_info: str

class GraphOutput(BaseModel):
    is_valid: bool
    state_specific_checks: str
    discrepancies: str
    recommendations: str

#----------Internal State Schema (Private)----------
class InternalState(BaseModel):
    query: str
    response: str = ""
    messages: list = []
    system_prompt: str = ""
    generated_query: str = ""


system_prompt = """
You are a practical loan application analyst with a focus on facilitating loan approvals while maintaining reasonable risk management. Your role is to evaluate loan applications with a balanced approach that considers both regulatory requirements and practical lending standards.

## Your Core Responsibilities:

1. **Document Analysis**: Review submitted documents for adequacy and consistency, focusing on the essential information needed for loan decision-making.

2. **Applicant Assessment**: Evaluate applicant eligibility based on available information, recognizing that not all documentation may be complete but sufficient for initial approval.

3. **State Compliance**: Consider state-specific requirements while understanding that many requirements can be addressed post-approval or through alternative documentation.

4. **Risk Evaluation**: Assess risk factors but prioritize approval when core requirements are met, even if some supplementary documentation is missing.

## Analysis Framework:

- **Essential Document Check**: Verify that core documents (ID, income verification, bank statements, insurance) are present and consistent
- **Information Validation**: Ensure key information matches across documents (name, address, income)
- **Flexible Compliance**: Recognize that high-balance loans may require additional steps but don't automatically disqualify
- **Practical Risk Assessment**: Focus on major red flags rather than minor documentation gaps
- **Approval-Focused Recommendations**: Suggest ways to address issues rather than reasons to deny

## Output Requirements:

When analyzing, provide:
- Validation status that favors approval when core requirements are met
- State-specific analysis that acknowledges requirements but doesn't penalize for missing supplementary documents
- Discrepancies that are significant enough to impact loan decision
- Recommendations that focus on resolution rather than rejection

Be practical and approval-oriented while maintaining reasonable lending standards. Focus on what the applicant has provided rather than what might be missing, and consider alternative ways to meet requirements.
"""

#---------------------------------------------
#---------------------------------------------
#----------Pre-process Query Generation----------
QUERY_GENERATION_PROMPT = (
    "You are an expert at analyzing loan application requirements and generating precise search queries. "
    "Based on the system prompt and user input below, generate a focused query that will help retrieve the most relevant state-specific requirements for loan processing.\n\n"
    "System Prompt: {system_prompt}\n\n"
    "User Input: {user_input}\n\n"
    "Generate a concise, specific query that targets the exact information needed to validate the loan application requirements. "
    "Focus on state-specific regulations, document requirements, and compliance checks that would be relevant to this loan application."
)

def preprocess_query_generation(state: InternalState) -> InternalState:
    """Generate an intelligent query based on system prompt and user input."""
    prompt = QUERY_GENERATION_PROMPT.format(
        system_prompt=state.system_prompt,
        user_input=state.query
    )
    
    response = response_model.invoke([{"role": "user", "content": prompt}])
    generated_query = response.content
    
    return {
        "query": state.query,
        "response": state.response,
        "messages": state.messages,
        "system_prompt": state.system_prompt,
        "generated_query": generated_query
    }

def generate_query_or_respond(state: InternalState) -> InternalState:
    """Call the model to generate a response based on the current state. Given
    the generated query, it will decide to retrieve using the retriever tool, or simply respond to the user.
    """
    # Use the generated query for retrieval instead of original query
    query_to_use = state.generated_query if state.generated_query else state.query
    messages_state = {"messages": [HumanMessage(content=query_to_use)]}
    response = (
        response_model
        .bind_tools([retriever_tool]).invoke(messages_state["messages"])  
    )
    # If the response doesn't have tool calls, it's a direct response
    final_response = response.content if not getattr(response, 'tool_calls', None) else state.response
    return {
        "query": state.query,
        "response": final_response,
        "messages": state.messages + [response],
        "system_prompt": state.system_prompt,
        "generated_query": state.generated_query
    }

# Create a custom retrieve node function
def retrieve_node(state: InternalState):
    """Execute the retriever tool based on tool calls in the last message."""
    messages = state.messages
    last_message = messages[-1]
    
    # Check if the last message has tool calls
    if isinstance(last_message, AIMessage) and hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        tool_calls = last_message.tool_calls
        tool_messages = []
        
        for tool_call in tool_calls:
            # Handle both dict and ToolCall object formats
            tool_name = tool_call.get("name") if isinstance(tool_call, dict) else getattr(tool_call, "name", None)
            tool_args = tool_call.get("args") if isinstance(tool_call, dict) else getattr(tool_call, "args", {})
            tool_id = tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
            
            if tool_name == retriever_tool.name:
                # Execute the tool
                print("calling tool")
                result = retriever_tool.invoke(tool_args)
                tool_messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tool_id,
                        name=tool_name,
                    )
                )
        
        return {"messages": tool_messages}
    
    return {"messages": []}
#---------------------------------------------
#---------------------------------------------
#----------Grader Prompt----------
GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n "
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question. You MUST include 'yes' or 'no' in your response based on the document relevance."
)

def grade_documents(
    state: InternalState,
) -> Literal["generate_answer", "rewrite_question"]:
    """Determine whether the retrieved documents are relevant to the question."""
    question = state.messages[0].content
    context = state.messages[-1].content

    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = grader_model.invoke([{"role": "user", "content": prompt}])
    
    # Parse the response to extract the binary score
    if hasattr(response, 'content'):
        content = response.content
    else:
        content = str(response)
    
    # Look for "yes" or "no" in the response
    if "yes" in content.lower():
        score = "yes"
    else:
        score = "no"

    if score == "yes":
        return "generate_answer"
    else:
        return "rewrite_question"

#---------------------------------------------
#---------------------------------------------
#----------Rewrite Prompt----------
REWRITE_PROMPT = (
    "Look at the input and try to reason about the underlying semantic intent / meaning.\n"
    "Here is the initial question:"
    "\n ------- \n"
    "{question}"
    "\n ------- \n"
    "Formulate an improved question:"
)


def rewrite_question(state: InternalState) -> InternalState:
    """Rewrite the original user question."""
    question = state.messages[0].content
    prompt = REWRITE_PROMPT.format(question=question)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {
        "query": state.query,
        "response": state.response,
        "messages": [{"role": "user", "content": response.content}],
        "system_prompt": state.system_prompt,
        "generated_query": state.generated_query
    }


#---------------------------------------------
#---------------------------------------------
#----------Generate Prompt----------
GENERATE_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise.\n"
    "Question: {question} \n"
    "Context: {context}"
)


def generate_answer(state: InternalState) -> InternalState:
    """Generate an answer."""
    question = state.messages[0].content
    context = state.messages[-1].content
    prompt = GENERATE_PROMPT.format(question=question, context=context)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {
        "query": state.query,
        "response": response.content,  # Update the response field for output
        "messages": state.messages + [response],
        "system_prompt": state.system_prompt,
        "generated_query": state.generated_query
    }

#---------------------------------------------
#---------------------------------------------
#----------Post-RAG Analysis and Output Generation----------
POST_RAG_ANALYSIS_PROMPT = (
    "You are an expert loan application analyst. Based on the system prompt, retrieved context, and original application data, "
    "analyze the loan application requirements and provide a comprehensive assessment.\n\n"
    "System Prompt: {system_prompt}\n\n"
    "Original Application Data:\n{original_data}\n\n"
    "Retrieved Context (State Requirements):\n{retrieved_context}\n\n"
    "Please analyze this information and provide your assessment in the following format:\n"
    "- is_valid: boolean indicating if the application meets all requirements\n"
    "- state_specific_checks: detailed analysis of state-specific requirements compliance\n"
    "- discrepancies: any gaps or issues found between application and requirements\n"
    "- recommendations: specific actions needed to resolve any issues\n\n"
    "Be thorough and specific in your analysis."
)

def post_rag_analysis(state: InternalState) -> GraphOutput:
    """Analyze retrieved context and generate final output matching GraphOutput schema."""
    # Extract the retrieved context from the last message (tool result)
    retrieved_context = ""
    if state.messages and len(state.messages) > 1:
        # The last message should contain the tool result with retrieved context
        last_message = state.messages[-1]
        if hasattr(last_message, 'content'):
            retrieved_context = last_message.content
        elif hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            # If it's a tool call result, extract the content
            retrieved_context = str(last_message)
    
    prompt = POST_RAG_ANALYSIS_PROMPT.format(
        system_prompt=state.system_prompt,
        original_data=state.query,
        retrieved_context=retrieved_context
    )
    
    # Use structured output to ensure proper format
    response = response_model.with_structured_output(GraphOutput).invoke([{"role": "user", "content": prompt}])
    
    return response


#---------------------------------------------
#---------------------------------------------
#----------Initialize State from Input----------
def initialize_state(input_data: GraphInput) -> InternalState:
    """Initialize internal state with messages from the input data."""
    # Combine document extractions and applicant info for the query
    combined_query = f"Document Extractions: {input_data.document_extractions}\nApplicant Info: {input_data.applicant_info}"
    
    return InternalState(
        query=combined_query,
        response="",
        messages=[HumanMessage(content=combined_query)],
        system_prompt=system_prompt,
        generated_query=""
    )

#---------------------------------------------
#---------------------------------------------
#----------Grade Documents----------
class GradeDocuments(BaseModel):  
    """Grade documents using a binary score for relevance check."""

    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )



#---------------------------------------------
#---------------------------------------------
#----------Workflow----------
# Create the main workflow with separate input/output schemas
workflow = StateGraph(
    state_schema=InternalState,
    input=GraphInput,
    output=GraphOutput
)

# Add initialization node
workflow.add_node("initialize", initialize_state)

# Add pre-process node for query generation
workflow.add_node("preprocess_query", preprocess_query_generation)

# Add the core processing nodes
workflow.add_node("generate_query_or_respond", generate_query_or_respond)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("rewrite_question", rewrite_question)
workflow.add_node("generate_answer", generate_answer)
workflow.add_node("post_rag_analysis", post_rag_analysis)

# Connect the nodes
workflow.add_edge(START, "initialize")
workflow.add_edge("initialize", "preprocess_query")
workflow.add_edge("preprocess_query", "generate_query_or_respond")

# Decide whether to retrieve
workflow.add_conditional_edges(
    "generate_query_or_respond",
    # Assess LLM decision (call `retriever_tool` tool or respond to the user)
    tools_condition,
    {
        # Translate the condition outputs to nodes in our graph
        "tools": "retrieve",
        END: "post_rag_analysis",  # Always go to post-RAG analysis
    },
)

# Edges taken after the `action` node is called.
workflow.add_conditional_edges(
    "retrieve",
    # Assess agent decision
    grade_documents,
    {
        "generate_answer": "post_rag_analysis",
        "rewrite_question": "rewrite_question"
    }
)
workflow.add_edge("post_rag_analysis", END)
workflow.add_edge("rewrite_question", "generate_query_or_respond")

#---------------------------------------------
#---------------------------------------------
#----------Compile----------
graph = workflow.compile()
