import os
import subprocess
from dotenv import load_dotenv

load_dotenv()

from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

# 설정 및 도구 정의
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# 파일 작성 도구
@tool
def write_file(filename: str, content: str):
    """현재 디렉토리에 코드를 파일로 저장한다."""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    return f"File '{filename}' saved successfully."

# 테스트 실행 도구
@tool
def run_tests():
    """pytest 실행하고 결과를 반환"""
    try:
        result = subprocess.run(
            ["pytest", "test_calculator.py"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            return "TEST_PASS"
        else:
            return f"TEST_FAIL:\n{result.stdout}\n{result.stderr}"
    except Exception as e:
        return f"EXECUTION_ERROR: {str(e)}"

# 상태 정의 - 공유 메모리
class AgentState(TypedDict):
    messages: List[BaseMessage] # 대화 기록
    code_content: str # 현재 코드
    test_result: str # 테스트 결과
    revision_count: int # 반복 횟수

# 노드 정의 - 각 에이전트 역할

# Coder: 코드를 작성하거나 수정
def coder_node(state: AgentState):
    print("\n---[Coder] Working ---")
    messages = state["messages"]

    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 Python 백엔드 개발자입니다. 요청사항에 맞는 'calculator.py'와 'test_calculator.py'를 작성하고 'write_file' 도구를 사용해 저장하세요."),
        ("human", "{instruction}")
    ])

    coder_llm = llm.bind_tools([write_file])

    last_message = messages[-1] if messages else HumanMessage(content="사칙연산 계산기 모듈과 테스트 코드를 만들어줘.")

    response = coder_llm.invoke(prompt.format_messages(instruction=last_message.content))

    for tool_call in response.tool_calls:
        if tool_call["name"] == "write_file":
            write_file.invoke(tool_call["args"])
            print(f" > Saved: {tool_call['args']['filename']}")
    
    return {"revision_count": state.get("revision_count", 0) + 1}

# Tester: 테스트를 실행함
def tester_node(state: AgentState):
    current_try = state["revision_count"]
    print("\n--- [Tester] Running Tests #{current_try}---")

    result = run_tests.invoke({})

    return {"test_result": result}

# Reviewer: 에러를 분석하고 수정 가이드 제공
def reviewer_node(state: AgentState):
    print("\n [Reviewer] Analyzing Failure ---")
    test_result = state["test_result"]
    messages = state["messages"]

    system_prompt = f"""
    당신은 수석 개발자(Reviewer)입니다.
    Junior Dev(Coder)가 작성한 코드 테스트 결과를 보고
    해결되지 않은 에러에 대해 구체적인 해결책을 제시하세요.
    """

    user_prompt = f"""
    [Current Test Output]
    {test_result}

    위 에러를 해결하기 위해 다음 코드 수정 방향을 지시해주세요.
    """

    response = llm.invoke([
        ("system", system_prompt),
        *messages,
        ("human", user_prompt)
    ])

    return {"messages": [response]}

# 그래프 구성 - 워크플로우 연결

workflow = StateGraph(AgentState)

# 노드 등록
workflow.add_node("coder", coder_node)
workflow.add_node("tester", tester_node)
workflow.add_node("reviewer", reviewer_node)

# 엣지 연결
workflow.set_entry_point("coder")
workflow.add_edge("coder", "tester")

def check_pass(state: AgentState):
    if state["test_result"] == "TEST_PASS":
        print("\n All Tests Passed! Stopping")
        return END
    
    if state["revision_count"] > 5:
        print("\n Max retries reached. Stopping")
        return END
    
    return "reviewer"

# check_pass 함수 결과에 따라 연결되거나 안되거나
workflow.add_conditional_edges("tester", check_pass)
workflow.add_edge("reviewer", "coder")


# 컴파일
app = workflow.compile()

# main 실행
if __name__ == "__main__":
    # 초기 상태
    inputs = {
        "messages": [HumanMessage(content="더하기, 빼기 기능이 있는 간단한 계산기 모듈을 만들어")],
        "revision_count": 0
    }

    print("Agent System Started...")

    for ouput in app.stream(inputs):
        pass