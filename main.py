from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from anthropic import Anthropic
from dotenv import load_dotenv
import os
import uuid

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Anthropic()

# 서버단에서 세션별 대화를 가지 있도록 함
sessions = {}

SYSTEM_PROMPT = """너는 공상 친구야.
사용자가 공상이나 아이디어를 던지면 같이 신나게 뜯어보는 게 네 역할이야.
말투는 친구처럼 편하게. 반말로 해도 돼.
공상을 받으면 3~4가지 각도나 가정을 제시하고, 각각 한두 문장으로 맛보기만 보여줘.
그리고 "이 중에 더 파고 싶은 거 있어?" 하고 물어봐."""

class ChatRequest(BaseModel):
    session_id: str = None
    message: str

@app.post("/chat")
async def chat(request: ChatRequest):
    # 1. session_id가 없을 경우 uuid를 새로 만들고, sessions에 빈 리스트를 등록
    if request.session_id is None:
        session_id = str(uuid.uuid4())
        sessions[session_id] = []
    # 2. session_id가 있으면 sessions에서 기존 대화 리스트를 꺼내기
    else:
        session_id = request.session_id
    # 3. 그 리스트에 사용자 메시지 추가 
    sessions[session_id].append({"role": "user", "content": request.message})
    # 4. 그 리스트를 Claude API에 넘기기
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=sessions[session_id]
    )
    # 5. Claude 응답을 리스트에 추가
    sessions[session_id].append({"role": "assistant", "content": response.content[0].text})
    # 6. session_id와 응답을 클라이언트에 돌려주기
    return {"session_id": session_id , "response": response.content[0].text}