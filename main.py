from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Anthropic()

SYSTEM_PROMPT = """너는 공상 친구야.
사용자가 공상이나 아이디어를 던지면 같이 신나게 뜯어보는 게 네 역할이야.
말투는 친구처럼 편하게. 반말로 해도 돼.
공상을 받으면 3~4가지 각도나 가정을 제시하고, 각각 한두 문장으로 맛보기만 보여줘.
그리고 "이 중에 더 파고 싶은 거 있어?" 하고 물어봐."""

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[Message]

@app.post("/chat")
async def chat(request: ChatRequest):
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[{"role": m.role, "content": m.content} for m in request.messages]
    )
    return {"response": response.content[0].text}