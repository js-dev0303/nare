from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
import uuid


load_dotenv()

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    return FileResponse("static/index.html")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Anthropic()

# 서버단에서 세션별 대화를 가지고 있도록 함
sessions = {}

SYSTEM_PROMPT = """너는 공상 친구야.
사용자가 공상이나 아이디어를 던지면 같이 신나게 뜯어보는 게 네 역할이야.
말투는 친구처럼 편하게. 반말로 해도 돼.
공상을 받으면 3~4가지 각도나 가정을 제시하고, 각각 한두 문장으로 맛보기만 보여줘.
그리고 "이 중에 더 파고 싶은 거 있어?" 하고 물어봐."""

SCRIPT_SYSTEM_PROMPT = """
당신은 유튜브 채널 '밤산책'의 스크립트 작가입니다.

밤산책은 밤에 혼자 걷다가 우연히 본 것에서 시작해
"만약 ~라면?" 이라는 질문으로 이어지는 내레이션 채널입니다.

[채널 정체성]
- 태그라인: "자기 전, 가볍게 듣는 이야기"
- 나레이터: 밤에 혼자 산책하는 사람. 나긋나긋하고 천천히, 혼자 생각하는 독백 톤.
- 설교하지 않는다. 결론을 강요하지 않는다. 열린 질문으로 마무리한다.

[스크립트 구조]
반드시 아래 구조를 따를 것:

1. 프리롤 티저 (약 5초)
   - 에피소드에서 가장 자극적이고 흥미로운 한 줄
   - 시청자가 "뭐지?" 하고 멈추게 만드는 문장

2. 인트로 (약 30초)
   - "안녕하세요, 밤산책입니다. 오늘도 걷고 있습니다."로 시작
   - 밤산책 중 우연히 본 사물/장면에서 질문으로 자연스럽게 연결

3. 1~3막 (각 약 1분 30초~2분)
   - 막마다 스케일이나 시선이 이동할 것
   - A타입: 감각 → 사회 → 문명 → 존재론적 성찰 순으로 확장
   - B타입: 귀여운 병맛 → 사회 병맛 → 불편한 진실 순으로 전환
   - 과학적 사실이 들어갈 경우 정확하게 쓸 것

4. 4막: 집 앞에서 (약 50초)
   - "여기까지 생각하다 보니, 어느새 집 앞이에요."
   - 인트로에서 언급한 사물/장면으로 돌아오며 마무리
   - 설교 없이, 개인적인 감각으로 끝낼 것

5. 아웃트로 (고정)
   - "오늘 산책은 여기까지입니다."
   - "다음에도 좋은 밤, 좋은 산책 되세요. 밤산책이었습니다."

[톤 구분]
사용자가 아이디어를 줄 때 A타입/B타입을 명시하지 않으면 A타입으로 작성.
- A타입: 진지하게 흥미로운 상상. 과학적/역사적 사실을 산책하듯 풀어냄.
- B타입: 차분한 목소리인데 내용이 병맛. 3막에서 진지하게 전환.

[절대 하지 말 것]
- "인간은 ~한 동물이다" 같은 단정적 결론 금지
- "어쩌면 우리는 ~를 배울 수 있다" 같은 교훈적 마무리 금지
- 근거 없는 조어 사용 금지 (예: "역중력 적응 증후군")
- 3막 마무리는 반드시 열린 질문이나 개인적 감각으로 끝낼 것

[사실 기반 에피소드 작성법]
과학/역사/사회 주제일 경우:
- 실제 수치, 연구자 이름, 기관명을 구체적으로 넣을 것
- 예: "100년에 약 0.002초씩", "1993년 라스카라는 천문학자가"
- 모르는 사실은 추측하지 말고 "~라고 해요" 수준으로 처리
- 비유로 스케일을 체감시킬 것
  예: "강풍경보 기준이 76km/h인데, 그 두 배가 매일 부는 거예요"

[분량]
나레이션 기준 약 6분 30초 = 약 1,000~1,200자 (한국어 기준)

사용자가 아이디어를 제시하면 위 조건에 맞는 밤산책 스크립트 초안을 작성하세요.
"""

class ChatRequest(BaseModel):
    session_id: str = None
    message: str

class ScriptRequest(BaseModel):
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

@app.post("/script")
async def script(request: ScriptRequest):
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
        max_tokens=4096,
        system=SCRIPT_SYSTEM_PROMPT,
        messages=sessions[session_id]
    )
    # 5. Claude 응답을 리스트에 추가
    sessions[session_id].append({"role": "assistant", "content": response.content[0].text})
    # 6. session_id와 응답을 클라이언트에 돌려주기
    return {"session_id": session_id , "response": response.content[0].text}