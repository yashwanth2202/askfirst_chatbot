from database import SessionLocal
import os
import logging
from typing import List, Optional
from fastapi import FastAPI, Depends, HTTPException, Header, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pydantic import BaseModel
from datetime import datetime

# Import database layer
from database import init_db, get_db, Thread, Message, Memory

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize DB tables
init_db()

app = FastAPI(
    title="AI Chat App with Universal Memory Backend",
    description="FastAPI service managing chat history and extracting universal memories via LLMs.",
    version="1.0.0"
)

# Enable CORS for frontend flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Schemas
class ThreadCreate(BaseModel):
    title: Optional[str] = None

class ThreadResponse(BaseModel):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

class MessageCreate(BaseModel):
    content: str

class MessageResponse(BaseModel):
    id: int
    thread_id: int
    role: str
    content: str
    created_at: datetime

    class Config:
        from_attributes = True

class ThreadDetailResponse(ThreadResponse):
    messages: List[MessageResponse] = []

    class Config:
        from_attributes = True

class MemoryCreate(BaseModel):
    content: str

class MemoryResponse(BaseModel):
    id: int
    content: str
    created_at: datetime

    class Config:
        from_attributes = True

# Helper to resolve LLM configuration
def get_llm_config(
    x_llm_provider: Optional[str] = Header(None),
    x_gemini_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_groq_api_key: Optional[str] = Header(None)
):
    provider = x_llm_provider or os.getenv("LLM_PROVIDER", "gemini").lower()
    
    gemini_key = x_gemini_api_key or os.getenv("GEMINI_API_KEY")
    openai_key = x_openai_api_key or os.getenv("OPENAI_API_KEY")
    groq_key = x_groq_api_key or os.getenv("GROQ_API_KEY")

    return {
        "provider": provider,
        "gemini_key": gemini_key,
        "openai_key": openai_key,
        "groq_key": groq_key
    }

# LLM call function
def call_llm(provider: str, keys: dict, system_instruction: str, history: List[dict], user_message: str) -> str:
    """
    Unified LLM call supporting Gemini, OpenAI, and Groq.
    """
    if provider == "gemini":
        api_key = keys.get("gemini_key")
        if not api_key:
            raise ValueError("Gemini API key not configured.")
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        
        # Configure model with system instruction
        model = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            system_instruction=system_instruction
        )
        
        # Format history for Gemini
        contents = []
        for msg in history:
            role = "user" if msg["role"] == "user" else "model"
            contents.append({"role": role, "parts": [msg["content"]]})
        contents.append({"role": "user", "parts": [user_message]})
        
        response = model.generate_content(contents)
        return response.text

    elif provider == "openai":
        api_key = keys.get("openai_key")
        if not api_key:
            raise ValueError("OpenAI API key not configured.")
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        
        messages = [{"role": "system", "content": system_instruction}]
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_message})
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages
        )
        return response.choices[0].message.content

    elif provider == "groq":
        api_key = keys.get("groq_key")
        if not api_key:
            raise ValueError("Groq API key not configured.")
        from openai import OpenAI
        # Groq uses an OpenAI-compatible SDK
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )
        
        messages = [{"role": "system", "content": system_instruction}]
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_message})
        
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages
        )
        return response.choices[0].message.content

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

# Background task to extract and save universal memories
def extract_and_save_memories(user_msg: str, assistant_msg: str, provider: str, keys: dict):
    # Retrieve existing memories from db locally to pass into prompt
    db = SessionLocal()
    try:
        memories = db.query(Memory).all()
        existing_memories_bulleted = "\n".join([f"- {m.content}" for m in memories]) if memories else "None"
        
        prompt = f"""Analyze the following chat turn between a user and an AI assistant.
Extract any long-term facts, preferences, constraints, or context about the user that should be remembered across sessions.
For example: user's name, their programming preferences, projects they are working on, their job/studies, location, goals, etc.

CRITICAL RULES:
1. Do NOT extract facts that are already in the existing memories list below.
2. Return ONLY a list of new facts, one per line, starting with a dash (-).
3. If no new facts or details are present, respond with ONLY the word "NONE".
4. Be concise. Each fact should be a single clear statement (e.g., "User's favorite language is Python").
5. Do not include introductory text, explanations, or metadata.

Existing memories:
{existing_memories_bulleted}

Chat turn:
User: {user_msg}
Assistant: {assistant_msg}

New facts:"""

        # Generate using standard LLM call with empty/simple system instruction
        system_instruction = "You are a factual information extraction system. You only output extracted facts as a bulleted list or 'NONE'."
        
        response_text = call_llm(
            provider=provider,
            keys=keys,
            system_instruction=system_instruction,
            history=[],
            user_message=prompt
        )
        
        logger.info(f"Memory extraction response: {response_text.strip()}")
        
        if response_text and "NONE" not in response_text.upper():
            lines = response_text.strip().split("\n")
            for line in lines:
                line = line.strip()
                if line.startswith("-"):
                    fact = line.lstrip("-").strip()
                elif line.startswith("*"):
                    fact = line.lstrip("*").strip()
                else:
                    fact = line
                
                if fact and len(fact) > 3:
                    # Check if already exists in db (avoid duplicates case-insensitively)
                    exists = db.query(Memory).filter(Memory.content.ilike(fact)).first()
                    if not exists:
                        new_memory = Memory(content=fact)
                        db.add(new_memory)
            db.commit()
            logger.info("New memories successfully added to database.")
    except Exception as e:
        logger.error(f"Error extracting memories: {e}")
    finally:
        db.close()

# API Endpoints

@app.post("/threads", response_model=ThreadResponse)
def create_thread(thread: ThreadCreate, db: Session = Depends(get_db)):
    db_thread = Thread(title=thread.title or "New Chat")
    db.add(db_thread)
    db.commit()
    db.refresh(db_thread)
    return db_thread

@app.get("/threads", response_model=List[ThreadResponse])
def get_threads(db: Session = Depends(get_db)):
    return db.query(Thread).order_by(Thread.updated_at.desc()).all()

@app.get("/threads/{thread_id}", response_model=ThreadDetailResponse)
def get_thread(thread_id: int, db: Session = Depends(get_db)):
    db_thread = db.query(Thread).filter(Thread.id == thread_id).first()
    if not db_thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    return db_thread

@app.delete("/threads/{thread_id}")
def delete_thread(thread_id: int, db: Session = Depends(get_db)):
    db_thread = db.query(Thread).filter(Thread.id == thread_id).first()
    if not db_thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    db.delete(db_thread)
    db.commit()
    return {"message": "Thread deleted successfully"}

@app.post("/threads/{thread_id}/messages", response_model=MessageResponse)
def create_message(
    thread_id: int,
    payload: MessageCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    llm_config: dict = Depends(get_llm_config)
):
    # Verify thread exists
    db_thread = db.query(Thread).filter(Thread.id == thread_id).first()
    if not db_thread:
        raise HTTPException(status_code=404, detail="Thread not found")

    # 1. Save user message
    user_msg = Message(thread_id=thread_id, role="user", content=payload.content)
    db.add(user_msg)
    
    # Update thread timestamp
    db_thread.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(user_msg)

    # 2. Get past chat history for LLM context (exclude current user message to pass separately)
    history_messages = db.query(Message).filter(
        Message.thread_id == thread_id,
        Message.id != user_msg.id
    ).order_by(Message.created_at.asc()).all()
    
    history_list = [{"role": msg.role, "content": msg.content} for msg in history_messages]

    # 3. Retrieve all universal memories to inject into system prompt
    memories = db.query(Memory).all()
    if memories:
        memories_text = "\n".join([f"- {m.content}" for m in memories])
    else:
        memories_text = "No memories retrieved yet."

    system_instruction = f"""You are a helpful, professional, and friendly AI assistant.
You possess a 'Universal Memory' feature: details you learn about the user in one thread persist across all other chat threads.
Here are the facts you currently remember about the user:
{memories_text}

Guidelines:
1. Refer to these facts naturally if they are relevant to the user's prompt (e.g. if the user says 'what projects should I work on?' and you know they like Python, recommend Python projects).
2. Do NOT mention details out of context.
3. If the user asks what you know about them, you can list the current facts from your memory.
4. Keep answers engaging, helpful, and concise.
"""

    # 4. Generate AI response
    try:
        assistant_content = call_llm(
            provider=llm_config["provider"],
            keys=llm_config,
            system_instruction=system_instruction,
            history=history_list,
            user_message=payload.content
        )
    except Exception as e:
        logger.error(f"LLM Call failed: {e}")
        # Rollback or handle gracefully
        db.delete(user_msg)
        db.commit()
        raise HTTPException(status_code=500, detail=str(e))

    # 5. Save assistant message
    assistant_msg = Message(thread_id=thread_id, role="assistant", content=assistant_content)
    db.add(assistant_msg)
    
    # Update thread updated_at
    db_thread.updated_at = datetime.utcnow()
    
    # Auto-generate thread title if it's the first message and still has default name
    if db_thread.title == "New Chat" and len(db_thread.messages) <= 2:
        # Simple title generation: first 4 words or a simple summary
        words = payload.content.split()
        title = " ".join(words[:4]) + ("..." if len(words) > 4 else "")
        db_thread.title = title

    db.commit()
    db.refresh(assistant_msg)

    # 6. Run background task to analyze new turn and extract memories
    background_tasks.add_task(
        extract_and_save_memories,
        user_msg=payload.content,
        assistant_msg=assistant_content,
        provider=llm_config["provider"],
        keys=llm_config
    )

    return assistant_msg

# Memory Management API
@app.get("/memories", response_model=List[MemoryResponse])
def get_memories(db: Session = Depends(get_db)):
    return db.query(Memory).order_by(Memory.created_at.desc()).all()

@app.post("/memories", response_model=MemoryResponse)
def create_memory(memory: MemoryCreate, db: Session = Depends(get_db)):
    # Check for duplicate
    exists = db.query(Memory).filter(Memory.content.ilike(memory.content)).first()
    if exists:
        raise HTTPException(status_code=400, detail="Memory already exists.")
    db_memory = Memory(content=memory.content)
    db.add(db_memory)
    db.commit()
    db.refresh(db_memory)
    return db_memory

@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: int, db: Session = Depends(get_db)):
    db_memory = db.query(Memory).filter(Memory.id == memory_id).first()
    if not db_memory:
        raise HTTPException(status_code=404, detail="Memory not found")
    db.delete(db_memory)
    db.commit()
    return {"message": "Memory deleted successfully"}

@app.delete("/memories")
def clear_all_memories(db: Session = Depends(get_db)):
    db.query(Memory).delete()
    db.commit()
    return {"message": "All memories cleared successfully"}


# Run direct script
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
