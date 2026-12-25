import os 
from dotenv import load_dotenv
from datetime import datetime
from sqlalchemy import Boolean , DateTime , Integer , String , Text, create_engine, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase , Mapped, Session, mapped_column

load_dotenv(override = True)

engine = create_engine(os.getenv("DATABASE_URL") , pool_pre_ping =  True)

class Base(DeclarativeBase):
    pass

class ChatLog(Base):
    __tablename__ = "chat_logs"

    id:         Mapped[int]      = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    question:   Mapped[str]      = mapped_column(Text)
    answer:     Mapped[str]      = mapped_column(Text)
    filter_key: Mapped[str]      = mapped_column(String(32), default="none")
    blocked:    Mapped[bool]     = mapped_column(Boolean, default=False)
    cache_hit:  Mapped[bool]     = mapped_column(Boolean, default=False)
    sources:    Mapped[list]     = mapped_column(JSONB, default=list)
    latency_ms: Mapped[int]      = mapped_column(Integer, nullable=True)


def create_tables() -> None:
    Base.metadata.create_all(engine)

def save_chat(result: dict, filter_key: str = "none") -> int | None:
    """Save one result. Returns the new row id, or None if saving failed."""
    try:
        with Session(engine) as session:
            row = ChatLog(
                question=result["question"],
                answer=result["answer"],
                filter_key=filter_key,
                blocked=result["blocked"],
                cache_hit=result["cache_hit"],
                sources=result["sources"],
                latency_ms=result.get("latency_ms"),
            )
            session.add(row)
            session.commit()
            return row.id
    except Exception as e:
        print("save failed:", e)
        return None

def get_history(limit : int =20 ):
    with Session(engine) as session :
        return list(session.scalars(select(ChatLog).order_by(ChatLog.id.desc()).limit(limit)))

def get_stats() -> dict:
    with Session(engine) as session:
        total, hits, blocked, avg_ms = session.execute(select(
            func.count(ChatLog.id),
            func.count().filter(ChatLog.cache_hit),
            func.count().filter(ChatLog.blocked),
            func.avg(ChatLog.latency_ms),
        )).one()
    return {"total": total, "cache_hits": hits, "blocked": blocked,
            "avg_latency_ms": round(avg_ms or 0)}