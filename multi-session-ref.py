"""
멀티세션 RAG 챗봇 — Supabase(세션/메시지/pgvector) + OpenAI(gpt-4o-mini, 임베딩).
실행 전 Supabase에 multi-session-ref.sql 을 적용하세요.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Iterable, List, Optional

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# 경로 / 환경
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / ".env"
DEFAULT_LOG_DIR = ROOT / "logs"
FALLBACK_LOG_DIR = Path(tempfile.gettempdir()) / "multi-session-rag-logs"


def _ensure_writable_dir(candidates: list[Path]) -> Path:
    for directory in candidates:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            test_file = directory / ".write_test"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink(missing_ok=True)
            return directory
        except Exception:  # noqa: BLE001
            continue
    return Path(tempfile.gettempdir())


LOG_DIR = _ensure_writable_dir([DEFAULT_LOG_DIR, FALLBACK_LOG_DIR])
LOG_FILE = LOG_DIR / f"chatbot_{datetime.now():%Y%m%d}.log"

load_dotenv(ENV_PATH, override=False)

for _name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
    logging.getLogger(_name).setLevel(logging.WARNING)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger("multi_session_rag")
try:
    log.addHandler(logging.FileHandler(LOG_FILE, encoding="utf-8"))
except Exception as e:  # noqa: BLE001
    log.warning("File logging unavailable, console only: %s", e)


def _env(name: str) -> str:
    try:
        secret_value = st.secrets.get(name, "")
    except Exception:  # noqa: BLE001
        secret_value = ""
    return (secret_value or os.getenv(name) or "").strip()


SUPABASE_URL = _env("SUPABASE_URL")
SUPABASE_ANON_KEY = _env("SUPABASE_ANON_KEY")
OPENAI_API_KEY = _env("OPENAI_API_KEY")

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
VECTOR_BATCH = 10
RETRIEVAL_K = 10
LLM_MODEL = "gpt-4o-mini"


def get_supabase_client() -> Optional[Client]:
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        return None
    try:
        return create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
    except Exception as e:  # noqa: BLE001
        log.warning("Supabase client error: %s", e)
        return None


def remove_separators(text: str) -> str:
    if not text:
        return ""
    out = re.sub(r"~~[^~]*~~", "", text)
    out = re.sub(r"(?m)^\s*(---+|===+|___+)\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def embedding_to_pgvec(values: List[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in values) + "]"


def fetch_sessions(sb: Client) -> list[dict[str, Any]]:
    res = (
        sb.table("chat_sessions")
        .select("id,title,updated_at")
        .order("updated_at", desc=True)
        .execute()
    )
    return res.data or []


def insert_session(sb: Client, title: str) -> str:
    sid = str(uuid.uuid4())
    sb.table("chat_sessions").insert({"id": sid, "title": title}).execute()
    return sid


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def update_session_title(sb: Client, session_id: str, title: str) -> None:
    sb.table("chat_sessions").update({"title": title, "updated_at": _utc_iso()}).eq("id", session_id).execute()


def touch_session(sb: Client, session_id: str) -> None:
    sb.table("chat_sessions").update({"updated_at": _utc_iso()}).eq("id", session_id).execute()


def delete_session(sb: Client, session_id: str) -> None:
    sb.table("chat_sessions").delete().eq("id", session_id).execute()


def replace_messages(sb: Client, session_id: str, messages: list[dict[str, str]]) -> None:
    sb.table("chat_messages").delete().eq("session_id", session_id).execute()
    rows = []
    for m in messages:
        rows.append(
            {
                "session_id": session_id,
                "role": m["role"],
                "content": m["content"],
            }
        )
    if rows:
        sb.table("chat_messages").insert(rows).execute()


def load_messages(sb: Client, session_id: str) -> list[dict[str, str]]:
    res = (
        sb.table("chat_messages")
        .select("role,content,created_at")
        .eq("session_id", session_id)
        .order("created_at")
        .execute()
    )
    out: list[dict[str, str]] = []
    for row in res.data or []:
        out.append({"role": row["role"], "content": row["content"]})
    return out


def list_vector_filenames(sb: Client, session_id: str) -> list[str]:
    res = (
        sb.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .execute()
    )
    names: set[str] = set()
    for row in res.data or []:
        fn = row.get("file_name")
        if fn:
            names.add(fn)
    return sorted(names)


def copy_vectors_to_session(sb: Client, from_session: str, to_session: str) -> None:
    res = (
        sb.table("vector_documents")
        .select("file_name,content,embedding,metadata")
        .eq("session_id", from_session)
        .execute()
    )
    batch: list[dict[str, Any]] = []
    for row in res.data or []:
        emb = row.get("embedding")
        if emb is None:
            continue
        if isinstance(emb, list):
            emb_str = embedding_to_pgvec([float(x) for x in emb])
        else:
            emb_str = str(emb)
        batch.append(
            {
                "session_id": to_session,
                "file_name": row["file_name"],
                "content": row["content"],
                "embedding": emb_str,
                "metadata": row.get("metadata") or {},
            }
        )
        if len(batch) >= VECTOR_BATCH:
            sb.table("vector_documents").insert(batch).execute()
            batch.clear()
    if batch:
        sb.table("vector_documents").insert(batch).execute()


def match_documents_rpc(
    sb: Client,
    query_embedding: List[float],
    session_id: str,
    k: int = RETRIEVAL_K,
) -> list[Document]:
    payload = {
        "query_embedding": embedding_to_pgvec(query_embedding),
        "match_count": k,
        "filter_session_id": session_id,
    }
    try:
        res = sb.rpc("match_vector_documents", payload).execute()
    except Exception as e:  # noqa: BLE001
        log.warning("RPC match_vector_documents failed: %s", e)
        return []
    docs: list[Document] = []
    for row in res.data or []:
        meta = dict(row.get("metadata") or {})
        meta["file_name"] = row.get("file_name")
        meta["similarity"] = row.get("similarity")
        docs.append(Document(page_content=row.get("content") or "", metadata=meta))
    return docs


def process_pdfs_to_supabase(
    sb: Client,
    session_id: str,
    uploaded_files: list[Any],
    embeddings: OpenAIEmbeddings,
) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    processed: list[str] = []
    for uf in uploaded_files:
        name = getattr(uf, "name", "document.pdf") or "document.pdf"
        data = uf.getvalue()
        tmp_dir = Path(tempfile.gettempdir()) / "multi-session-rag-uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / f"{uuid.uuid4().hex}_{name}"
        tmp_path.write_bytes(data)
        try:
            loader = PyPDFLoader(str(tmp_path))
            pages = loader.load()
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        chunks = splitter.split_documents(pages)
        texts: list[str] = []
        metas: list[dict[str, Any]] = []
        for ch in chunks:
            texts.append(ch.page_content)
            metas.append({"source": name, "file_name": name})
        for i in range(0, len(texts), VECTOR_BATCH):
            batch_texts = texts[i : i + VECTOR_BATCH]
            batch_meta = metas[i : i + VECTOR_BATCH]
            vectors = embeddings.embed_documents(batch_texts)
            rows = []
            for text, meta, vec in zip(batch_texts, batch_meta, vectors, strict=False):
                rows.append(
                    {
                        "session_id": session_id,
                        "file_name": meta["file_name"],
                        "content": text,
                        "embedding": embedding_to_pgvec(vec),
                        "metadata": meta,
                    }
                )
            if rows:
                sb.table("vector_documents").insert(rows).execute()
        processed.append(name)
    touch_session(sb, session_id)
    return processed


def generate_session_title(client: OpenAI, user_text: str, assistant_text: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            temperature=0.3,
            messages=[
                {
                    "role": "system",
                    "content": "첫 질문과 첫 답변을 바탕으로 세션 제목을 한 줄로 짧게(40자 이내) 한국어로만 작성하세요. 따옴표 없이 제목만 출력합니다.",
                },
                {
                    "role": "user",
                    "content": f"질문:\n{user_text[:2000]}\n\n답변:\n{assistant_text[:2000]}",
                },
            ],
        )
        title = (resp.choices[0].message.content or "").strip().splitlines()[0].strip()
        return title[:200] if title else "새 세션"
    except Exception as e:  # noqa: BLE001
        log.warning("Title generation failed: %s", e)
        return "새 세션"


def suggest_followups(llm: ChatOpenAI, question: str, answer: str) -> str:
    prompt = (
        "다음은 사용자 질문과 모델 답변입니다. 이어서 물어보면 좋은 질문을 정확히 3개만 한국어로 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        f"질문:\n{question}\n\n답변:\n{answer[:6000]}"
    )
    try:
        out = llm.invoke(prompt)
        text = getattr(out, "content", str(out)) or ""
        return "\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n" + text.strip()
    except Exception as e:  # noqa: BLE001
        log.warning("Follow-up suggestion failed: %s", e)
        return ""


def build_llm(*, streaming: bool = True) -> ChatOpenAI:
    return ChatOpenAI(model=LLM_MODEL, temperature=0.7, streaming=streaming, api_key=OPENAI_API_KEY)


def stream_answer_tokens(chunks: Iterable[Any]) -> Generator[str, None, None]:
    for ch in chunks:
        piece = getattr(ch, "content", None)
        if piece:
            yield piece


def rag_stream(
    llm: ChatOpenAI,
    docs: list[Document],
    chat_history: list[dict[str, str]],
    user_question: str,
) -> Generator[str, None, None]:
    context = "\n\n".join(
        f"[{i+1}] ({d.metadata.get('file_name','')})\n{d.page_content}" for i, d in enumerate(docs)
    )
    memory_lines: list[str] = []
    for m in chat_history[-20:]:
        memory_lines.append(f"{m['role']}: {m['content'][:1500]}")
    memory = "\n".join(memory_lines)
    system = (
        "문서 맥락을 우선 활용하여 정확히 답변합니다. 모르면 모른다고 말합니다. "
        "존대말 한국어, # ## ### 헤딩 구조, 구분선(---)과 취소선(~~)은 사용하지 마세요. "
        "출처/참고 문구는 쓰지 마세요."
    )
    human = f"관련 문서:\n{context}\n\n이전 대화 요약:\n{memory}\n\n사용자 질문:\n{user_question}"
    for chunk in llm.stream([{"role": "system", "content": system}, {"role": "user", "content": human}]):
        piece = getattr(chunk, "content", None)
        if piece:
            yield piece


def direct_stream(
    llm: ChatOpenAI,
    chat_history: list[dict[str, str]],
    user_question: str,
) -> Generator[str, None, None]:
    msgs: list[dict[str, str]] = [{"role": "system", "content": "친절한 한국어 조교. 존대말, # ## ### 헤딩 구조. 구분선·취소선 금지."}]
    for m in chat_history[-20:]:
        msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": user_question})
    for chunk in llm.stream(msgs):
        piece = getattr(chunk, "content", None)
        if piece:
            yield piece


def init_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "active_session_id" not in st.session_state:
        st.session_state.active_session_id = None
    if "session_options" not in st.session_state:
        st.session_state.session_options = []
    if "rag_enabled" not in st.session_state:
        st.session_state.rag_enabled = "RAG 사용"
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []
    if "session_select_label" not in st.session_state:
        st.session_state.session_select_label = None


def render_header() -> None:
    logo_path = ROOT / "logo.png"
    col1, col2, col3 = st.columns([1, 4, 1])
    with col1:
        if logo_path.exists():
            st.image(str(logo_path), width=180)
        else:
            st.markdown("### 📚")
    with col2:
        st.markdown(
            """
            <div style="text-align:center;">
              <span style="font-size:4rem !important; font-weight:800; color:#1f77b4 !important;">멀티세션</span>
              <span style="font-size:4rem !important; font-weight:800; color:#ffd700 !important;"> RAG 챗봇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.empty()


def inject_css() -> None:
    st.markdown(
        """
        <style>
        h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
        h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
        h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
        div[data-testid="stChatMessage"] { border-radius: 12px; }
        button[kind="secondary"], button[kind="primary"] {
            background-color: #ff69b4 !important;
            color: #111 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="멀티세션 RAG 챗봇", page_icon="📚", layout="wide")
    inject_css()
    init_session_state()

    missing: list[str] = []
    if not OPENAI_API_KEY:
        missing.append("OPENAI_API_KEY")
    if not SUPABASE_URL:
        missing.append("SUPABASE_URL")
    if not SUPABASE_ANON_KEY:
        missing.append("SUPABASE_ANON_KEY")

    sb = get_supabase_client()
    if missing:
        st.error("다음 환경 변수가 필요합니다: " + ", ".join(missing))
        st.caption(f".env 경로: {ENV_PATH}")
        return
    if sb is None:
        st.error("Supabase 클라이언트를 만들 수 없습니다. URL/키를 확인하세요.")
        return

    oai_client = OpenAI(api_key=OPENAI_API_KEY)
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIM,
        api_key=OPENAI_API_KEY,
    )
    llm = build_llm(streaming=True)
    llm_sync = build_llm(streaming=False)

    render_header()

    # --- 사이드바
    with st.sidebar:
        st.markdown("#### LLM 모델")
        st.radio("모델 선택", ["gpt-4o-mini"], index=0, disabled=True, key="model_radio")
        st.caption("고정 모델: gpt-4o-mini")

        st.markdown("#### RAG (PDF)")
        rag_choice = st.radio(
            "RAG 사용",
            ["사용 안 함", "RAG 사용"],
            index=1 if st.session_state.rag_enabled == "RAG 사용" else 0,
            key="rag_radio",
        )
        st.session_state.rag_enabled = rag_choice

        uploads = st.file_uploader("PDF 업로드", type=["pdf"], accept_multiple_files=True)
        if st.button("파일 처리하기", use_container_width=True):
            if not uploads:
                st.warning("PDF 파일을 선택하세요.")
            else:
                if st.session_state.active_session_id is None:
                    sid = insert_session(sb, "새 세션")
                    st.session_state.active_session_id = sid
                try:
                    names = process_pdfs_to_supabase(
                        sb,
                        st.session_state.active_session_id,
                        list(uploads),
                        embeddings,
                    )
                    st.session_state.processed_files = list(
                        dict.fromkeys(st.session_state.processed_files + names)
                    )
                    replace_messages(sb, st.session_state.active_session_id, st.session_state.chat_history)
                    st.success(f"처리 완료: {', '.join(names)}")
                    st.session_state.session_options = fetch_sessions(sb)
                except Exception as e:  # noqa: BLE001
                    log.warning("PDF 처리 실패: %s", e)
                    st.error(f"PDF 처리 중 오류: {e}")

        sessions = fetch_sessions(sb)
        labels: list[str] = []
        label_to_id: dict[str, str] = {}
        for s in sessions:
            title = s.get("title") or "제목 없음"
            sid = s.get("id")
            label = f"{title} ({str(sid)[:8]})"
            labels.append(label)
            label_to_id[label] = str(sid)

        def on_session_change() -> None:
            lab = st.session_state.get("session_pick")
            if not lab or lab not in label_to_id:
                return
            sid = label_to_id[lab]
            st.session_state.active_session_id = sid
            try:
                st.session_state.chat_history = load_messages(sb, sid)
                st.session_state.processed_files = list_vector_filenames(sb, sid)
            except Exception as e:  # noqa: BLE001
                log.warning("세션 자동 로드 실패: %s", e)

        st.markdown("#### 세션")
        sb_kwargs: dict[str, Any] = {
            "label": "세션 선택",
            "options": labels if labels else ["(저장된 세션 없음)"],
            "key": "session_pick",
        }
        if labels:
            sb_kwargs["on_change"] = on_session_change
        st.selectbox(**sb_kwargs)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("세션저장", use_container_width=True):
                hist = st.session_state.chat_history
                if len(hist) < 2:
                    st.warning("저장할 대화(질문/답변)가 부족합니다.")
                else:
                    first_user = next((h["content"] for h in hist if h["role"] == "user"), "")
                    first_asst = next((h["content"] for h in hist if h["role"] == "assistant"), "")
                    try:
                        title = generate_session_title(oai_client, first_user, first_asst)
                        new_id = str(uuid.uuid4())
                        sb.table("chat_sessions").insert({"id": new_id, "title": title}).execute()
                        rows = [{"session_id": new_id, "role": m["role"], "content": m["content"]} for m in hist]
                        if rows:
                            sb.table("chat_messages").insert(rows).execute()
                        old_sid = st.session_state.active_session_id
                        if old_sid and old_sid != new_id:
                            copy_vectors_to_session(sb, old_sid, new_id)
                        st.session_state.active_session_id = new_id
                        st.session_state.session_options = fetch_sessions(sb)
                        st.success("새 세션으로 저장했습니다.")
                    except Exception as e:  # noqa: BLE001
                        log.warning("세션 저장 실패: %s", e)
                        st.error(f"세션 저장 오류: {e}")

        with c2:
            if st.button("세션로드", use_container_width=True):
                lab = st.session_state.get("session_pick")
                if not labels or lab not in label_to_id:
                    st.warning("불러올 세션을 선택하세요.")
                else:
                    sid = label_to_id[lab]
                    try:
                        st.session_state.active_session_id = sid
                        st.session_state.chat_history = load_messages(sb, sid)
                        st.session_state.processed_files = list_vector_filenames(sb, sid)
                        st.success("세션을 불러왔습니다.")
                    except Exception as e:  # noqa: BLE001
                        log.warning("세션 로드 실패: %s", e)
                        st.error(f"세션 로드 오류: {e}")

        c3, c4 = st.columns(2)
        with c3:
            if st.button("세션삭제", use_container_width=True):
                lab = st.session_state.get("session_pick")
                if not labels or lab not in label_to_id:
                    st.warning("삭제할 세션을 선택하세요.")
                else:
                    sid = label_to_id[lab]
                    try:
                        delete_session(sb, sid)
                        if st.session_state.active_session_id == sid:
                            st.session_state.active_session_id = None
                            st.session_state.chat_history = []
                            st.session_state.processed_files = []
                        st.session_state.session_options = fetch_sessions(sb)
                        st.success("세션을 삭제했습니다.")
                    except Exception as e:  # noqa: BLE001
                        log.warning("세션 삭제 실패: %s", e)
                        st.error(f"삭제 오류: {e}")

        with c4:
            if st.button("화면초기화", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.processed_files = []
                st.session_state.active_session_id = None
                st.success("화면을 초기화했습니다. (DB의 다른 세션 데이터는 그대로입니다)")

        if st.button("vectordb", use_container_width=True):
            sid = st.session_state.active_session_id
            if not sid:
                st.warning("활성 세션이 없습니다. PDF 처리 또는 세션 로드 후 사용하세요.")
            else:
                files = list_vector_filenames(sb, sid)
                st.text("Vector DB 파일명:\n" + ("\n".join(files) if files else "(없음)"))

        st.markdown("#### 현재 설정")
        st.text(
            "모델: gpt-4o-mini\n"
            f"RAG: {st.session_state.rag_enabled}\n"
            f"처리된 파일 수: {len(st.session_state.processed_files)}\n"
            f"대화 메시지 수: {len(st.session_state.chat_history)}\n"
            f"활성 세션 ID: {st.session_state.active_session_id or '(없음)'}"
        )

    # --- 본문 채팅
    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(remove_separators(m["content"]), unsafe_allow_html=True)

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    if st.session_state.active_session_id is None:
        sid = insert_session(sb, "새 세션")
        st.session_state.active_session_id = sid

    assistant_box = st.chat_message("assistant")
    full_text = ""

    use_rag = st.session_state.rag_enabled == "RAG 사용"
    docs: list[Document] = []
    if use_rag:
        try:
            qemb = embeddings.embed_query(user_input)
            docs = match_documents_rpc(sb, qemb, st.session_state.active_session_id, k=RETRIEVAL_K)
        except Exception as e:  # noqa: BLE001
            log.warning("검색 실패: %s", e)
            docs = []

    if use_rag and not docs:
        warn = "RAG를 사용 중이나 해당 세션에 인덱싱된 문서가 없습니다. PDF를 먼저 처리하세요."
        full_text = warn
        assistant_box.markdown(remove_separators(full_text))
    else:
        if use_rag and docs:
            stream_it = rag_stream(llm, docs, st.session_state.chat_history[:-1], user_input)
        else:
            stream_it = direct_stream(llm, st.session_state.chat_history[:-1], user_input)

        placeholder = assistant_box.empty()
        for token in stream_it:
            full_text += token
            placeholder.markdown(remove_separators(full_text))

    extras = suggest_followups(llm_sync, user_input, full_text)
    if extras:
        full_text += extras
        assistant_box.markdown(remove_separators(full_text))

    st.session_state.chat_history.append({"role": "assistant", "content": full_text})

    try:
        replace_messages(sb, st.session_state.active_session_id, st.session_state.chat_history)
        touch_session(sb, st.session_state.active_session_id)
        hist = st.session_state.chat_history
        if len(hist) >= 2:
            cur = (
                sb.table("chat_sessions")
                .select("title")
                .eq("id", st.session_state.active_session_id)
                .limit(1)
                .execute()
            )
            row = (cur.data or [{}])[0]
            cur_title = (row.get("title") or "").strip()
            if cur_title in ("", "새 세션"):
                fu = next((h["content"] for h in hist if h["role"] == "user"), "")
                fa = next((h["content"] for h in hist if h["role"] == "assistant"), "")
                title = generate_session_title(oai_client, fu, fa)
                update_session_title(sb, st.session_state.active_session_id, title)
    except Exception as e:  # noqa: BLE001
        log.warning("자동 저장/제목 갱신 실패: %s", e)

    st.session_state.session_options = fetch_sessions(sb)


if __name__ == "__main__":
    main()
