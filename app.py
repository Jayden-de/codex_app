import math
import re
from collections import Counter

import streamlit as st


st.set_page_config(
    page_title="사내문서 RAG 챗봇",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def read_text_file(uploaded_file):
    data = uploaded_file.read()
    for encoding in ("utf-8", "cp949", "euc-kr"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def read_pdf_file(uploaded_file):
    try:
        from pypdf import PdfReader
    except ImportError:
        st.warning("PDF를 읽으려면 pypdf 설치가 필요합니다. TXT 또는 MD 파일은 바로 사용할 수 있습니다.")
        return ""

    reader = PdfReader(uploaded_file)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def read_docx_file(uploaded_file):
    try:
        from docx import Document
    except ImportError:
        st.warning("DOCX를 읽으려면 python-docx 설치가 필요합니다. TXT 또는 MD 파일은 바로 사용할 수 있습니다.")
        return ""

    document = Document(uploaded_file)
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith((".txt", ".md")):
        return read_text_file(uploaded_file)
    if name.endswith(".pdf"):
        return read_pdf_file(uploaded_file)
    if name.endswith(".docx"):
        return read_docx_file(uploaded_file)
    return ""


def split_text(text, chunk_size=800, overlap=120):
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        next_start = end - overlap
        start = next_start if next_start > start else end
    return chunks


def tokenize(text):
    return re.findall(r"[0-9A-Za-z가-힣]+", text.lower())


def score_chunk(query_tokens, chunk_tokens):
    if not query_tokens or not chunk_tokens:
        return 0.0

    query_counts = Counter(query_tokens)
    chunk_counts = Counter(chunk_tokens)
    shared_words = set(query_counts) & set(chunk_counts)
    if not shared_words:
        return 0.0

    dot = sum(query_counts[word] * chunk_counts[word] for word in shared_words)
    query_norm = math.sqrt(sum(count * count for count in query_counts.values()))
    chunk_norm = math.sqrt(sum(count * count for count in chunk_counts.values()))
    return dot / (query_norm * chunk_norm)


def keyword_scores(question, chunks):
    query_tokens = tokenize(question)
    scores = []
    for chunk in chunks:
        chunk_tokens = tokenize(chunk["text"])
        scores.append(score_chunk(query_tokens, chunk_tokens))
    return scores


def keyword_search_chunks(question, chunks, limit=5):
    scores = keyword_scores(question, chunks)
    scored = [
        {**chunk, "score": score, "keyword_score": score, "vector_score": 0.0}
        for chunk, score in zip(chunks, scores)
        if score > 0
    ]
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:limit]


def vector_scores(question, chunks):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        return None

    documents = [chunk["text"] for chunk in chunks]
    if not documents:
        return []

    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None)
    document_vectors = vectorizer.fit_transform(documents)
    question_vector = vectorizer.transform([question])
    return cosine_similarity(question_vector, document_vectors).flatten().tolist()


def vector_search_chunks(question, chunks, limit=5):
    scores = vector_scores(question, chunks)
    if scores is None:
        return keyword_search_chunks(question, chunks, limit), "키워드 검색"
    if not scores:
        return [], "벡터 검색"

    similarities = scores
    ranked_indexes = sorted(
        range(len(similarities)),
        key=lambda index: similarities[index],
        reverse=True,
    )
    results = []
    for chunk_index in ranked_indexes:
        score = float(similarities[chunk_index])
        if score <= 0:
            continue
        results.append(
            {
                **chunks[chunk_index],
                "score": score,
                "vector_score": score,
                "keyword_score": 0.0,
            }
        )
        if len(results) >= limit:
            break

    return results, "벡터 검색"


def min_max_normalize(scores):
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)
    if max_score == min_score:
        return [1.0 if score > 0 else 0.0 for score in scores]

    return [(score - min_score) / (max_score - min_score) for score in scores]


def hybrid_search_chunks(question, chunks, limit=5, vector_weight=0.7):
    raw_vector_scores = vector_scores(question, chunks)
    if raw_vector_scores is None:
        return keyword_search_chunks(question, chunks, limit), "키워드 검색"

    raw_keyword_scores = keyword_scores(question, chunks)
    vector_score_list = min_max_normalize(raw_vector_scores)
    keyword_score_list = min_max_normalize(raw_keyword_scores)
    keyword_weight = 1.0 - vector_weight

    scored = []
    for chunk, vector_score, keyword_score in zip(
        chunks, vector_score_list, keyword_score_list
    ):
        score = (vector_score * vector_weight) + (keyword_score * keyword_weight)
        if score <= 0:
            continue
        scored.append(
            {
                **chunk,
                "score": score,
                "vector_score": vector_score,
                "keyword_score": keyword_score,
            }
        )

    return sorted(scored, key=lambda item: item["score"], reverse=True)[:limit], "하이브리드 검색"


def get_secret_openai_api_key():
    try:
        return st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        return ""


def get_secret_gemini_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""


def extract_answer_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                text_parts.append(item["text"])
            elif hasattr(item, "text") and isinstance(item.text, str):
                text_parts.append(item.text)
        return "\n\n".join(text_parts)

    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]

    if hasattr(content, "text") and isinstance(content.text, str):
        return content.text

    return str(content)


def build_answer_prompt(question, results):
    context = "\n\n".join(
        f"[{index + 1}] {result['file_name']}\n{result['text']}"
        for index, result in enumerate(results)
    )
    return f"질문: {question}\n\n검색된 문서:\n{context}"


def generate_openai_answer(question, results, api_key, model):
    if not api_key:
        return ""

    try:
        from openai import OpenAI
    except ImportError:
        st.info("AI 답변을 사용하려면 openai 패키지 설치가 필요합니다.")
        return ""

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "너는 사내문서 검색 결과를 근거로만 답변하는 한국어 업무 도우미야. "
                    "모르면 모른다고 말해. 답변은 한국어 Markdown 본문 텍스트로만 작성해."
                ),
            },
            {
                "role": "user",
                "content": build_answer_prompt(question, results),
            },
        ],
        temperature=0.2,
    )
    return extract_answer_text(response.choices[0].message.content)


def generate_gemini_answer(question, results, api_key, model):
    if not api_key:
        return ""

    try:
        from google import genai
    except ImportError:
        st.info("Gemini 답변을 사용하려면 google-genai 패키지 설치가 필요합니다.")
        return ""

    instruction = (
        "너는 사내문서 검색 결과를 근거로만 답변하는 한국어 업무 도우미야. "
        "모르면 모른다고 말해. 답변은 한국어 Markdown 본문 텍스트로만 작성해."
    )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=f"{instruction}\n\n{build_answer_prompt(question, results)}",
    )
    return extract_answer_text(getattr(response, "text", ""))


def generate_answer(question, results, provider, api_key, model):
    if provider == "OpenAI":
        return generate_openai_answer(question, results, api_key, model)
    if provider == "Gemini":
        return generate_gemini_answer(question, results, api_key, model)
    return ""


st.title("사내문서 RAG 챗봇")
st.markdown("## 검색 설정")
top_k = st.slider(
    "검색 결과 개수",
    min_value=1,
    max_value=10,
    value=5,
    key="main_top_k",
)
vector_weight = st.slider(
    "벡터 검색 반영 비율",
    min_value=0,
    max_value=100,
    value=70,
    step=10,
    key="main_vector_weight",
    help="높을수록 TF-IDF 벡터 검색을 더 많이 반영하고, 낮을수록 키워드 일치를 더 많이 반영합니다.",
)
st.info(f"현재 검색 설정: 결과 {top_k}개, 벡터 {vector_weight}%, 키워드 {100 - vector_weight}%")
st.caption("API 키가 없어도 업로드한 문서를 하이브리드 검색으로 찾을 수 있습니다.")

st.markdown("## AI 답변 설정")
answer_mode = st.radio(
    "답변 방식",
    ["검색 결과만 보기", "OpenAI", "Gemini"],
    horizontal=True,
    key="answer_mode",
)
api_key = ""
model = ""
if answer_mode != "검색 결과만 보기":
    if answer_mode == "OpenAI":
        saved_api_key = get_secret_openai_api_key()
        key_placeholder = "sk-..."
        model_options = ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1"]
    else:
        saved_api_key = get_secret_gemini_api_key()
        key_placeholder = "AIza..."
        model_options = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]

    api_key = st.text_input(
        f"{answer_mode} API 키",
        value=saved_api_key,
        type="password",
        placeholder=key_placeholder,
        help="입력한 키는 현재 실행 중인 화면에서만 사용합니다. GitHub에는 저장하지 않습니다.",
        key="api_key_input",
    )
    model = st.selectbox(
        "답변 모델",
        model_options,
        index=0,
        key="answer_model",
    )
    if api_key:
        st.success(f"{answer_mode} API 키가 입력되어 AI 답변을 생성할 수 있습니다.")
    else:
        st.warning("API 키를 입력하면 검색 결과 기반 AI 답변을 생성합니다.")

with st.sidebar:
    st.header("문서 업로드")
    uploaded_files = st.file_uploader(
        "TXT, MD, PDF, DOCX 파일을 올려주세요.",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True,
    )

chunks = []
if uploaded_files:
    for uploaded_file in uploaded_files:
        text = extract_text(uploaded_file)
        for index, chunk_text in enumerate(split_text(text)):
            chunks.append(
                {
                    "file_name": uploaded_file.name,
                    "chunk_index": index + 1,
                    "text": chunk_text,
                }
            )

if chunks:
    st.success(f"문서 조각 {len(chunks)}개를 준비했습니다.")
else:
    st.info("왼쪽에서 문서를 업로드하면 검색 준비가 시작됩니다.")

question = st.text_input("질문을 입력하세요", placeholder="예: 휴가 신청 절차는 어떻게 되나요?")

if question:
    if not chunks:
        st.warning("먼저 문서를 업로드해주세요.")
    else:
        with st.status("문서 검색 중입니다...", expanded=True) as status:
            st.write("질문과 가까운 문서 조각을 하이브리드 검색으로 찾고 있습니다.")
            results, search_mode = hybrid_search_chunks(
                question,
                chunks,
                limit=top_k,
                vector_weight=vector_weight / 100,
            )
            if results:
                status.update(
                    label=f"문서 검색 완료: 관련 문서 {len(results)}개를 찾았습니다.",
                    state="complete",
                    expanded=False,
                )
            else:
                status.update(
                    label="문서 검색 완료: 관련 결과를 찾지 못했습니다.",
                    state="complete",
                    expanded=False,
                )

        if not results:
            st.warning("관련 검색 결과를 찾지 못했습니다. 질문 표현을 조금 바꿔보세요.")
        else:
            answer = ""
            if answer_mode != "검색 결과만 보기":
                if api_key:
                    with st.status("AI 답변 생성 중입니다...", expanded=True) as status:
                        st.write(f"{answer_mode} 모델 `{model}`이 검색 결과를 바탕으로 답변을 작성하고 있습니다.")
                        answer = generate_answer(
                            question,
                            results,
                            answer_mode,
                            api_key,
                            model,
                        )
                        status.update(
                            label="AI 답변 생성이 완료되었습니다.",
                            state="complete",
                            expanded=False,
                        )
            if answer:
                st.subheader("AI 답변")
                st.markdown(answer)
            elif answer_mode != "검색 결과만 보기" and not api_key:
                st.info("API 키가 없어 AI 답변은 건너뛰고 검색 결과만 표시합니다.")

            st.subheader(f"관련 문서 검색 결과 - {search_mode}")
            for index, result in enumerate(results, start=1):
                with st.expander(
                    f"{index}. {result['file_name']} - 조각 {result['chunk_index']} "
                    f"(종합 {result['score']:.3f})",
                    expanded=index == 1,
                ):
                    st.caption(
                        f"벡터 점수 {result['vector_score']:.3f} | "
                        f"키워드 점수 {result['keyword_score']:.3f}"
                    )
                    st.write(result["text"])
