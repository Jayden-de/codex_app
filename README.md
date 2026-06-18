# 사내문서 RAG 챗봇

Streamlit으로 만든 사내문서 RAG 챗봇입니다.
API 키가 없어도 업로드한 문서를 하이브리드 검색으로 찾을 수 있습니다.

## 로컬 실행

```bash
pip install -r requirements.txt
streamlit run app.py
```

브라우저에서 아래 주소를 엽니다.

```text
http://localhost:8501
```

## 사용 방법

1. 왼쪽 사이드바에서 문서를 업로드합니다.
2. 질문을 입력합니다.
3. 하이브리드 검색으로 찾은 관련 문서 검색 결과를 확인합니다.
4. 화면에서 OpenAI 또는 Gemini를 선택하고 API 키를 입력하면 AI 답변도 함께 표시됩니다.

## 검색 방식

- 기본 검색은 하이브리드 검색입니다.
- 벡터 검색은 `scikit-learn`의 TF-IDF와 코사인 유사도를 사용합니다.
- 키워드 검색은 질문 단어와 문서 단어의 겹침 정도를 계산합니다.
- 최종 점수는 벡터 점수와 키워드 점수를 섞어서 계산합니다.
- 메인 화면 상단에서 벡터 검색 반영 비율을 조절할 수 있습니다.
- `scikit-learn`이 설치되지 않은 환경에서는 앱이 멈추지 않도록 간단한 키워드 검색으로 대체됩니다.

## API 키 설정

로컬 실행 중에는 화면의 `AI 답변 설정`에서 OpenAI 또는 Gemini를 선택하고 API 키를 입력할 수 있습니다.
API 키 없이도 검색 결과는 정상 표시됩니다.

Streamlit Cloud에서는 Settings의 Secrets에 아래처럼 등록합니다.

```toml
OPENAI_API_KEY = "여기에_API_키_입력"
GEMINI_API_KEY = "여기에_API_키_입력"
```

API 키를 코드에 직접 적지 마세요.

## 관련 문서

- [개발 계획](PLAN.md)
- [사용법](USAGE.md)
- [수정 이력](CHANGELOG.md)
