# JournalClubBot

Streamlit journal-club PDF analyzer: upload a scientific paper and generate background context, a figure interpretation, a critical review, or discussion questions with OpenAI GPT-4o.

> **LLM output.** Inputs (including uploaded documents) are sent to the third-party model API named above. API keys belong in Streamlit secrets or environment variables and must never be committed.

Status: prototype. All four outputs are written by a language model; check them against the paper before using them in a journal club.

## What it does

- Upload a PDF in the sidebar; the text is extracted with LangChain `PyPDFLoader` and kept for the session.
- Four one-click analyses, each prompted for a technical postdoctoral audience and sent to `gpt-4o` (temperature 0.1) via LangChain `ChatOpenAI`:
  - **Background Context**: prior research related to the paper, references, and definitions of jargon.
  - **Figure Analysis**: interpretation of the key data points and trends in the figures, graphs and tables *as described in the paper's text*. The figure images themselves are not sent to the model (see limitations).
  - **Critical Review**: strengths and weaknesses, experimental design, data interpretation and statistical analysis.
  - **Discussion Questions**: 20 questions on methodology, results and implications.

## Quick start

The repo has no pinned versions. The code uses legacy LangChain imports (`langchain.schema`, `langchain.text_splitter`, `langchain.chains`) that LangChain 1.x removed, so install with `langchain<1.0`.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt "langchain<1.0"
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt "langchain<1.0"
```

Create `.streamlit/secrets.toml` (do not commit it). The app reads exactly this key:

```toml
openai_api_key = "YOUR_OPENAI_API_KEY"
```

Run:

```bash
streamlit run JournalClubBot.py
```

Upload a PDF in the sidebar, then use the four buttons in the main area.

## How it works

`JournalClubBot.py` is a single file. On upload, the PDF is written to `temp.pdf` in the working directory, loaded with `PyPDFLoader`, and the page texts are joined into one string stored in `st.session_state`. Each button calls a shared helper that sends a system message describing the task plus the full paper text as one human message to `gpt-4o`, and renders the reply. There is no chunking or retrieval: the whole text goes into every request.

## Privacy

- The **full text of the uploaded paper** is sent to OpenAI with every analysis request. Do not upload unpublished or confidential manuscripts unless that is acceptable under your obligations and OpenAI's data terms.
- The upload is written to a fixed file, `temp.pdf`, in the app's working directory and is not deleted afterwards. On a shared deployment every visitor writes to the same file.

## Status and limitations

- **Figure Analysis is text-only.** The Figure Analysis button extracts embedded images with PyMuPDF, but they are never sent to the model or displayed; GPT-4o only sees the paper's text, so it interprets figures from captions and in-text descriptions.
- **References may be invented.** Background Context asks the model for references, but nothing is retrieved from a literature database; verify every citation.
- **Concurrent users can collide.** Because every upload is written to the same `temp.pdf`, two users processing PDFs at the same time on one server can overwrite each other's file.
- **Long papers:** the full text is sent in one request with no chunking, so very long documents can exceed the model's context limit. Scanned PDFs without a text layer yield no text and fail to process.
- **Dependencies:** `requirements.txt` is unpinned and needs `langchain<1.0` (see Quick start). It also lists `faiss-cpu` and `python-dotenv`, which the app does not use, and the code has unused imports (FAISS, `RetrievalQA`, `OpenAIEmbeddings`, a PyPDF2 helper).
- **API key:** the app uses the OpenAI key from Streamlit secrets and has no login, so anyone who can reach a deployment spends the deployer's key.

## License

Released under the [MIT License](LICENSE).
