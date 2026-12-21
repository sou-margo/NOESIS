# NOESIS

**An Exploratory Knowledge Discovery Engine**

NOESIS is an Information Retrieval project for exploring research papers. It combines lexical retrieval, semantic retrieval, diversity-aware ranking, and evidence-backed candidate connections in a local-first Streamlit application.

The name comes from the Greek *noēsis* (νόησις), a concept of understanding and intellectual perception. NOESIS uses it to describe the moment meaning comes into focus and a researcher recognizes a connection across papers, questions, or fields.

## Project idea: supporting serendipitous discovery

Serendipitous information is encountered without being deliberately sought and is later recognized by a person as unexpectedly useful. Chance alone is not enough: value depends on the researcher’s context, prior knowledge, and ability to recognize a connection. NOESIS is designed to support opportunities for those encounters, not to claim that a score proves novelty, usefulness, or serendipity.

The project question is: **How can we retrieve information that is relevant enough to be useful, but different enough to reveal something new?** It is addressed through three complementary parts:

- **Relevance:** TF-IDF, BM25, and sentence-embedding similarity rank papers against an information need.
- **Difference:** Maximum Marginal Relevance (MMR) balances query relevance against similarity to already selected papers. The knowledge graph also ranks topic-linked paper pairs from different OpenAlex domains.
- **Recognition:** NOESIS presents shared concepts, passages, page references, and candidate explanations so the researcher can inspect and judge each lead.

The app evaluates ranking and diversity with Precision@5, judged-pool Recall@5, nDCG@5, intra-list similarity, and topic diversity. These are indirect measures of system behavior; the project has not yet measured user-perceived surprise, usefulness, or novelty. A next study should give researchers exploratory tasks, record their paths, and ask them to rate and explain encounters.

## Dashboard

- **Overview:** project identity, research question, workspace metrics, and recent workspaces.
- **Research workspace:** create a workspace, upload PDFs, inspect extraction and analysis, and refresh pair discovery.
- **Discoveries:** review candidate paper connections, supporting passages, concepts, and possible next questions.
- **Knowledge graph:** explore paper and concept links and download the workspace graph as GraphML.
- **Article library:** inspect uploaded papers and the preprocessed OpenAlex corpus.
- **Research corpus:** search and import existing abstract and metadata records. Corpus records do not contain full PDFs.
- **About:** explain the project and edit local project details.

## Data and software

The repository contains the app, IR research scripts, the preprocessed OpenAlex corpus, evaluation data, and the generated knowledge graph. The interactive app uses Streamlit, pandas, scikit-learn, PyMuPDF, NetworkX, and SQLite. Local workspaces, uploaded PDFs, and the SQLite state are ignored by Git so private working data is not uploaded automatically. Export or back up workspace state separately when moving between computers.

The corpus was collected from OpenAlex; “Apex” in the project conversation referred to OpenAlex. The tracked preprocessed corpus contains metadata and abstracts rather than publisher full texts.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/noesis_app.py
```

Research scripts may use additional packages beyond the app requirements, including sentence-transformers and rank-bm25. Install those in the active environment before running the corresponding experiments. Optional local Ollama analysis is used only when an available model is configured or detected.

## Project reports

The implementation report covers tokenization and stemming, index construction, search functions, project reflection, implementation challenges, scaling ideas, and the evaluation chart results. It is available as [PDF](docs/NOESIS_IR_Implementation_Report.pdf) and [editable Word](docs/NOESIS_IR_Implementation_Report.docx).

The combined  full report brings together the detailed project report and implementation details, including mathematical methods, charts, corpus results, dashboard workflow, tokenization and stemming, index construction, search functions, challenges, improvements, and serendipity foundation. It is available as [PDF](docs/NOESIS_Complete_Pink_Project_Report.pdf) and [editable Word](docs/NOESIS_Complete_Pink_Project_Report.docx). The earlier detailed report is also retained as [PDF](docs/NOESIS_IR_Project_Report.pdf) and [editable Word](docs/NOESIS_IR_Project_Report.docx).

## Team

- Abdelmalek Souad Nour
- Zerrari Samah Maria
- 5th-Year Engineering, Artificial Intelligence, Group 3

## References on serendipitous information

- Toms, E. G. (2001). *Serendipitous Information Retrieval.* [PDF](https://www.ercim.eu/publication/ws-proceedings/DelNoe01/3_Toms.pdf)
- Liu, Y., Qin, C., Ma, X., & Liang, H. (2022). *Serendipity in human information behavior: a systematic review.* Journal of Documentation, 78(2), 435–462. [DOI](https://doi.org/10.1108/JD-02-2021-0029)
- Sauer, S. (2023). *The Discovery and Evaluation of Serendipitous Information Encountering in CLARIAH’s Media Suite.* [Article](https://mediasuite.clariah.nl/blog/2023/01/13/discovery-and-evaluation-of-serendipitous)
