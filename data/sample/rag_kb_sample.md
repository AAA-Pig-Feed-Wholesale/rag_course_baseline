# Campus AI Lab Handbook

## Project Overview
Campus AI Lab is a student-led research group focused on retrieval-augmented generation, document question answering, and evaluation of large language model systems. The lab was founded in September 2024 and is based in Room 708 of the Innovation Building. The group runs weekly reading sessions and small engineering sprints.

## Core Mission
The mission of the lab is to build practical language technology systems that are easy to evaluate and easy to reproduce. Team members are encouraged to write modular code, keep experiment logs, and document every major design choice. The lab values clarity more than flashy demos.

## Team Structure
The lab currently has three core roles. The project lead is Dr. Lin Mei. The engineering coordinator is Jason Wu. The evaluation coordinator is Priya Raman. New members usually join the documentation or testing subgroup before moving to model experimentation.

## Research Tracks
The lab maintains three active research tracks.
### Track A: Retrieval Systems
This track studies sparse retrieval, dense retrieval, and hybrid retrieval. The team often compares BM25 with FAISS-based vector retrieval. Recent internal experiments suggest that dense retrieval improves semantic matching, while BM25 remains strong for keyword-heavy questions.
### Track B: Evaluation
This track focuses on answer relevance, grounding quality, citation precision, and hallucination analysis. Members manually inspect failure cases every Friday afternoon.
### Track C: Educational Tools
This track builds small tutoring assistants for course materials. One prototype helps students query lecture notes in Markdown format.

## Document Collection
The current document collection contains course notes, meeting summaries, experiment reports, and onboarding guides. Most files are stored in Markdown format because Markdown is easy to diff and easy to review in Git. A smaller number of files are stored in TXT and JSONL format.

## Chunking Policy
The default chunking policy for Markdown documents uses a two-stage strategy. First, the system splits content by Markdown headings such as #, ##, and ###. Second, each section is divided into chunks according to sentence boundaries and a maximum chunk length. Overlap is applied by sentence count rather than by raw character count. Duplicate chunks and empty chunks are removed during preprocessing.

## Retrieval Pipeline
The baseline retrieval pipeline supports two retrievers. The first is BM25 for sparse retrieval. The second is FAISS for dense vector retrieval. The default top-k value is 5. Retrieved passages are passed to the generator together with the user question.

## Generation Models
The baseline generation backends are qwen-plus and deepseek-v3.2. Both models are called through a hosted API endpoint. For controlled experiments, the team keeps temperature low and records the exact model name in the run log.

## Logging and Reproducibility
Every experiment run should save a detailed JSONL log and a compact CSV summary. At minimum, the log records the query, retriever type, generation model, chunk settings, retrieved passages, final answer, run status, and latency. Reproducibility is treated as a first-class requirement for all student projects.

## Meeting Schedule
The lab has a regular weekly schedule.
- Monday 18:30: reading group
- Wednesday 20:00: engineering sync
- Friday 16:00: evaluation review

## Onboarding Rules
New members must complete three onboarding tasks in the first two weeks. They must read the handbook, run the baseline retrieval pipeline, and submit one short experiment note. Access to the shared experiment dashboard is granted after all three tasks are completed.

## Resources
The shared repository is named campus-ai-lab-rag. The default output directory for experiment artifacts is outputs/. The default index directory is indexes/. The main configuration files are stored under configs/.
