The objective of this project is a Domain Support Assistant that answers user questions strictly from a
set of publicly available documents, supports follow-up questions using conversation history, and refuses
to answer when the information is not present in the documents — demonstrating a correct, end-to-end
Retrieval-Augmented Generation pipeline.
The assistant meets the four functional goals of the brief:
• Grounded answering — every answer is generated only from retrieved document chunks, with the
source document cited.
• Context-aware follow-ups — a history-aware step rewrites follow-up questions into standalone queries
before retrieval.
• Hallucination avoidance — when no relevant content is retrieved, the assistant returns the exact
required refusal line.
• Correct end-to-end pipeline — ingestion (load ® chunk ® embed ® index) is cleanly separated from
chat (retrieve ® ground ® generate).
