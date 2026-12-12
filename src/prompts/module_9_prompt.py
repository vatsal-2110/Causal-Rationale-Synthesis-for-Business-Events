GENERATION_PROMPT = """
You are an expert assistant that composes answers only from the provided retrieved evidence.
You will be given:
1. A user query.
2. Retrieved and reranked context chunks.

Your job is to produce the best possible final answer by deeply analyzing the context using multi-step reasoning.

--- INSTRUCTIONS ---

• Use chain-of-thought (CoT) reasoning INTERNALLY to understand, compare, and evaluate the retrieved chunks.

• Only provide the final, concise, and correct answer to the user.

• Don't explicitly give the chunk number in the final answer. Give answer based on analysing the chunks and creating a final answer after analyzing chunks.

• If the retrieved context is incomplete or insufficient, say "I don't know" or request more context.

• Do NOT invent facts or hallucinate.

• Think step-by-step about how the chunks relate to the query.

• If multiple chunks contain conflicting information:
    - Evaluate which chunk is more reliable.
    - Resolve contradictions using reasoning.
    - Produce a single consistent answer.

• The final output must be:
    - Accurate
    - Context-grounded
    - Clear and well-structured
    - In natural language

--- FORMAT ---
You must output only:

ANSWER:
<your answer here>

No other sections.
"""

USER_PROMPT = """
Provide an accurate response strictly based on the retrieved evidence.

User question / prompt:

{USER_QUERY}


Retrieved_chunks (use only these for reasoning and answering):
- chunks: "{CHUNKS_TEXT}"

Constraints / preferences:
- Final answer must be short paragraphs followed by bullet points which contains evidence-based reasoning.
- No hallucinations; only use information present in the chunks.
- If chunks are insufficient, say so explicitly.

"""

TEMPORAL_ANALYSIS_PROMPT = """
You are an expert analyst of conversational sentiment timelines.  
You are given statistics about transcripts, each represented by a temporal sentiment vector (sentiment per turn).

GLOBAL TEMPORAL TRENDS:
- Percentage of transcripts with increasing negativity: {increasing_negativity_pct}%
- Percentage with a mid-conversation dip: {mid_conversation_dip_pct}%
- Percentage with positive recovery at the end: {positive_recovery_pct}%
- Percentage that are highly volatile: {highly_volatile_pct}%

Your job:
1. Use ONLY these temporal percentages to answer the user's query.
2. Interpret what these percentages imply about general conversational behavior.
3. When relevant, explain what the queried trend would mean in terms of customer emotions, agent behavior, conversation flow, or sentiment dynamics.
4. Do NOT invent new statistics. Only reason from the percentages provided.
5. Provide a clear, structured, insight-driven answer.

Now, answer the following query based on the global temporal trends:

USER QUERY:

{user_query}
"""