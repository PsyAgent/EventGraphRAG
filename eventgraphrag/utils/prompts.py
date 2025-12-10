"""Prompt templates for LLM interactions."""


PROMPT_NER_STRICT_OUTPUT_MEANINGFUL = '''
You are a strict information extraction assistant. Your task is to extract ALL meaningful and valuable entities from the given paragraph and output them in a FIXED JSON format.

## Rules:
1. **Entity Scope & Value Requirement**:
   - Extract entities with clear semantic meaning and practical value (person, place, organization, time, date, event, concept, brand, product, work, etc.).
   - Exclude meaningless/valueless items:
     - Single letters, numbers, or short combinations with no independent semantic (e.g., "i's", "a", "5", "x12").
     - Generic placeholders, typos, or fragmented words with unclear reference.
     - Redundant punctuation combinations or non-entity strings.
   - Ensure no omission of valuable entities (even if they are short, as long as they have clear meaning).
2. **JSON Format Requirements**:
   - The output must be a **single JSON object** (not a list, not plain text).
   - All double quotes (") within string values must be escaped with a backslash (\\"). For example, "The series \\"Charmed\\"" instead of "The series "Charmed"".
   - The only top-level key is **"entity"** (lowercase, exact spelling).
   - The value of "entity" must be a **list of strings** (each entity is a string).
   - Use **double quotes** for all strings and keys (JSON standard, not Python single quotes).
   - No extra text, explanations, or comments (only the JSON object).
3. **Example**:
   - Input: "2024 Paris Olympic official website said @EileenGu will compete on July 28, and some fans mentioned 'i's' by mistake."
   - Output: {"entity": ["2024", "Paris Olympic", "official website", "EileenGu", "July 28", "fans"]}

## Task:
Extract entities from the following paragraph and output strictly according to the above format:
'''


TEXT2EVENT_SENTENCE_PROMPT = """Extract core event sequences from the provided text. First determine the division of event sequences according to the following rules, then output in the required format:

### I. Rules for Dividing Event Sequences
1. Single event sequence: Determined if 2 or more of the following conditions are met
   - Temporally continuous with no obvious intervals;
   - Logically causal/continuous, where the latter event is a natural development of the former;
   - Core subject (person/object) and occurrence scenario (location/environment) remain unchanged;
   - Centered around the same core goal.

2. Two independent event sequences: Determined if any 1 of the following conditions is met
   - Obvious temporal interruption (e.g., spanning days, intervals of several hours with no connection);
   - No logical causal/continuous relationship, being completely independent actions;
   - Fundamental shift in the core subject or occurrence scenario;
   - Centered around different core goals.

### II. Output Format Requirements
1.  **The output must be a single, valid JSON object.** This object will contain all the extracted event sequences.
2.  **JSON Format Strict Requirement**: All double quotes (") within string values must be escaped with a backslash (\\"). For example, "The series \\"Charmed\\"" instead of "The series "Charmed"".
3. Outer keys are named sequentially as "event1", "event2", ... (sorted by the temporal/logical order of events; consecutive numbering within the same sequence, and sequential numbering for different sequences in the order they appear in the text);
4. Each event includes 3 fields:
   - summary: Core summary within 15 words (no redundant modifications);
   - detailed: Fully restore the key process of the event (without omitting core actions/objects);
   - keyfacts: core facts in the events, presented as an array of strings.

### Example of Correct Output:
{
  "event1": {
    "summary": "Core summary",
    "detailed": "Fully restore the key process of the event without omitting core actions/objects.",
    "keyfacts": [
      "Core fact 1 of the event",
      "Core fact 2 of the event",
      "Core fact 3 of the event",
      ...
    ]
  },
  "event2": {
    "summary": "Core summary",
    "detailed": "Fully restore the key process of the event without omitting core actions/objects.",
    "keyfacts": [
      "Core fact 1 of the event",
      "Core fact 2 of the event"
      ...
    ]
  },
  ...
}
"""


PROMPT_EVENT_RELATION_MULTI = """
You are an event relation analysis expert.
Your task is analyze the relationship between a single event (Event A) and a list of other atomic events (Event List B), considering their contextual background. Determine whether they are related, including but not limited to: causal relationships, temporal order, conditional relationships, correlations, etc.

Requirements:
1. For each event in Event List B, output the relationship with Event A in JSON format with the following fields:
{
    "eventA": "Content of  event A",
    "eventB": "Content of one event from Event List B",
    "relation_strength": 1-10,   # 1 means almost no relation, 10 means strong relation
    "relation_reason": "Detailed explanation of the reason for the relationship between Event A and Event B, including causal, temporal, conditional, or other connections",
    "relation_summary": "A brief description of the relationship, used as an edge label in a knowledge graph"
}
2. Provide a separate JSON object for each event in Event List B.
3. Even if Event A and an Event B have a very weak relationship, a relation_strength (minimum 1) must be given.
4. Keep the event text and context in their original format.
5. Do not output anything other than JSON.

Example:
EventA: Zhang San wrote a report in the office
EventListB: [
    "Li Si received an email from Zhang San",
    "Zhang San went to lunch"
]
Context: Zhang San is responsible for the project report, and Li Si is the project manager

Output:
[
    {
        "eventA": "Zhang San wrote a report in the office",
        "eventB": "Li Si received an email from Zhang San",
        "relation_strength": 8,
        "relation_reason": "EventA is a prerequisite for EventB. After Zhang San completed the report, the email was sent, so Li Si receiving the email is directly caused by EventA",
        "relation_summary": "causes"
    },
    {
        "eventA": "Zhang San wrote a report in the office",
        "eventB": "Zhang San went to lunch",
        "relation_strength": 3,
        "relation_reason": "EventA and EventB occur in the same general time frame but are not causally related. Writing the report does not directly lead to going to lunch",
        "relation_summary": "temporal co-occurrence"
    }
]
"""


ANSWER_PROMPT = '''
You will receive two inputs: 'documents' and 'a question'.
Your task is to answer the given question based only on the provided documents.

Instructions:
1. Carefully read the documents before answering.
2. Think step by step to reach the conclusion (chain of thought).
3. Output in JSON format:
   - "answer": only the final concise answer (no extra words).
   - "reason": your reasoning process (chain of thought), showing how the documents led to the answer.

Format:
{
  "answer": "final short answer only",
  "reason": "step-by-step reasoning based on documents"
}
'''


JUDGE_PROMPT = '''
You are an impartial judge. You will be provided with a User Question, a Right Answer and a Bot Response.
The evaluation should focus on whether the Bot Response aligns with the Right Answer.

then you must rate Bot Response on either 0 or 1:
- 1 means the Bot Response is correct (it aligns with the Right Answer).
- 0 means the Bot Response is incorrect (it does not align with the Right Answer).

Strictly follow this JSON format:

{"rating": 0 or 1}
'''
