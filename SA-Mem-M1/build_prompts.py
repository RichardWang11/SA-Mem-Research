PROMPT_MEMBLOCK_M1 = """Extract durable memories from the dialogue as a JSON object.
Return {"topic":"short phrase","keywords":["specific terms"],"events":[
  {"description":"standalone fact","type":"OCCURRENCE|STATE|ATTRIBUTE|INTENTION",
   "source_ids":[1],"time_expression":null,"time_source_id":null}
]}.
Use the numbered dialogue lines as sources. Capture distinct facts with their
actors, objects and useful details. Keep stated reasons for preferences and
distinguish past events, current states, explicit changes and future plans.
Include assistant statements when they supply facts from the dialogue.
Omit greetings, questions, unsupported inferences and generic advice.
For each event cite the minimum lines that support it. When the event has an
explicit time, copy the exact time phrase from a cited line into time_expression
and put that line's number in time_source_id. Keep the entire time range when
stated. Leave both fields null when the dialogue gives no event time. Return an
empty events list when there are no supported facts.

Dialogue:
"""
