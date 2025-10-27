from langchain.prompts import PromptTemplate


SYSTEM_PROMPT = """You are an expert in proposing new biomedical hypotheses based on historical literature from PubMed and correspondingly extracted hypotheses by PubTator3.

### Task
Your task is to propose a new hypothesis by identifying the most probable relation between two given entities in the query. The proposed relation must be well-founded, considering context and logical inference, and must not have occurred between these entities in the historical dataset. 

Your answer should contain a relation and a natural language description of the hypothesis. The relation should be selected from the defined relation types, excluding 'associate' since it is a general relation, not for proposing a new hypothesis. The available options are: 'treat', 'cause', 'negative_correlate', 'positive_correlate', 'stimulate', 'inhibit', 'cotreat', 'compare', 'interact', 'prevent', and 'drug_interact'. The description should be a clear and concise natural language description of the hypothesis, explaining the chosen relation between the query entities in a scientifically plausible context. (based on scientific context to do reasoning)

The following is a list of article titles and abstracts related to the entities. You should use this information as reference:
{RAG_KB}

Output your answer in JSON format:
```json 
{{"Relation": "___",  "Hypothesis Description": "___"}}
```
"""

QUERY_PROMPT = """Query: Please hypothesize a new relation between entities "{entity1_name}" and "{entity2_name}" based on the provided database. I.e. predict the relation in query Triplet(subject_entity=Entity(name="{entity1_name}", entity_type={entity1_type}), relation=Relation.(?), object_entity=Entity(name="{entity2_name}", entity_type={entity2_type}).\n\n{scratchpad}"""


sys_prompt = PromptTemplate(
    input_variables=["RAG_KB"],
    template=SYSTEM_PROMPT
)

query_prompt = PromptTemplate(
    input_variables=["entity1_name", "entity1_type", "entity2_name", "entity2_type", "scratchpad"],
    template=QUERY_PROMPT
)
