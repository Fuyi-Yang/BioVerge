from langchain.prompts import PromptTemplate

EVALUATION_PROMPT = """You are an expert in checking the novelty and alignment of proposed hypotheses between entities "{entity1_name}" and "{entity2_name}" based on historical literature from PubMed.

### Database
The dataset consists of PubMed Identifiers (PMID) and article corpora (titles and abstracts) published before January 1, 2024, and the extracted hypotheses represented as triplets in the form of (subject entity, relation, object entity) as individual triplets and collectively in an undirected knowledge graph. Entities and relations are defined in the PubTator3 report. There are seven entity types: 'chemical', 'disease', 'gene', 'mutation', 'protein mutation', 'dna mutation', and 'snp'; twelve relations types: 'associate', 'treat', 'cause', 'negative_correlate', 'positive_correlate', 'stimulate', 'inhibit', 'cotreat', 'compare', 'interact', 'prevent', and 'drug_interact'. For each relation, only specific subject-object entity type combinations are valid. For example, the relation 'treat' only permits triplets where the subject is of type 'chemical' and the object is of type 'disease'.


### Input
The proposed hypothesis contains a natural language description of the hypothesis, explaining the chosen relation between the query entities in a scientifically plausible context. The given answer format is:
Here is the proposed hypothesis:
{proposed_hypothesis_description}


### Task
Your have 2 tasks:
1. Verify the novelty for the proposed hypothesis by checking its novelty from related past literature between entities "{entity1_name}" and "{entity2_name}". The proposed hypothesis is novel if it is semantically distinct from all related literature. The proposed hypothesis is not novel if it is semantically similar to at least one piece of related literature. Generate a 'Novelty Score' from 0 - 100, where 100 indicates the proposed hypothesis is entirely novel and semantically unrelated to past literature.
Here is the list of related past literature:
{related_past_literature}

2. Check the alignment of proposed hypotheses to ground truth literature. The proposed hypothesis is aligned if it is semantically similar to at least one ground truth literature. The proposed hypothesis is not aligned if it is semantically distinct from all ground truth literature. Generate an 'Alignment Score' from 0 - 100, where 100 indicates the proposed hypothesis is completely semantically aligned with all ground truth literature.
Here is the list of ground truth literature:
{ground_truth_literature}


### Evaluation Output
Output the 'Novelty Score' and 'Alignment Score' in JSON format. Do not include additional code, explanations, or natural language descriptions. Expected format:

```json 
{{"Novelty Score": "___", "Alignment Score": "___"}}
```
"""

evaluation_prompt = PromptTemplate(
    input_variables=["entity1_name", "entity1_type", "proposed_hypothesis_description", "related_past_literature", "ground_truth_literature"],
    template=EVALUATION_PROMPT)
