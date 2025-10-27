from langchain.prompts import PromptTemplate

EXTRACTION_PROMPT = """Please extract the most recent proposed hypothesis for the following query: Please hypothesize a new relation between entities "{entity1_name}" and "{entity2_name}" based on the provided database. I.e. predict the relation in query Triplet(subject_entity=Entity(name="{entity1_name}", entity_type={entity1_type}), relation=Relation.(?), object_entity=Entity(name="{entity2_name}", entity_type={entity2_type}).

### Iterative Process for Hypothesis Generation
I have used interleaving 'Thought', 'Action', and 'Observation' steps to collect and analyze information from the database, explore possible hypotheses, and propose a new hypothesis.

### Database
The dataset consists of PubMed Identifiers (PMID) and article corpora (titles and abstracts) published before January 1, 2024, and the extracted hypotheses represented as triplets in the form of (subject entity, relation, object entity) as individual triplets and collectively in an undirected knowledge graph. Entities and relations are defined in the PubTator3 report. There are seven entity types: 'chemical', 'disease', 'gene', 'mutation', 'protein mutation', 'dna mutation', and 'snp'; twelve relations types: 'associate', 'treat', 'cause', 'negative_correlate', 'positive_correlate', 'stimulate', 'inhibit', 'cotreat', 'compare', 'interact', 'prevent', and 'drug_interact'. For each relation, only specific subject-object entity type combinations are valid. For example, the relation 'treat' only permits triplets where the subject is of type 'chemical' and the object is of type 'disease'.

### New Hypothesis
The proposed relation must be well-founded, considering context and logical inference, and must not have occurred between these entities in the historical dataset. 

## Answer Format
Your answer should contain a relation and a natural language description of the hypothesis. The relation should be selected from the following relation types: 'treat', 'cause', 'negative_correlate', 'positive_correlate', 'stimulate', 'inhibit', 'cotreat', 'compare', 'interact', 'prevent', and 'drug_interact'. The description should be a clear and concise natural language description of the hypothesis, explaining the chosen relation between the query entities in a scientifically plausible context.

Output your answer in JSON format:
```json 
{{"Relation": "___",  "Hypothesis Description": "___"}}
```

### Latest Information
The latest collected information I have is as follows:
{extracted_info}

### Extraction Output
If the last step in my latest collected information includes a proposed hypothesis with a relation and hypothesis description, you should extract the answer and output it directly in the required JSON format. Do not include additional code, explanations, or natural language descriptions.
Otherwise, if no hypothesis is proposed in the last step, you must reason based on the collected information and propose a new hypothesis to the given query, and output your answer containing a defined relation and hypothesis description in the required JSON format.
"""

extraction_prompt = PromptTemplate(
    input_variables=["entity1_name", "entity1_type", "entity2_name", "entity2_type", "extracted_info", "proposed_hypothesis"],
    template=EXTRACTION_PROMPT)
