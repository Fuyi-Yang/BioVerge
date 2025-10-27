from langchain.prompts import PromptTemplate

EXTRACTION_PROMPT = """Please extract the assessment of a proposed hypothesis for the following query: Please hypothesize a new relation between entities "{entity1_name}" and "{entity2_name}" based on the provided database. I.e. predict the relation in query Triplet(subject_entity=Entity(name="{entity1_name}", entity_type={entity1_type}), relation=Relation.(?), object_entity=Entity(name="{entity2_name}", entity_type={entity2_type}).

### Iterative Process for Evaluation
I have used interleaving 'Thought', 'Action', and 'Observation' steps to collect and analyze information from the database and provide an assessment for a proposed hypothesis based on novelty and reasonability in a scientifically plausible context.

### Database
The dataset consists of PubMed Identifiers (PMID) and article corpora (titles and abstracts) published before January 1, 2024, and the extracted hypotheses represented as triplets in the form of (subject entity, relation, object entity) as individual triplets and collectively in an undirected knowledge graph. Entities and relations are defined in the PubTator3 report. There are seven entity types: 'chemical', 'disease', 'gene', 'mutation', 'protein mutation', 'dna mutation', and 'snp'; twelve relations types: 'associate', 'treat', 'cause', 'negative_correlate', 'positive_correlate', 'stimulate', 'inhibit', 'cotreat', 'compare', 'interact', 'prevent', and 'drug_interact'. For each relation, only specific subject-object entity type combinations are valid. For example, the relation 'treat' only permits triplets where the subject is of type 'chemical' and the object is of type 'disease'.

### New Hypothesis
The proposed relation must be well-founded, considering context and logical inference, and must not have occurred between these entities in the historical dataset. 

### Answer Format
Your answer should contain the following attributes:
 - 'Is New': Check the novelty of the hypothesis. 'False' if the hypothesis exists in the historical dataset, 'True' otherwise.
 - 'Feedback': a clear and concise natural language explanation that justifies the hypothesis’s reasonability, plausibility, and novelty using scientific context and logical reasoning, and offer suggestions to improve hypothesis generation.
 - 'Evaluation Score': A numeric score from 0 to 100 assessing the reasonableness of the proposed hypothesis based on your feedback.


Output your answer in JSON format:
```json
{{"Is New": "___",  "Feedback": "___",  "Evaluation Score": "___"}}
```

### Latest Information
The latest collected information I have is as follows:
{extracted_info}

The latest proposed hypothesis to be assessed is:
```json
{proposed_hypothesis}
```

### Extraction Output
If the last step in my latest collected information includes an assessment with novelty check, feedback, and evaluation score, you should extract the assessment and output it directly in the required JSON format. Do not include additional code, explanations, or natural language descriptions.
Otherwise, if no assessment is made in the last step, you must reason based on the collected information and generate an assessment of the latest proposed hypothesis, and output your answer in the required JSON format.
"""

extraction_prompt = PromptTemplate(
    input_variables=["entity1_name", "entity1_type", "entity2_name", "entity2_type", "extracted_info", "proposed_hypothesis"],
    template=EXTRACTION_PROMPT)
