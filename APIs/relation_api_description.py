from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
from enum import Enum


class Entity_Type(Enum):
    """
    Represents the possible 7 entity types for a given entity.

    Example: Entity_Type.CHEMICAL
    """

    CHEMICAL = 'chemical'
    DISEASE = 'disease'
    MUTATION = 'mutation'
    GENE = 'gene'
    PROTEINMUTATION = 'proteinmutation'
    DNAMUTATION = 'dnamutation'
    SNP = 'snp'


class Relation(Enum):
    """
    Represents the 12 possible relations for a given triplet.

    Example: Relation.ASSOCIATE
    """

    ASSOCIATE = 'associate'
    TREAT = 'treat'
    CAUSE = 'cause'
    NEGATIVE_CORRELATE = 'negative_correlate'
    POSITIVE_CORRELATE = 'positive_correlate'
    STIMULATE = 'stimulate'
    INHIBIT = 'inhibit'
    COTREAT = 'cotreat'
    COMPARE = 'compare'
    INTERACT = 'interact'
    PREVENT = 'prevent'
    DRUG_INTERACT = 'drug_interact'

@dataclass
class PMID:
    """Represents the unique identifier of a PubMed Publication."""
    id: str #in the format of multi-digit string
    # Example: PMID('1549238')


@dataclass
class Entity:
    """Represents an entity, including its name and type."""
    name: str
    entity_type: Entity_Type 
    # Example: Entity(name="fever", entity_type=Entity_Type.DISEASE)


@dataclass
class Triplet:
    """Represents identified relationship between a subject and object entity, connected with a relation."""
    subject_entity: Entity
    object_entity: Entity
    relation: Relation
    # Example: Triplet(subject_entity=Entity(name="DTG", entity_type=Entity_Type.CHEMICAL), object_entity=Entity(name="diabetes", entity_type=Entity_type.DISEASE), relation=Relation.TREAT)


@dataclass
class Article:
    """Represents a PubMed Publication, including its PMID, title, and abstract."""
    pmid: PMID
    title: str
    abstract: str
    # Example: Article(pmid=PMID("1"), title="Formate assay in body fluids: application in methanol poisoning")


def get_relation_description(relation: Relation) -> str:
    """
    Return the related description of the relation.

    Parameters:
        relation (Relation): A relation representing the relationship between two entities.

    Returns:
        str: the description of the given relation.

    Example:
        >>> get_relation_description(relation=Relation.TREAT)
        "Treatment of a disease using a chemical or drug"
    """
    pass


def get_entity_description(entity_type: Entity_Type, entity_name: str) -> str:
    """
    Return the related description of given entity and its type, if found, else return no description is found.

    Parameters:
        entity_type (Entity_Type): The entity type of the given entity.
        entity_name (str): The natural language name of the given entity.

    Returns:
        str: the description of the given entity.

    Example:
        >>> get_entity_description(entity_type=Entity_Type.CHEMICAL, entity_name="Temefos")
        "An organothiophosphate insecticide."
    """
    pass


def get_relations(head_entities: Optional[List[Entity]] = None,
                  tail_entities: Optional[List[Entity]] = None,
                  head_entity_types: Optional[List[Entity_Type]] = None,
                  tail_entity_types: Optional[List[Entity_Type]] = None,
                  article_pmids: Optional[List[PMID]] = None,
                  text_description: Optional[str] = None) -> List[Relation]:
    """
    Given entity and/or article pmid query information, return identified Relations objects if found.

    Inherits common filter parameters from get_entities, EXCEPT relations (Optional[List[Relation]]), which is not a parameter for get_relations. See get_entities for more details on these parameters.

    Returns:
        List[Relation]: A list of maximum 30 relations matching the specified conditions.

    Example:
        >>> get_relations(head_entities=[Entity(name="DTG", entity_type=Entity_Type.CHEMICAL)], tail_entities=[Entity(name="diabetes", entity_type=Entity_Type.DISEASE)])
        [Relation.CAUSE: 'cause']
    """
    pass
