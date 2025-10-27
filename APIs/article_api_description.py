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


def get_articles(head_entities: Optional[List[Entity]] = None,
                 tail_entities: Optional[List[Entity]] = None,
                 head_entity_types: Optional[List[Entity_Type]] = None,
                 tail_entity_types: Optional[List[Entity_Type]] = None,
                 relations: Optional[List[Relation]] = None,
                 text_description: Optional[str] = None) -> List[Article]:
    """
    Given entity and/or relation query information, return identified article pmids if found.

    Inherits common filter parameters from get_entities, EXCEPT article_pmids (Optional[List[PMID]]), which is not a parameter for get_articles. See get_entities for more details on these parameters.

    Returns:
        List[PMID]: A list of maximum 5 article PMIDs matching the specified conditions.
    """
    pass


def browse_articles(article_pmids: List[PMID] = None) -> List[Article]:
    """
    Given a list of article PMIDs, return the corresponding PubMed article, including its title and abstract if found.

    Paramters:
        article_pmids (List[PMID]): a list of PubMed Identifiers.

    Returns:
        List[Article]: A list of Article objects, each containing the PMID, Title, and Abstract of the corresponding article pmid.
    """
    pass
