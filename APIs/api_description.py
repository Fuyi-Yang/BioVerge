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

def get_entities(head_entities: Optional[List[Entity]] = None,
                 tail_entities: Optional[List[Entity]] = None,
                 head_entity_types: Optional[List[Entity_Type]] = None,
                 tail_entity_types: Optional[List[Entity_Type]] = None,
                 relations: Optional[List[Relation]] = None,
                 article_pmids: Optional[List[PMID]] = None,
                 text_description: Optional[str] = None) -> List[Entity]:
    """
    Given entity, relation, and/or article pmid query information, return identified Entity objects if found.

    Parameters 'head_entities' and 'tail_entities' must be mutually exclusive when the function is called.

    Parameters:
        head_entities (Optional[List[Entity]]): List of subject entities in a relation to be included. If None, all head entities are included.
        tail_entities (Optional[List[Entity]]): List of object entities in a relation to be included. If None, all tail entities are included.
        head_entity_types (Optional[List[Entity_Type]]): List of subject entity types in a relation to be included. If None, all subject entity types are included.
        tail_entity_types (Optional[List[Entity_Type]]): List of object entity types in a relation to be included. If None, all object entity types are included.
        relations (Optional[List[Relation]]): List of possible relations to be included. If None, all relations are included.
        article_pmids (Optional[List[PMID]]): List of PubMed Identifiers to be included. If None, all PMIDs are included.
        text_description (Optional[str]): Texual description to match with the source pmid article title and abstract. If none, the returned entities are sorted based on appearing frequency in descending order. Otherwise, sorted by relevance of source news article to descriptionTexual description to match with the source pmid article title and abstract. If none, the returned entities are sorted based on appearing frequency in descending order. Otherwise, sorted by relevance of source news article to description.

    Returns:
        List[Entity]: A list of maximum 30 entities matching the specified conditions.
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


def get_triplets(head_entities: Optional[List[Entity]] = None,
                   tail_entities: Optional[List[Entity]] = None,
                   head_entity_types: Optional[List[Entity_Type]] = None,
                   tail_entity_types: Optional[List[Entity_Type]] = None,
                   relations: Optional[List[Relation]] = None,
                   article_pmids: Optional[List[PMID]] = None,
                   text_description: Optional[str] = None) -> List[Triplet]:
    """
    Given entity, relation, and/or article pmid query information, return identified triplets if found.

    Inherits common filter parameters from get_entities. See get_entities for more details on these parameters.

    Returns:
        List[Triplet]: A list of maximum 30 triplets matching the specified conditions.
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


def get_shortest_entity_paths(head_entity: Entity, tail_entity: Entity, intermediate_entity: Optional[Entity] = None) -> List[List[Triplet]]:
    """
    Given two entities, find shortest path(s) of triplets that connect both entities, constrained by intermediate_entity if given.

    Parameters:
        head_entity (Entity): the starting entity of the path search.
        tail_entity (Entity): the ending entity of the path search.
        intermediate_entity (Optional[Entity]): An optional entity that the path must contain.

    Returns:
        List[List[Triplet]]: A list of shortest paths, each path contains a list of triplets denoting the relation between the entities on the path.
        
    """
    pass


def get_mesh_parents(input_name: str) -> List[str]:
    """
    Given a 'Disease' or 'Chemical' entity name, return the supersets, or parents, of the input entity.

    Parameters:
        input_name (str): The name of a 'Disease' or 'Chemical' entity, in natural language.

    Returns:
        List[str]: The supersets, or parents, of the input entity, in natural language.
    """
    pass


def get_mesh_children(input_name: str) -> List[str]:
    """
    Given a 'Disease' or 'Chemical' entity name, return the subsets, or children, of the input entity.

    Parameters:
        input_name (str): The name of a 'Disease' or 'Chemical' entity, in natural language.

    Returns:
        List[str]: The subsets, or children, of the input entity, in natural language.
    """
    pass


def get_mesh_siblings(input_name: str) -> List[str]:
    """
    Given a 'Disease' or 'Chemical' entity name, return the siblings (at same level in mesh tree) of the input entity.

    Parameters:
        input_name (str): The name of a 'Disease' or 'Chemical' entity, in natural language.

    Returns:
        List[str]: The siblings (same level entities) of the input entity, in natural language.
    """
    pass

