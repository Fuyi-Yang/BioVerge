from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
from enum import Enum, EnumMeta
import json
import pandas as pd
import os
import numpy as np
import networkx as nx
from tqdm import tqdm
import pickle
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

if os.path.isfile(".env"):
    load_dotenv()
    path_prefix = os.getenv("PATH_PREFIX")
else:
    try:
        path_prefix = os.environ['PATH_PREFIX']
    except:
        path_prefix = "./.."


print(path_prefix)
# load kg data
data_kg = pd.read_csv(f'{path_prefix}/data/data_kg.csv', sep='\t', dtype=str)
print('finished reading data_kg')
data_graph = pickle.load(open(f'{path_prefix}/data/data_graph.pickle', 'rb'))
print('finished reading data_graph')
mesh_tree = json.load(open(f'{path_prefix}/data/mesh_tree.json', 'r'))
print('finished reading mesh_tree')
mesh_name2id = json.load(open(f'{path_prefix}/data/mesh_name2id.json', 'r'))
print('finished reading mesh_name2id')
gene_entity_mapping = json.load(open(f'{path_prefix}/data/gene_entity_mapping.json', 'r'))
print('finished reading gene_entity_mapping')
gene_entity_name2id = json.load(open(f'{path_prefix}/data/gene_entity_name2id.json', 'r'))
print('finished reading gene_entity_name2id')

# load article data
data_articles = pd.read_csv(f'{path_prefix}/data/pubmed_articles.csv', sep='\t', dtype=str)
data_articles.fillna('')
print('finished reading data_articles')
all_triplet_pmids = pd.read_csv(f'{path_prefix}/data/pmid_list.csv', sep='\t', dtype=str)
print('finished reading pmid_list')

#dict_name2id = {}
#dict_first_name2id = {}
#for entity in ['chemical', 'cellline', 'disease', 'gene', 'mutation', 'species']:
#    name2id_file = json.load(open(f"./../data/{entity}_name2id.json", 'r'))
#    dict_name2id[entity] = name2id_file
#    dict_first_name2id[entity] = {names[:names.find('|')] if names.find('|') != -1 else names: id_ for names, id_ in name2id_file.items()}


class EnumMetaClass(EnumMeta):
    def __getattr__(cls, name):
        if name not in cls.__members__:
            raise ValueError(f"{name} is not a valid attribute for {cls.__name__}. Value attributes are: {cls.__members__.keys()}")
        return super().__getattr__(name)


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


possible_triplets = {
    Relation.ASSOCIATE: {
        'description': "Complex or unclear relationships.",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.DISEASE), (Entity_Type.CHEMICAL, Entity_Type.GENE), (Entity_Type.CHEMICAL, Entity_Type.MUTATION),
                     (Entity_Type.CHEMICAL, Entity_Type.PROTEINMUTATION), (Entity_Type.CHEMICAL, Entity_Type.DNAMUTATION), (Entity_Type.CHEMICAL, Entity_Type.SNP),
                     (Entity_Type.DISEASE, Entity_Type.GENE), (Entity_Type.DISEASE, Entity_Type.MUTATION), (Entity_Type.DISEASE, Entity_Type.PROTEINMUTATION),
                     (Entity_Type.DISEASE, Entity_Type.DNAMUTATION), (Entity_Type.DISEASE, Entity_Type.SNP), (Entity_Type.MUTATION, Entity_Type.MUTATION), 
                     (Entity_Type.MUTATION, Entity_Type.DNAMUTATION), (Entity_Type.MUTATION, Entity_Type.PROTEINMUTATION), (Entity_Type.MUTATION, Entity_Type.SNP),
                     (Entity_Type.PROTEINMUTATION, Entity_Type.MUTATION), (Entity_Type.PROTEINMUTATION, Entity_Type.DNAMUTATION), (Entity_Type.PROTEINMUTATION, Entity_Type.PROTEINMUTATION),
                     (Entity_Type.PROTEINMUTATION, Entity_Type.SNP), (Entity_Type.DNAMUTATION, Entity_Type.MUTATION), (Entity_Type.DNAMUTATION, Entity_Type.DNAMUTATION),
                     (Entity_Type.DNAMUTATION, Entity_Type.PROTEINMUTATION), (Entity_Type.DNAMUTATION, Entity_Type.SNP), (Entity_Type.SNP, Entity_Type.MUTATION),
                     (Entity_Type.SNP, Entity_Type.DNAMUTATION), (Entity_Type.SNP, Entity_Type.PROTEINMUTATION), (Entity_Type.SNP, Entity_Type.SNP)]
    },
    Relation.CAUSE: {
        'description': "Triggering a disease caused by a specific agent",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.DISEASE), (Entity_Type.MUTATION, Entity_Type.DISEASE), (Entity_Type.PROTEINMUTATION, Entity_Type.DISEASE), 
                     (Entity_Type.DNAMUTATION, Entity_Type.DISEASE), (Entity_Type.SNP, Entity_Type.DISEASE)]
    },
    Relation.COMPARE: {
        'description': "Comparing the effects of two chemicals or drugs",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.CHEMICAL)]
    },
    Relation.COTREAT: {
        'description': "Simultaneous administration of multiple drugs",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.CHEMICAL)]
    },
    Relation.DRUG_INTERACT: {
        'description': "Pharmacodynamic interactions between two chemicals",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.CHEMICAL)]
    },
    Relation.INHIBIT: {
        'description': "Reduction in amount or degree of one entity by another",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.MUTATION), (Entity_Type.CHEMICAL, Entity_Type.DNAMUTATION), (Entity_Type.CHEMICAL, Entity_Type.PROTEINMUTATION),
                     (Entity_Type.CHEMICAL, Entity_Type.SNP), (Entity_Type.GENE, Entity_Type.DISEASE)]
    },
    Relation.INTERACT: {
        'description': "Physical interactions, such as protein-binding",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.GENE), (Entity_Type.CHEMICAL, Entity_Type.MUTATION), (Entity_Type.CHEMICAL, Entity_Type.PROTEINMUTATION),
                     (Entity_Type.CHEMICAL, Entity_Type.DNAMUTATION), (Entity_Type.CHEMICAL, Entity_Type.SNP)]
    },
    Relation.NEGATIVE_CORRELATE: {
        'description': "Increases in the amount or degree of one entity; decreases the amount or degree of the other entity",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.GENE), (Entity_Type.CHEMICAL, Entity_Type.MUTATION), (Entity_Type.CHEMICAL, Entity_Type.PROTEINMUTATION), 
                     (Entity_Type.CHEMICAL, Entity_Type.DNAMUTATION), (Entity_Type.CHEMICAL, Entity_Type.SNP), (Entity_Type.GENE, Entity_Type.GENE)]
    },
    Relation.POSITIVE_CORRELATE: {
        'description': "The amount or degree of two entities increase or decrease together",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.CHEMICAL), (Entity_Type.CHEMICAL, Entity_Type.GENE), (Entity_Type.GENE, Entity_Type.GENE)]
    },
    Relation.PREVENT: {
        'description': "Prevention of a disease by a genetic variant",
        'triplets': [(Entity_Type.MUTATION, Entity_Type.DISEASE), (Entity_Type.PROTEINMUTATION, Entity_Type.DISEASE), (Entity_Type.DNAMUTATION, Entity_Type.DISEASE),
                     (Entity_Type.SNP, Entity_Type.DISEASE)]
    },
    Relation.STIMULATE: {
        'description': "Increase in amount or degree of one entity by another",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.MUTATION), (Entity_Type.CHEMICAL, Entity_Type.DNAMUTATION), (Entity_Type.CHEMICAL, Entity_Type.PROTEINMUTATION),
                     (Entity_Type.CHEMICAL, Entity_Type.SNP), (Entity_Type.GENE, Entity_Type.DISEASE)]
    },
    Relation.TREAT: {
        'description': "Treatment of a disease using a chemical or drug",
        'triplets': [(Entity_Type.CHEMICAL, Entity_Type.DISEASE)]
    }
}


@dataclass
class PMID:
    """Represents the unique identifier of a PubMed Publication."""
    id: str

    def __init__(self, id: str):
        if not isinstance(id, str):
            raise ValueError(f"Attribute 'id' of class PMID must be of type string, but received type {type(id)}")
        self.id = id

    def __repr__(self):
        return f"PMID('{self.id}')"

    def __eq__(self, other):
        if isinstance(other, Entity):
            return self.id == other.id
        return False

@dataclass
class Entity:
    """Represents an entity, including its name and type."""
    name: str
    entity_type: Entity_Type
    entity_id: str 

    def __init__(self, name: str, entity_type: Entity_Type):
        if not isinstance(name, str):
            raise ValueError(f"Attribute 'name' of class Entity must be of type string, but received type {type(name)}")
        if not isinstance(entity_type, Entity_Type):
            raise ValueError(f"Attribute 'entity_type' of class Entity must be of type Entity_Type, but received type {type(entity_type)}")

        self.name = name
        self.entity_type = entity_type


    def __repr__(self):
        return f"Entity(name='{self.name}', entity_type={self.entity_type})"

    def __eq__(self, other):
        if isinstance(other, Entity):
            return self.name == other.name and self.entity_type == other.entity_type 
        return False


@dataclass
class Triplet:
    """Represents identified relationship between a subject and object entity, connected with a relation."""
    subject_entity: Entity
    object_entity: Entity
    relation: Relation

    def __init__(self, subject_entity: Entity, object_entity: Entity, relation: Relation):
        if not isinstance(subject_entity, Entity):
            raise ValueError(f"Attribute 'subject_entity' of class Triplet must be of type Entity, but received type {type(subject_entity)}")
        if not isinstance(object_entity, Entity):
            raise ValueError(f"Attribute 'object_entity' of class Triplet must be of type Entity, but received type {type(object_entity)}")
        if not isinstance(relation, Relation):
            raise ValueError(f"Attribute 'relation' of class Triplet must be of type Relation, but received type {type(relation)}")


        self.subject_entity = subject_entity
        self.object_entity = object_entity
        self.relation = relation

    def __repr__(self):
        return f"Triplet(subject={self.subject_entity}, relation={self.relation}, object={self.object_entity})"

    def __eq__(self, other):
        if isinstance(other, Triplet):
            return self.subject_entity == other.subject_entity and \
                self.object_entity == other.object_entity and \
                self.relation == other.relation
        return False


@dataclass
class Article:
    """Represents a PubMed Publication, including its PMID, title, and abstract."""
    pmid: PMID
    title: str
    abstract: str

    def __init__(self, pmid: PMID, title: Optional[str] = None, abstract: Optional[str] = None):
        if not isinstance(pmid, PMID):
            raise ValueError(f"Attribute 'pmid' of class Article must be of type PMID, but received type {type(pmid)}")
        if title and not isinstance(title, str):
            raise ValueError(f"Attribute 'title' of class Article must be of type string, but received type {type(title)}")
        if abstract and not isinstance(abstract, str):
            raise ValueError(f"Attribute 'abstract' of class Article must be of type string, but received type {type(abstract)}")

        self.pmid = pmid
        self.title = title
        self.abstract = abstract
        
    def __repr__(self):
        return f"Article(pmid='{self.pmid}', title='{self.title}')"

    def __eq__(self, other):
        if isinstance(other, Article):
            return self.pmid == other.pmid
        return False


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

    if not isinstance(relation, Relation):
            raise ValueError(f"Input 'relation' must be a Relation enum, but received type {type(relation)}")
    return possible_triplets[relation]['description']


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

    if not isinstance(entity_type, Entity_Type):
            raise ValueError(f"Input 'entity_type' must be an Entity_Type enum, but received type {type(entity_type)}")
    if not isinstance(entity_name, str):
            raise ValueError(f"Input 'entity_name' must be an string, but received type {type(entity_name)}")

    desc = ""
    try:
        if entity_type == Entity_Type.GENE:
            desc = gene_entity_mapping[gene_entity_name2id[entity_type]]['description']

        elif entity_type in [Entity_Type.CHEMICAL, Entity_Type.DISEASE]:
            desc = mesh_tree[mesh_name2id[entity_name][0]]['description']
    except:
        desc = "There is no description available."

    return desc


def check_arguments(head_entities: Optional[List[Entity]] = None,
                    tail_entities: Optional[List[Entity]] = None,
                    head_entity_types: Optional[List[Entity_Type]] = None,
                    tail_entity_types: Optional[List[Entity_Type]] = None,
                    relations: Optional[List[Relation]] = None,
                    article_pmids: Optional[List[PMID]] = None,
                    text_description: Optional[str] = None):
    """
    Auxiliary function. Check if the arguments to the following functions are valid arguments.

    Parameters:
        head_entities (Optional[List[Entity]]): List of subject entities in a relation to be included. If None, all head entities are included.
        tail_entities (Optional[List[Entity]]): List of object entities in a relation to be included. If None, all tail entities are included.
        head_entity_types (Optional[List[Entity_Type]]): List of subject entity types in a relation to be included. If None, all subject entity types are included.
        tail_entity_types (Optional[List[Entity_Type]]): List of object entity types in a relation to be included. If None, all object entity types are included.
        relations (Optional[List[Relation]]): List of possible relations to be included. If None, all relations are included.
        article_pmids (Optional[List[PMID]]): List of PubMed Identifiers to be included. If None, all PMIDs are included.
        text_description (Optional[str]): Texual description to match with the source pmid article title and abstract. If none, the returned entities are sorted based on appearing frequency in descending order. Otherwise, sorted by relevance of source news article to descriptionTexual description to match with the source pmid article title and abstract. If none, the returned entities are sorted based on appearing frequency in descending order. Otherwise, sorted by relevance of source news article to description. 

    Returns:
        None
    """

    if head_entities:
        if not isinstance(head_entities, list):
            raise ValueError(f"Input 'head_entities' must be a list, but received type {type(head_entities)}")
        if not all(isinstance(head_entity, Entity) for head_entity in head_entities):
            raise ValueError(f"Elements in 'head_entities' must be Entity objects")
    if tail_entities:
        if not isinstance(tail_entities, list):
            raise ValueError(f"Input 'tail_entities' must be a list, but received type {type(tail_entities)}")
        if not all(isinstance(tail_entity, Entity) for tail_entity in tail_entities):
            raise ValueError(f"Elements in 'tail_entities' must be Entity objects")
    if head_entity_types:
        if not isinstance(head_entity_types, list):
            raise ValueError(f"Input 'head_entity_types' must be a list, but received type {type(head_entity_types)}")
        if not all(isinstance(entity_type, Entity_Type) for entity_type in head_entity_types):
            raise ValueError(f"Elements in 'head_entity_types' must be Entity_Type enums")
    if tail_entity_types:
        if not isinstance(tail_entity_types, list):
            raise ValueError(f"Input 'tail_entity_types' must be a list, but received type {type(tail_entity_types)}")
        if not all(isinstance(entity_type, Entity_Type) for entity_type in tail_entity_types):
            raise ValueError(f"Elements in 'tail_entity_types' must be Entity_Type enums")
    if relations:
        if not isinstance(relations, list):
            raise ValueError(f"Input 'relations' must be a list, but received type {type(relations)}")
        if not all(isinstance(relation, Relation) for relation in relations):
            raise ValueError(f"Elements in 'relations' must be Relation objects")
    if article_pmids:
        if not isinstance(article_pmids, list):
            raise ValueError(f"Input 'article_pmids' must be a list, but received type {type(article_pmids)}")
        if not all(isinstance(pmid, PMID) for pmid in article_pmids):
            raise ValueError(f"Elements in 'article_pmids' must be str objects")
    if text_description and not isinstance(text_description, str):
            raise ValueError(f"Input 'text_description' must be a string, but received type {type(text_description)}")


def get_entity_type(entity_info: str) -> Entity_Type:
    """
    Auxiliary function. Return the Entity_Type object of the given input entity type.
    
    Parameters:
        entity_info (str): String containing the entity type and corresponding identifier.

    Returns:
        str: The entity type information of the entity.
    """
    entity_type = entity_info.split('|')[0].lower()
    return Entity_Type(entity_type)

def get_entities(head_entities: Optional[List[Entity]] = None,
                 tail_entities: Optional[List[Entity]] = None,
                 head_entity_types: Optional[List[Entity_Type]] = None,
                 tail_entity_types: Optional[List[Entity_Type]] = None,
                 relations: Optional[List[Relation]] = None,
                 article_pmids: Optional[List[PMID]] = None,
                 text_description: Optional[str] = None) -> List[Entity]:
    """
    Given entity, relation, and/or article pmid query information, return identified Entity objects if found.

    Inherits common filter parameters from check_arguments. See check_arguments for more details on these parameters.
    Parameters 'head_entities' and 'tail_entities' must be mutually exclusive when the function is called.

    Returns:
        List[Entity]: A list of maximum 30 entities matching the specified conditions.
    """

    check_arguments(head_entities=head_entities, tail_entities=tail_entities, 
                    head_entity_types=head_entity_types, tail_entity_types=tail_entity_types,
                    relations=relations, article_pmids=article_pmids,
                    text_description=text_description)

    if head_entities and tail_entities:
        raise ValueError("Both 'head_entities' and 'tail_entities' cannot be provided simultaneously in get_entities. Please provide only one of these inputs")
    
    #problems with both having entity inputs and entity_type inputs??

    cur_data = data_kg.copy()
    if head_entities:
        cur_data = cur_data[cur_data['Entity_Name1'].isin([entity.name for entity in head_entities])]
    if tail_entities:
        cur_data = cur_data[cur_data['Entity_Name2'].isin([entity.name for entity in tail_entities])]
    if relations:
        cur_data = cur_data[cur_data['Relation'].isin([relation.value for relation in relations])]
    if article_pmids:
        cur_data = cur_data[cur_data['PMID'].isin([pmid.id for pmid in article_pmids])]
    if head_entity_types:
        cur_entity_types = cur_data['Entity1'].str.split('|').str[0].str.lower()
        cur_data = cur_data[cur_entity_types.isin([entity_type.value for entity_type in head_entity_types])]
    if tail_entity_types:
        cur_entity_types = cur_data['Entity2'].str.split('|').str[0].str.lower()
        cur_data = cur_data[cur_entity_types.isin([entity_type.value for entity_type in tail_entity_types])]

    if len(cur_data) == 0: return [] # Reserve return type first

    if not text_description:
        #rank the entities based on pmid frequency
        #cur_data = cur_data.drop_duplicates(subset='Triplet', keep='first')
        pmid_count_mapping = all_triplet_pmids.set_index('Triplet')['PMID_List_Count']
        cur_data['PMID_List_Count'] = cur_data['Triplet'].map(pmid_count_mapping)
        cur_data = cur_data.sort_values(by='PMID_List_Count', ascending=False)
    else:
        #rank the entities based on text_description similarity
        pmid_list = cur_data['PMID'].unique().tolist()
        cur_articles = data_articles[data_articles['PMID'].isin(pmid_list)]

        corpus = cur_articles['Title'] + ' ' + cur_articles['Abstract']

        tokenized_corpus = [str(doc).split(' ') for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = text_description.split(' ')
        doc_scores = bm25.get_scores(tokenized_query)
        top_indices = np.argsort(doc_scores)[::-1]
        cur_articles = cur_articles.iloc[top_indices]
        pmid_list = cur_articles['PMID'].tolist()

        priority_dict = {key: i for i, key in enumerate(pmid_list)}
        cur_data['PMID_Priority'] = cur_data['PMID'].map(priority_dict)
        cur_data = cur_data.sort_values(by='PMID_Priority')


    res_entities = []

    if head_entities or tail_entities: #then we must be finding the other entities

        if head_entities: cur_entity_name, cur_entity_type = 'Entity_Name2', 'Entity2'
        else: cur_entity_name, cur_entity_type = 'Entity_Name1', 'Entity1'

        for idx, row in cur_data.iterrows():
            if len(res_entities) >= 30: break
            try:
                entity = Entity(name=row[cur_entity_name], entity_type=get_entity_type(row[cur_entity_type]))
                if entity not in res_entities: res_entities.append(entity)
            except: continue

    else:
        for idx, row in cur_data.iterrows():
            if len(res_entities) >= 30: break
            try:
                entity = Entity(name=row['Entity_Name1'], entity_type=get_entity_type(row['Entity1']))
                if entity not in res_entities: res_entities.append(entity)
            except: continue
            try: 
                entity = Entity(name=row['Entity_Name2'], entity_type=get_entity_type(row['Entity2']))
                if entity not in res_entities: res_entities.append(entity)
            except: continue

    return res_entities[:30]


def get_relations(head_entities: Optional[List[Entity]] = None,
                  tail_entities: Optional[List[Entity]] = None,
                  head_entity_types: Optional[List[Entity_Type]] = None,
                  tail_entity_types: Optional[List[Entity_Type]] = None,
                  article_pmids: Optional[List[PMID]] = None,
                  text_description: Optional[str] = None) -> List[Relation]:
    """
    Given entity and/or article pmid query information, return identified relation objects if found.

    Inherits common filter parameters from check_arguments, EXCEPT relations (Optional[List[Relation]]), which is not a parameter for get_relations. See check_arguments for more details on these parameters.

    Returns:
        List[Relation]: A list of maximum 12 relations matching the specified conditions.

    Example:
        >>> get_relations(head_entities=[Entity(name="DTG", entity_type=Entity_Type.CHEMICAL)], tail_entities=[Entity(name="diabetes", entity_type=Entity_Type.DISEASE)])
        [Relation.CAUSE: 'cause']
    """

    check_arguments(head_entities=head_entities, tail_entities=tail_entities, 
                    head_entity_types=head_entity_types, tail_entity_types=tail_entity_types,
                    article_pmids=article_pmids, text_description=text_description)

    cur_data = data_kg.copy()
    if head_entities:
        cur_data = cur_data[cur_data['Entity_Name1'].isin([entity.name for entity in head_entities])]
    if tail_entities:
        cur_data = cur_data[cur_data['Entity_Name2'].isin([entity.name for entity in tail_entities])]
    if article_pmids:
        cur_data = cur_data[cur_data['PMID'].isin([pmid.id for pmid in article_pmids])]
    if head_entity_types:
        cur_entity_types = cur_data['Entity1'].str.split('|').str[0].str.lower()
        cur_data = cur_data[cur_entity_types.isin([entity_type.value for entity_type in head_entity_types])]
    if tail_entity_types:
        cur_entity_types = cur_data['Entity2'].str.split('|').str[0].str.lower()
        cur_data = cur_data[cur_entity_types.isin([entity_type.value for entity_type in tail_entity_types])]

    if len(cur_data) == 0: return [] # Reserve return type first

    if not text_description:
        relation_frequency = cur_data['Relation'].value_counts().index.tolist()
        return [Relation(relation) for relation in relation_frequency]


    pmid_list = cur_data['PMID'].unique().tolist()
    cur_articles = data_articles[data_articles['PMID'].isin(pmid_list)]

    corpus = cur_articles['Title'] + ' ' + cur_articles['Abstract']

    tokenized_corpus = [str(doc).split(' ') for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = text_description.split(' ')
    doc_scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(doc_scores)[::-1]
    cur_articles = cur_articles.iloc[top_indices]
    pmid_list = cur_articles['PMID'].tolist()

    res_relations = []
    for pmid in pmid_list:
        cur_pmid_relations = cur_data[cur_data['PMID'] == pmid]
        relation_frequency = cur_pmid_relations['Relation'].value_counts().index.tolist()
        for relation in relation_frequency:
            cur_relation = Relation(relation)
            if cur_relation not in res_relations: res_relations.append(cur_relation)
    return res_relations


def get_triplets(head_entities: Optional[List[Entity]] = None,
                   tail_entities: Optional[List[Entity]] = None,
                   head_entity_types: Optional[List[Entity_Type]] = None,
                   tail_entity_types: Optional[List[Entity_Type]] = None,
                   relations: Optional[List[Relation]] = None,
                   article_pmids: Optional[List[PMID]] = None,
                   text_description: Optional[str] = None) -> List[Triplet]:
    """
    Given entity, relation, and/or article pmid query information, return identified triplets if found.

    Inherits common filter parameters from check_arguments. See check_arguments for more details on these parameters.

    Returns:
        List[Triplet]: A list of maximum 30 triplets matching the specified conditions.
    """

    check_arguments(head_entities=head_entities, tail_entities=tail_entities, 
                    head_entity_types=head_entity_types, tail_entity_types=tail_entity_types,
                    relations=relations, article_pmids=article_pmids,
                    text_description=text_description)

    cur_data = data_kg.copy()
    if head_entities:
        cur_data = cur_data[cur_data['Entity_Name1'].isin([entity.name for entity in head_entities])]
    if tail_entities:
        cur_data = cur_data[cur_data['Entity_Name2'].isin([entity.name for entity in tail_entities])]
    if relations:
        cur_data = cur_data[cur_data['Relation'].isin([relation.value for relation in relations])]
    if article_pmids:
        cur_data = cur_data[cur_data['PMID'].isin([pmid.id for pmid in article_pmids])]
    if head_entity_types:
        cur_entity_types = cur_data['Entity1'].str.split('|').str[0].str.lower()
        cur_data = cur_data[cur_entity_types.isin([entity_type.value for entity_type in head_entity_types])]
    if tail_entity_types:
        cur_entity_types = cur_data['Entity2'].str.split('|').str[0].str.lower()
        cur_data = cur_data[cur_entity_types.isin([entity_type.value for entity_type in tail_entity_types])]

    if len(cur_data) == 0: return [] # Reserve return type first

    if not text_description:
        res_triplets = []

        triplet_frequency = cur_data['Triplet'].value_counts().index.tolist()
        for triplet in triplet_frequency:
            if len(res_triplets) >= 30: break
            try:
                row = cur_data[cur_data['Triplet'] == triplet].iloc[0]
                subject_entity = Entity(name=row['Entity_Name1'], entity_type=get_entity_type(row['Entity1']))
                object_entity = Entity(name=row['Entity_Name2'], entity_type=get_entity_type(row['Entity2']))
                relation = Relation(row['Relation'])
                res_triplets.append(Triplet(subject_entity=subject_entity, object_entity=object_entity, relation=relation))
            except: continue

        return res_triplets

    pmid_list = cur_data['PMID'].unique().tolist()
    cur_articles = data_articles[data_articles['PMID'].isin(pmid_list)]

    corpus = cur_articles['Title'] + ' ' + cur_articles['Abstract']

    tokenized_corpus = [str(doc).split(' ') for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = text_description.split(' ')
    doc_scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(doc_scores)[::-1]
    cur_articles = cur_articles.iloc[top_indices]
    pmid_list = cur_articles['PMID'].tolist()

    res_triplets = []
    for pmid in pmid_list:
        if len(res_relations) >= 30: break
        cur_pmid_triplets = cur_data[cur_data['PMID'] == pmid]
        # reverse the order of the triplets to get latest first
        cur_pmid_triplets = cur_pmid_triplets.sort_values(by='Date', ascending=False)
        for _, row in cur_pmid_triplets.iterrows():
            try:
                subject_entity = Entity(name=row['Entity_Name1'], entity_type=get_entity_type(row['Entity1']))
                object_entity = Entity(name=row['Entity_Name2'], entity_type=get_entity_type(row['Entity2']))
                relation = Relation(row['Relation'])
                triplet = Triplet(subject_entity=subject_entity, object_entity=object_entity, relation=relation)
                if triplet not in res_triplets:
                    res_triplets.append(triplet)
            except: continue
    return res_triplets


def get_articles(head_entities: Optional[List[Entity]] = None,
                 tail_entities: Optional[List[Entity]] = None,
                 head_entity_types: Optional[List[Entity_Type]] = None,
                 tail_entity_types: Optional[List[Entity_Type]] = None,
                 relations: Optional[List[Relation]] = None,
                 text_description: Optional[str] = None) -> List[PMID]:
    """
    Given entity and/or relation query information, return identified article pmids if found.

    Inherits common filter parameters from check_arguments, EXCEPT article_pmids (Optional[List[PMID]]), which is not a parameter for get_articles. See check_arguments for more details on these parameters.

    Returns:
        List[PMID]: A list of maximum 5 article PMIDs matching the specified conditions.
    """

    check_arguments(head_entities=head_entities, tail_entities=tail_entities, 
                    head_entity_types=head_entity_types, tail_entity_types=tail_entity_types,
                    relations=relations, text_description=text_description)

    cur_data = data_kg.copy()
    if head_entities:
        cur_data = cur_data[cur_data['Entity_Name1'].isin([entity.name for entity in head_entities])]
    if tail_entities:
        cur_data = cur_data[cur_data['Entity_Name2'].isin([entity.name for entity in tail_entities])]
    if relations:
        cur_data = cur_data[cur_data['Relation'].isin([relation.value for relation in relations])]
    if head_entity_types:
        cur_entity_types = cur_data['Entity1'].str.split('|').str[0].str.lower()
        cur_data = cur_data[cur_entity_types.isin([entity_type.value for entity_type in head_entity_types])]
    if tail_entity_types:
        cur_entity_types = cur_data['Entity2'].str.split('|').str[0].str.lower()
        cur_data = cur_data[cur_entity_types.isin([entity_type.value for entity_type in tail_entity_types])]

    if len(cur_data) == 0: return [] # Reserve return type first

    if not text_description:
        pmid_list = cur_data['PMID'].value_counts().index.tolist()

    else:
        # with text description
        pmid_list = cur_data['PMID'].unique().tolist()
        cur_articles = data_articles[data_articles['PMID'].isin(pmid_list)]

        corpus = cur_articles['Title'] + ' ' + cur_articles['Abstract']

        tokenized_corpus = [str(doc).split(' ') for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = text_description.split(' ')
        doc_scores = bm25.get_scores(tokenized_query)
        top_indices = np.argsort(doc_scores)[::-1]
        cur_articles = cur_articles.iloc[top_indices]
        pmid_list = cur_articles['PMID'].tolist()

    return [PMID(pmid) for pmid in pmid_list][:5]


def browse_articles(article_pmids: List[PMID] = None) -> List[Article]:
    """
    Given a list of article PMIDs, return the corresponding PubMed article, including its title and abstract if found.

    Paramters:
        article_pmids (List[PMID]): a list of PubMed Identifiers.

    Returns:
        List[Article]: A list of Article objects, each containing the PMID, Title, and Abstract of the corresponding article pmid.
    """

    check_arguments(article_pmids=article_pmids)

    res_articles = []
    for pmid in article_pmids:
        article_df = data_articles[data_articles['PMID'] == pmid.id]
        if not article_df.empty:
            article = Article(pmid=pmid,title=str(article_df.iloc[0]['Title']), abstract=str(article_df.iloc[0]['Abstract']))
            res_articles.append(article)
    return res_articles


#related to kg
def get_shortest_entity_paths(head_entity: Entity, tail_entity: Entity, intermediate_entity: Optional[Entity] = None) -> List[List[Triplet]]:
    """
    Given two entities, find shortest path(s) of connecting both entities, constrained by intermediate_entity if given.

    Parameters:
        head_entity (Entity): the starting entity of the path search.
        tail_entity (Entity): the ending entity of the path search.
        intermediate_entity (Optional[Entity]): An optional entity that the path must contain.

    Returns:
        List[List[Triplet]]: A list of shortest paths, each path contains a list of triplets denoting the relation between the entities on the path.
        
    """
    entity1_str = head_entity.entity_type.value + '|' + head_entity.name
    entity2_str = tail_entity.entity_type.value + '|' + tail_entity.name

    def get_path_triplets(list_of_paths) -> List[Triplet]:
        result_paths = []
        for path in list_of_paths:
            cur_path = []
            prev_type, prev_name = path[0].split('|')
            subject_entity = Entity(name=prev_name, entity_type=Entity_Type(prev_type))
            for i in range(1, len(path)):
                cur_type, cur_name = path[i].split('|')
                object_entity = Entity(name=prev_name, entity_type=Entity_Type(prev_type))
                relation = Relation(data_graph[path[i-1]][path[i]][0]['relation'])
                cur_path.append(Triplet(subject_entity=subject_entity, relation=relation, object_entity=object_entity))
                subject_entity = object_entity

            result_paths.append(cur_path)

        return result_paths

    if intermediate_entity:
        inter_entity_str = intermediate_entity.entity_type.value + '|' + intermediate_entity.name
        before_paths = list(nx.all_shortest_paths(data_graph, entity1_str, inter_entity_str))
        after_paths = list(nx.all_shortest_paths(data_graph, inter_entity_str, entity2_str))
        before_paths = get_path_triplets(before_paths)
        after_paths = get_path_triplets(after_paths)

        result_paths = []
        for path1 in before_paths:
            for path2 in after_paths:
                result_paths.append(path1 + path2)
        
    else:
        all_paths = list(nx.all_shortest_paths(data_graph, entity1_str, entity2_str))
        result_paths = get_path_triplets(all_paths)
    
    return result_paths[:30]


def get_mesh_parents(input_name: str) -> List[str]:
    """
    Given a 'Disease' or 'Chemical' entity name, return the supersets, or parents, of the input entity.

    Parameters:
        input_name (str): The name of a 'Disease' or 'Chemical' entity, in natural language.

    Returns:
        List[str]: The supersets, or parents, of the input entity, in natural language.
    """
    return [parent['name'] for parent in mesh_tree[mesh_name2id[input_name][0]]['parents']]


def get_mesh_children(input_name: str) -> List[str]:
    """
    Given a 'Disease' or 'Chemical' entity name, return the subsets, or children, of the input entity.

    Parameters:
        input_name (str): The name of a 'Disease' or 'Chemical' entity, in natural language.

    Returns:
        List[str]: The subsets, or children, of the input entity, in natural language.
    """
    return [child['name'] for child in mesh_tree[mesh_name2id[input_node][0]]['children']]


def get_mesh_siblings(input_name: str) -> List[str]:
    """
    Given a 'Disease' or 'Chemical' entity name, return the siblings (at same level in mesh tree) of the input entity.

    Parameters:
        input_name (str): The name of a 'Disease' or 'Chemical' entity, in natural language.

    Returns:
        List[str]: The siblings (same level entities) of the input entity, in natural language.
    """

    result = []
    cur_node = mesh_name2id[input_name][0]
    for parent in cur_node['parents']:
        for child in parent['children']:
            if child != cur_node and child not in result:
                result.append(child)
    return [mesh_tree[node]['name'] for node in result]

