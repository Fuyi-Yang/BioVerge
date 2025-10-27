from APIs.api_implementation import Entity, Relation, PMID, Article, Entity_Type, Triplet, data_kg, check_arguments, get_triplets, get_entity_type, get_articles, browse_articles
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
from collections import defaultdict

"""
Duplicates the necessary part of the API to obtaint triplets
"""


def fetch_triplet(name: str, entity_type: str) -> Tuple[List[Triplet], List[Triplet]]:
    """
    Invokes get_triplets with Entity(name, entity_type) as both head and tail
    """
    try:
        entity_type_enum = get_entity_type(entity_type)
    except ValueError:
        return "Invalid entity type"
    head_triplets = get_triplets(head_entities=[Entity(name=name, entity_type=entity_type_enum)])
    tail_triplets = get_triplets(tail_entities=[Entity(name=name, entity_type=entity_type_enum)])
    return head_triplets,tail_triplets

def triplet_key(t) -> Tuple[str, str, str]:
    """
    Helper function for making a triplet immutable while preserving key information
    """
    return (
        t.subject_entity.name,
        t.relation.name,
        t.object_entity.name,
    )


def filter_triplets_with_entity_path(
    triplets: List[Triplet],
    e1_name: str,
    e1_type: str,
    e2_name: str,
    e2_type: str,
) -> List[Triplet]:
    """
    Filters the input triplets to include only:
    - Direct connection (e1, r, e2)
    - One hop connection (e1, r1, et), (et, r2, e2)

    Returns list of all matching triplets
    """

    try:
        entity_type_enum_1 = get_entity_type(e1_type)
        entity_type_enum_2 = get_entity_type(e2_type)
    except ValueError:
        return "Invalid entity type"

    e1 = Entity(name=e1_name, entity_type=entity_type_enum_1)
    e2 = Entity(name=e2_name, entity_type=entity_type_enum_2)

    direct_matches = []
    intermediate_matches = []

    # Map subject_entity to triplet

    forward_map = defaultdict(list)
    for triplet in triplets:
        # subject_entity_s, relations_s, object_entity_s = triplet_key(triplet)
        forward_map[triplet.subject_entity.name].append(triplet)

    # All direct matches (e1, r, e2)
    for triplet in forward_map[e1.name]:    # Only string for key
        if triplet.object_entity == e2:
            direct_matches.append(triplet)

    # Find 2-hop matches: (e1, r1, e3), (e3, r2, e2)
    for t1 in forward_map[e1.name]:
        e3 = t1.object_entity
        if e3 == e2:
            continue  # already caught as direct match
        for t2 in forward_map.get(e3.name, []):
            if t2.object_entity == e2:
                intermediate_matches.extend([t1, t2])

    return direct_matches + intermediate_matches

def fetch_article_list(name: str, entity_type: str) -> Tuple[List[Article], List[Article]]:
    try:
        entity_type_enum = get_entity_type(entity_type)
    except ValueError:
        return "Invalid entity type"
    head_article_pmid_list = get_articles(head_entities=[Entity(name=name, entity_type=entity_type_enum)])
    tail_article_pmid_list = get_articles(tail_entities=[Entity(name=name, entity_type=entity_type_enum)])


    head_article_list = browse_articles(head_article_pmid_list)
    tail_article_list = browse_articles(tail_article_pmid_list)
    return head_article_list, tail_article_list




def test():
    articles_1 = fetch_article_list(name="RS#:1990760|HGVS:p.A946T", entity_type="snp")
    articles_2 = fetch_article_list(name="2'-deoxyadenylyl-(3'-5')-2'-deoxyadenosine",entity_type="chemical")
    
    print("FIRST BATCH -------")

    for article in articles_1:
        print(article.title)
        print(article.abstract)

    print("SECOND BATCH -------")

    for article in articles_2:
        print(article.title)
        print(article.abstract)

if __name__ == '__main__':
    test()
