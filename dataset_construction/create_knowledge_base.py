import os
import pandas as pd
import argparse
import networkx as nx
from tqdm import tqdm
import pickle


def getargs():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--in_file', type=str, default='./../data/relation_id2name.csv')
    parser.add_argument('-o', '--out_path', type=str, default='./../data/')
    parser.add_argument('--choice', type=str, default="all", choices=['all', 'data_kg', 'kg_graph'])

    args = parser.parse_args()
    args.in_file = os.path.abspath(args.in_file)
    args.out_path = os.path.abspath(args.out_path)

    return args

def create_kg_csv(data_kg, out_path):

    out_file = os.path.join(out_path, "data_kg.csv")
    print("saving to:", out_file)
    data_kg.to_csv(out_file, sep='\t', index=False)

def create_kg_graph(data_kg, out_path):

    data_graph = nx.MultiGraph()
    count = 0
    for idx, row in tqdm(data_kg.iterrows(), total=len(data_kg)):

        entity1_type = row['Entity1'].split('|')[0].lower()
        entity2_type = row['Entity2'].split('|')[0].lower()
        entity1 = entity1_type + '|' + row['Entity_Name1']
        entity2 = entity2_type + '|' + row['Entity_Name2']
        relation = row['Relation'].lower()
        if not data_graph.has_edge(entity1, entity2) or not any(relation == rel['relation'] for rel in data_graph[entity1][entity2].values()):
            data_graph.add_edge(entity1, entity2, relation=relation)
            count += 1

    out_file = os.path.join(out_path, "data_graph.pickle")
    print("total edges added:", count)
    print("saving to:", out_file)
    pickle.dump(data_graph, open(out_file, 'wb'))

if __name__ == '__main__':
    args = getargs()
    print("reading from:", args.in_file)
    all_relations = pd.read_csv(args.in_file, sep='\t', dtype=str)
    print("finished reading... Processing kg...\n")
    data_kg = all_relations[all_relations['Date'] < '2024-01-01']
    if args.choice == "data_kg":
        create_kg_csv(data_kg, args.out_path)
    elif args.choice == "data_graph":
        create_kg_graph(data_kg, args.out_path)
    else:
        create_kg_csv(data_kg, args.out_path)
        create_kg_graph(data_kg, args.out_path)

