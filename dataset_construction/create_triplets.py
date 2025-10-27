import json
import sys
import os
import numpy as np
import pandas as pd
import argparse
from collections import Counter
from tqdm import tqdm
from download_data import download_pubtator

entities = ['Chemical', 'Cellline', 'Disease', 'Gene', 'Mutation', 'Species']

def getargs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_file', '-i', type=str, default="../data/relation2pubtator3")
    parser.add_argument('--pubmed_articles_path', '-p', type=str, default="../data/pubmed_articles.csv")
    parser.add_argument('--out_path', '-o', type=str, default="../data")
	

    args = parser.parse_args()
    args.in_file = os.path.abspath(args.in_file)
    args.pubmed_articles_path= os.path.abspath(args.pubmed_articles_path)
    args.entity_file_path = os.path.dirname(args.in_file)
    args.in_file_name = os.path.basename(args.in_file)
    args.out_path = os.path.abspath(args.out_path)

    return args

def allname2ids(entity_type, entity_file_path, out_path):

    print(f"Creating name2id file for {entity_type} entity type...\n")
    entity_file = entity_type.lower() + "2pubtator3"

    print("reading from:", entity_file)
    if not os.path.exists(os.path.join(entity_file_path, entity_file)):
        download_pubtator(entity_file_path, entity_file)
    entity_id2name = pd.read_csv(entity_file_path + f"/{entity_file}", header=None, sep='\t', dtype=str, on_bad_lines='warn')
    
    print("finished reading...", end=' ')
    print("Number of all file entries:", len(entity_id2name), '\n')

    print("extracting name2id in:", entity_file)
    dict_id2names = {}
    for index, row in tqdm(entity_id2name.iterrows(), total=len(entity_id2name)):
        entity, id, name = row[1:4]
        if id in ['-', '', 'nan']: continue
        try:
            name_list = str(name).split('|')
            new_name_list = dict_id2names.setdefault(id, []).extend(name_list)
        except: continue


    print("finished extracting id2name... Processing id2name...\n")

    final_id2name_dict = {}
    for id, names in tqdm(dict_id2names.items(), total=len(dict_id2names)):
        filtered_list = [x for x in names if x not in ['nan', '', '-']]
        if filtered_list:
            filtered_list = Counter(filtered_list)
            filtered_list = [item for item, count in filtered_list.most_common()]
            most_common_name = filtered_list[0]
            final_id2name_dict[id] = filtered_list

    print("Processing name2id...\n")

    final_name2id_dict = {}
    for id, names in tqdm(final_id2name_dict.items(), total=len(final_id2name_dict)):
        name = names[0]
        final_name2id_dict.setdefault(name, []).append(id)

    name2id_output_file = os.path.join(out_path, f"{entity_type.lower()}_name2id.json")
    id2name_output_file = os.path.join(out_path, f"{entity_type.lower()}_id2name.json")
    #output_file = os.path.join(out_path, f"{entity_type.lower()}_id2name.json")
    print("writing to files...")
    with open(id2name_output_file, 'w') as id2name_file:
        print(json.dumps(final_id2name_dict), file=id2name_file)
    with open(name2id_output_file, 'w') as name2id_file:
        print(json.dumps(final_name2id_dict), file=name2id_file)
    print("finished writing... \n")


def allrelation2names(in_file, entity_file_path, out_path, pubmed_articles_path):

    print("Reading input file:", in_file)
    all_relations = pd.DataFrame()
    chunk_size = 1000000
    for chunk in tqdm(pd.read_csv(in_file, header=None, sep='\t', dtype=str, chunksize=chunk_size), desc=f"(chunksize: {chunk_size})"):
        all_relations = pd.concat([all_relations, chunk], ignore_index=True)
    print("finished reading...\n")

    RELATION_COL_NAMES = ['PMID', 'Relation', 'Entity1', 'Entity2']
    all_relations.columns = RELATION_COL_NAMES
    all_relations.drop_duplicates(inplace=True)

    print("Total Number Of Relations:", len(all_relations), '\n')
    num_relations = len(all_relations)
    all_relations.fillna('-', inplace=True)

    entity_id2name = {}
    print("reading all id2name files...\n")

    for entity_type in entities:

        if entity_type.lower() in ['disease', 'chemical']:
            id2name_mapping_file = 'mesh_name2id.json'
        elif entity_type.lower() == 'species':
            id2name_mapping_file = 'species_taxonomy.json'
        elif entity_type.lower() == 'gene':
            id2name_mapping_file = 'gene_entity_mapping.json'
        else:
            id2name_mapping_file = entity_type.lower() + "_id2name.json"

        print("reading from: ", id2name_mapping_file)
        if not os.path.exists(os.path.join(entity_file_path, id2name_mapping_file)):
            allname2ids(entity_type, entity_file_path, out_path)
        id2name_dict = json.load(open(os.path.join(entity_file_path, id2name_mapping_file), 'r'))
        
        # NOTE: Process the id2name dict a little for Chemical and Disease entity types
        if entity_type.lower() in ['disease', 'chemical']:
            id2name_dict = {f"MESH:{value[0]}": [key] for key, value in id2name_dict.items()}
        if entity_type.lower() == 'gene':
            id2name_dict = {id: [name['Symbol']] for id, name in id2name_dict.items()}

        entity_id2name[entity_type] = id2name_dict

    print("finished reading... Processing file...\n")
    
    def get_id2name_mapping(entity):
        entity_type, key = entity.split('|')
        return entity_id2name[entity_type][key][0] if (entity_type in entity_id2name and key in entity_id2name[entity_type]) else '-'

    all_relations['Entity_Name1'] = all_relations['Entity1'].map(get_id2name_mapping)
    all_relations['Entity_Name2'] = all_relations['Entity2'].map(get_id2name_mapping)


    print("processing Mutations differently...")
    for idx, row in tqdm(all_relations.iterrows(), total=len(all_relations)):

        type1, id1 = row['Entity1'].split('|')
        if type1 not in entities:
            id1_list = id1.split(';')
            if len(id1_list) == 1: all_relations.at[idx, 'Entity_Name1'] = id1_list[0]
            else: all_relations.at[idx, 'Entity_Name1'] = '|'.join(id1_list[:-1])

        type2, id2 = row['Entity2'].split('|')
        if type2 not in entities:
            id2_list = id2.split(';')
            if len(id2_list) == 1: all_relations.at[idx, 'Entity_Name2'] = id2_list[0]
            else: all_relations.at[idx, 'Entity_Name2'] = '|'.join(id2_list[:-1])

    print("finished processing...\n")

    # Read in the dates
    print("reading pubmed articles from:", pubmed_articles_path)
    pubmed_articles = pd.read_csv(pubmed_articles_path, sep='\t', dtype=str)
    #pubmed_articles = pubmed_articles.drop_duplicates(subset='PMID', keep='first')
    print("finished reading pubmed articles...\n")
    
    pmid_get_date = pubmed_articles.set_index('PMID')['Date']
    all_relations['Date'] = all_relations['PMID'].map(pmid_get_date)
    print("finished adding date...\n")

    # remove newer hypothesis to maintain consistency with our results before 2024-09-19
    all_relations = all_relations[all_relations['Date'] <= '2024-09-19']


    #add PMID info
    print('adding triplet and triplet pmids...')
    all_relations['Triplet'] = all_relations['Entity_Name1']+"&&"+all_relations['Relation']+"&&"+all_relations['Entity_Name2']

    pmid_list = all_relations.groupby('Triplet')['PMID'].apply(list).reset_index(name='PMID_List')
    pmid_list['PMID_List_Count'] = pmid_list['PMID_List'].apply(len)
    print('finished adding triplet pmids...')
    pmid_list_file = os.path.join(out_path, 'pmid_list.csv')
    print('saving pmid list to:', pmid_list_file, '\n')
    pmid_list.to_csv(pmid_list_file, sep='\t', index=False)

    #write output
    output_file = os.path.join(out_path, 'relation_id2name.csv')
    print("saving all relations to:", output_file)
    all_relations.to_csv(output_file, sep='\t', index=False)
    print("finished saving...\n")


def main():
    args = getargs()

    if not os.path.exists(args.in_file):
        print("creating directory...")
        dir = os.path.dirname(args.in_file)
        os.makedirs(dir, exist_ok=True)
        print("finished creating directory...\n")

    if args.in_file_name == 'relation2pubtator3':
        allrelation2names(args.in_file, args.entity_file_path, args.out_path, args.pubmed_articles_path)
    elif args.in_file_name == 'bioconcepts2pubtator3':
        print("reading from separate entity files instead... \n")
        for entity_type in entities:
            allname2ids(entity_type, args.entity_file_path, args.out_path)
    else:
        entity_type = args.in_file_name[:args.in_file_name.index('2')]
        allname2ids(entity_type, args.entity_file_path, args.out_path)

if __name__ == "__main__":
    main()
