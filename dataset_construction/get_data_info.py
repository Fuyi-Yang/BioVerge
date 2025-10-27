import os
import json
import argparse
import pandas as pd
from tqdm import tqdm
import xml.etree.ElementTree as ET

PUBMED_LINK_BASELINE = 'https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/'
PUBMED_LINK_UPDATE = "https://ftp.ncbi.nlm.nih.gov/pubmed/updatefiles/"
MESH_LINK = "https://nlmpubs.nlm.nih.gov/projects/mesh/2024/xmlmesh/"
SPECIES_LINK = ""
GENE_LINK = "https://ftp.ncbi.nih.gov/gene/DATA/"

def getargs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_basepath', '-i', type=str, default='../data/') 
    parser.add_argument('--out_path', '-o', type=str, default="../data/")
    parser.add_argument('--info_type', type=str, default="all", choices=['all', 'mesh_tree', 'pubmed', 'gene', 'species'])

    args = parser.parse_args()
    return args


def get_mesh_info(in_path, out_path):

    mesh_files = ['desc2024.xml', 'pa2024.xml', 'qual2024.xml', 'supp2024.xml']


    def insert_into_tree(mesh_tree, path, mesh_id, name):
        for depth in range(len(path)):
            # Construct the unique path identifier for the current node and parent
            current_path = '.'.join(path[:depth + 1])
            parent_path = '.'.join(path[:depth]) if depth > 0 else None

            if current_path not in mesh_tree:

                # updates the parent mesh nodes
                mesh_tree[current_path] = {
                    "mesh_id": mesh_id if depth == len(path) - 1 else None,
                    "name": name if depth == len(path) - 1 else None,
                    "parents": [parent_path] if parent_path else [],
                    "children": []
                }

            # updates the current mesh node
            if depth == len(path) - 1:
                mesh_tree[current_path]["mesh_id"] = mesh_id
                mesh_tree[current_path]["name"] = name
                # add new parent if multiple parents
                if parent_path not in mesh_tree[current_path]['parents']:
                    mesh_tree[current_path]['parents'].append(parent_path)


            # updates the child mesh nodes
            if parent_path and current_path not in mesh_tree[parent_path]["children"]:
                mesh_tree[parent_path]["children"].append(current_path)

    mesh_tree = {}
    mesh_name2id = {}
    scope_notes_des = {}

    for xml_file in mesh_files:

        tree = ET.parse(os.path.join(in_path, xml_file))
        root = tree.getroot()
        
        if 'qual' in xml_file or 'desc' in xml_file:
            tag_name = 'Descriptor' if 'desc' in xml_file else 'Qualifier'
    
            for record in tqdm(root.findall(f'{tag_name}Record')):

                mesh_id = record.find(f'{tag_name}UI').text
                name = record.find(f'{tag_name}Name/String').text
                mesh_name2id.setdefault(name, []).append(mesh_id)
                

                if mesh_id not in scope_notes_des:
                    for concept in record.findall('ConceptList/Concept'):
                        if concept.find('ConceptName/String').text == name and concept.find('ScopeNote') is not None:
                            scope_note = concept.find('ScopeNote').text
                            scope_notes_des[mesh_id] = scope_note.strip("\n\t ")
                            break


                for tree_num in record.findall('TreeNumberList/TreeNumber'):
                    path = tree_num.text.split('.')
                    insert_into_tree(mesh_tree, path, mesh_id, name)

        elif 'supp' in xml_file:
            tag_name = 'SupplementalRecord'
    
            for record in tqdm(root.findall(f'{tag_name}')):
                mesh_id = record.find(f'{tag_name}UI').text
                name = record.find(f'{tag_name}Name/String').text
                mesh_name2id.setdefault(name, []).append(mesh_id)

        else:
            tag_name = 'PharmacologicalAction'

            for pa_action in tqdm(root.findall(f'{tag_name}/{tag_name}SubstanceList')):
                for substance in pa_action.findall('Substance'):
                    mesh_id = substance.find(f'RecordUI').text
                    name = substance.find(f'RecordName/String').text
                    mesh_name2id.setdefault(name, []).append(mesh_id)


    final_mesh_tree = {}
    for treenumber, mesh_node in mesh_tree.items():
        # Current node
        cur_mesh_id = mesh_node['mesh_id']
        if cur_mesh_id not in final_mesh_tree:
            final_mesh_tree[cur_mesh_id] = {
                'name': mesh_node['name'],
                'parents': [],
                'children': [],
                'description': scope_notes_des[cur_mesh_id] if cur_mesh_id in scope_notes_des else "There is no description available."
            }
        # parrent nodes
        parents = []
        for parent in mesh_node['parents']:
            if parent: parents.append(mesh_tree[parent]['mesh_id'])
        final_mesh_tree[cur_mesh_id]['parents'].extend(parents)

        # children nodes
        children = []
        for child in mesh_node['children']:
                children.append(mesh_tree[child]['mesh_id'])
        final_mesh_tree[cur_mesh_id]['children'].extend(children)

    mesh_tree_file = os.path.join(out_path, 'mesh_tree.json')
    mesh_name2id_file = os.path.join(out_path, 'mesh_name2id.json')
    print("Saving mesh tree to:", mesh_tree_file)
    with open(mesh_tree_file, 'w') as mt_file:
        print(json.dumps(final_mesh_tree, indent=4), file=mt_file)
    print("Saving mesh mapping to:", mesh_name2id_file)
    json.dump(mesh_name2id, open(mesh_name2id_file, 'w'))


def get_pubmed_info(in_path, out_path):

    keys = ['PMID', 'Date', 'Title', 'Abstract']
    dict_pmid2info = {key: [] for key in keys}


    for i in tqdm(range(1, 1275), desc="Reading Progress"):

        pubmed_file = os.path.join(in_path, f"pubmed25n{i:04d}.xml")
        tree = ET.parse(pubmed_file)
        root = tree.getroot()

        lst = root.findall('PubmedArticle')

        for pubidx, pub in enumerate(lst):

            try:
                medline = pub.find('MedlineCitation')
                pmid = medline.find('PMID').text

            except:
                continue

            # get date information
            try:
                
                history = pub.find('PubmedData').find('History')
                date = history.find("PubMedPubDate[@PubStatus='pubmed']")
                year = date.find('Year').text
                month = date.find('Month').text.zfill(2)
                day = date.find('Day').text.zfill(2)
                date_str = f"{year}-{month}-{day}"

            except:
                continue

            # get title
            try:
                article = medline.find('Article')
                title = article.find('ArticleTitle').text
            except:
                title = ''

            # get abstract
            try:
                article = medline.find('Article')
                abstract = article.find('Abstract').find('AbstractText').text
            except:
                abstract = ''

            # write to dictionary
            dict_pmid2info['PMID'].append(pmid)
            dict_pmid2info['Date'].append(date_str)
            dict_pmid2info['Title'].append(title)
            dict_pmid2info['Abstract'].append(abstract)


    all_pmid2info = pd.DataFrame(dict_pmid2info)
    all_pmid2info = all_pmid2info.sort_values(by=['PMID', 'Date'])
    all_pmid2info = all_pmid2info.drop_duplicates(subset='PMID', keep='first')
    print('saving all pmid2info...')
    out_file = os.path.join(out_path, 'pubmed_articles.csv')
    all_pmid2info.to_csv(out_file, sep='\t', index=False)
    print('Finished saving...', end=' ')
    print('Number of pmids:', len(all_pmid2info))


def get_species_info_dmp(file_path, out_path):
    """Parse names.dmp to get taxonomic IDs and scientific names."""
    tax_id_to_name = {}

    file_name = os.path.join(file_path, "names.dmp")
    with open(file_name, 'r') as file:
        for line in file:
            # Split by tab | tab delimiters
            parts = line.split("|")
            tax_id = parts[0].strip()
            name = parts[1].strip()
            name_class = parts[3].strip()

            # Only consider scientific names for the mapping
            if name_class == "scientific name":
                tax_id_to_name[tax_id] = [name]

    #print(tax_id_to_name)

    print("writing to", os.path.join(out_path, "species_taxonomy.json"))
    taxonomy_mapping = json.dumps(tax_id_to_name)
    with open(os.path.join(out_path, "species_taxonomy.json"), 'w') as file:
        print(taxonomy_mapping, file=file)


def get_gene_info(file_path, out_path):

    file_path = os.path.join(file_path, "gene_info")
    print("reading from", file_path)
    columns_to_extract = ['GeneID', 'Symbol', 'description']
    gene_info_df = pd.read_csv(file_path, sep='\t', usecols=columns_to_extract, dtype=str)

    print("Finished reading", file_path)

    gene_info_df.dropna(subset=['GeneID', 'Symbol'], inplace=True)

    gene_mappings = gene_info_df.set_index('GeneID')[['Symbol', 'description']].to_dict(orient='index')
    gene_name2id = gene_info_df[['Symbol', 'GeneID']]
    gene_name2id = gene_name2id[gene_name2id['Symbol'] != 'NEWENTRY']
    gene_name2id.drop_duplicates(inplace=True)
    gene_name2id = gene_name2id.set_index('Symbol')['GeneID'].to_dict()
    print("writing...")

    json.dump(gene_name2id, open(os.path.join(out_path, "gene_entity_name2id.json"), 'w'))
    json.dump(gene_mappings, open(os.path.join(out_path, "gene_entity_mapping.json"), 'w'))


if __name__ == "__main__":
    args = getargs()

    choice = args.info_type

    if choice in ['all', 'mesh_tree']:
        mesh_dir = os.path.join(args.in_basepath, 'mesh')
        get_mesh_info(mesh_dir, args.out_path)
    if choice in ['all', 'pubmed']:
        pubmed_dir = os.path.join(args.in_basepath, 'PubMed')
        get_pubmed_info(pubmed_dir, args.out_path)
    if choice in ['all', 'gene']:
        get_gene_info(os.path.join(args.in_basepath), args.out_path)
    if choice in ['all', 'species']:
        get_species_info_dmp(os.path.join(args.in_basepath), args.out_path)
