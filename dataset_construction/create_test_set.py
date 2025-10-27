import os
import json
import argparse
import pandas as pd
import requests
from io import BytesIO, StringIO
from Bio import Entrez
#import openpyxl 
import xlrd
import re
import time
import difflib

#diseases = ['cvds', 'diabetes']
diseases = ['diabetes']
cutoff_date = '2024-01-01'


def getargs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_file', '-i', type=str, default="../data/relation_id2name.csv")
    parser.add_argument('--out_path', '-o', type=str, default="../data")
    parser.add_argument('--if_file', '-f', type=str, default="../data/journal_impact_factor.csv",
                        help="CSV with columns [Journal,ImpactFactor]")
    parser.add_argument('--email', '-e', type=str, required=True,
                        help="Your email for NCBI Entrez API")

    args = parser.parse_args()
    args.in_file = os.path.abspath(args.in_file)
    args.out_path = os.path.abspath(args.out_path)
    return args


def normalize_journal(name: str) -> str:
    """
    Simplest normalization: drop any parenthetical text and lowercase.
    """
    # 1) drop "(...)" and any leading whitespace before it
    name = re.sub(r"\s*\(.*?\)", "", name)
    # 2) strip and lowercase
    return name.strip().lower()


def filter_entities():
    mesh_tree = json.load(open('./../data/mesh_tree.json', 'r'))

    result = []
    glucose_metabolism_disorder_mesh = 'D044882'
    stack = [glucose_metabolism_disorder_mesh]
    while stack:
        cur_node = stack.pop()
        result.append(cur_node)
        for child in mesh_tree[cur_node]['children']:
            stack.append(child)
    return result
    


def extract_statistics(test_set, output_file_path, balanced=False):
    test_set = test_set.copy()

    # NOTE: Relation distribution
    test_relation_counts = test_set['Relation'].value_counts()
    test_relation_percent = (test_set['Relation'].value_counts(normalize=True) * 100).round(2)
    test_relation_dist = pd.DataFrame({'Count': test_relation_counts, 'Percentage(%)': test_relation_percent})

    # NOTE: Triplet Frequency
    test_triplet_counts = test_set['Triplet_Count'].value_counts()
    test_triplet_percent = (test_set['Triplet_Count'].value_counts(normalize=True) * 100).round(2)
    test_triplet_dist = pd.DataFrame({'Count': test_triplet_counts, 'Percentage(%)': test_triplet_percent})

    # NOTE: get entity types
    test_entity_1 = test_set['Entity1'].str.split('|').str[0]
    test_entity_2 = test_set['Entity2'].str.split('|').str[0]

    # NOTE: Triplet Combination
    test_set['Triplet_Type'] = test_entity_1 + "&&" + test_set['Relation'] + "&&" + test_entity_2
    test_triplet_type_counts = test_set['Triplet_Type'].value_counts()
    test_triplet_type_percent = (test_set['Triplet_Type'].value_counts(normalize=True) * 100).round(2)
    test_triplet_type_dist = pd.DataFrame({'Count': test_triplet_type_counts, 'Percentage(%)': test_triplet_type_percent})
    test_set.drop(['Triplet_Type'], axis=1, inplace=True)

    # NOTE: All entity Distribution
    test_entity = pd.concat([test_entity_1, test_entity_2])
    test_entity_counts = test_entity.value_counts()
    test_entity_percent = (test_entity.value_counts(normalize=True) * 100).round(2)
    test_entity_dist = pd.DataFrame({'Count': test_entity_counts, 'Percentage(%)': test_entity_percent})

    # NOTE: Disease Distribution
    test_disease_1 = test_set[test_set["Entity1"].str.contains("Disease", case=False, na=False)]['Entity1']
    test_disease_2 = test_set[test_set["Entity2"].str.contains("Disease", case=False, na=False)]['Entity2']
    test_disease = pd.concat([test_disease_1, test_disease_2])
    test_disease_counts = test_disease.value_counts()
    test_disease_percent = (test_disease.value_counts(normalize=True) * 100).round(2)
    test_disease_dist = pd.DataFrame({'Count': test_disease_counts, 'Percentage(%)': test_disease_percent})

    # NOTE: Date Distribution
    if balanced:
        test_dates_counts = test_set['Date'].value_counts()
        test_dates_percent = (test_set['Date'].value_counts(normalize=True) * 100).round(2)
        test_dates_dist = pd.DataFrame({'Count': test_dates_counts, 'Percentage(%)': test_dates_percent})

    with open(output_file_path, 'w') as stat_file:
        print("length of test set:", len(test_set), file=stat_file)
        stat_file.write("\nrelation distribution:\n\n")
        print(test_relation_dist, file=stat_file)
        stat_file.write("\ntriplet frequency distribution:\n\n")
        print(test_triplet_dist, file=stat_file)
        stat_file.write("\ntriplet type frequency distribution:\n\n")
        print(test_triplet_type_dist, file=stat_file)
        stat_file.write("\nentity distribution:\n\n")
        print(test_entity_dist, file=stat_file)
        stat_file.write("\ndiabetes disease distribution:\n\n")
        print(test_disease_dist, file=stat_file)
        if balanced:
            stat_file.write(f"\ndisease position count: \nsubject: {len(test_disease_1)}, object: {len(test_disease_2)}\n")
            stat_file.write("\nrelation date distribution:\n\n")
            print(test_dates_dist, file=stat_file)


def topk_test_set(in_file, out_path):

    print("reading from:", in_file)
    test_set = pd.read_csv(in_file, sep='\t')
    topk = 50

    top_journals = (
        test_set
        .groupby('Journal', as_index=False)['ImpactFactor']
        .max()
        .nlargest(topk, 'ImpactFactor')
        ['Journal']
        .tolist()
    )

    topk_df = test_set[test_set['Journal'].isin(top_journals)]

    print("topk test set length:", len(topk_df))

    stat_file = os.path.join(out_path, "topk_test_set_stat.txt")
    out_file = os.path.join(out_path, "topk_test_set.csv")

    extract_statistics(topk_df, stat_file, balanced=True)
    print(f"writing balanced test set to:", out_file, '\n')
    topk_df.to_csv(out_file, sep='\t', index=False)



def balance_test_set(in_file, out_path, if_file):
    print("reading from:", in_file)
    test_set = pd.read_csv(in_file, sep='\t', dtype=str)
    balanced_test_set = pd.DataFrame(columns=test_set.columns)
    relation_count = {}
    disease_type = {}
    

    # NOTE: By disease, then relation (will take care of entity type)
    test_set['Disease'] = test_set.apply(lambda row: row['Entity1'] if "Disease" in row['Entity1'] else row['Entity2'], axis=1)
    test_set['Other'] = test_set.apply(lambda row: row['Entity1'] if "Disease" not in row['Entity1'] else row['Entity2'], axis=1)
    disease_groups = test_set.groupby('Disease')

    for (key, disease_group) in disease_groups:
        if len(disease_group) <= 10:
            for idx, row in balanced_test_set.iterrows():
                relation, disease = row['Relation'], row['Disease']
#                if disease_type.get(disease, 0) < 4 and relation_count.get(relation, 0) <= 20:
                balanced_test_set = pd.concat([balanced_test_set, pd.DataFrame([row])], ignore_index=True)
                disease_type[disease] = disease_type.get(disease, 0) + 1
                relation_count[relation] = relation_count.get(relation, 0) + 1

    for (key, disease_group) in disease_groups:
        if len(disease_group) > 10:
            relation_groups = disease_group.groupby('Relation')
            
            for (key2, relation_group) in relation_groups:

                for idx, row in relation_group.iterrows():
                    relation, disease = row['Relation'], row['Disease']
                    if disease_type.get(disease, 0) < 15 and relation_count.get(relation, 0) < 35:
                        balanced_test_set = pd.concat([balanced_test_set, pd.DataFrame([row])], ignore_index=True)
                        disease_type[disease] = disease_type.get(disease, 0) + 1
                        relation_count[relation] = relation_count.get(relation, 0) + 1
                        if relation != 'prevent': break
                    else: break

    for (relation, count) in relation_count.items():
        cur = count
        for idx, row in test_set.iterrows():
            if cur >= 35: break
            if relation == row['Relation'] and row['Triplet'] not in balanced_test_set['Triplet'].values:
                balanced_test_set = pd.concat([balanced_test_set, pd.DataFrame([row])], ignore_index=True)
                cur += 1

    balanced_test_set.drop(["Disease", "Other"], axis=1, inplace=True)
    balanced_test_set.sort_values(by='Relation', inplace=True)
    print("balanced test set length:", len(balanced_test_set))

    stat_file = os.path.join(out_path, "balanced_test_set_stat.txt")
    out_file = os.path.join(out_path, "balanced_test_set.csv")

    extract_statistics(balanced_test_set, stat_file, balanced=True)
    print(f"writing balanced test set to:", out_file, '\n')
    balanced_test_set.to_csv(out_file, sep='\t', index=False)



def create_test_set(in_file, out_path, if_file):

    filter_duplicate_triplets = True
    discard_associate_relations = True

    print("reading from:", in_file)
    all_relations = pd.read_csv(in_file, sep='\t', dtype=str)
    print("reading from: pubmed_articles.csv")
    all_articles = pd.read_csv('./../data/pubmed_articles.csv', sep='\t', dtype=str)
    print("finished reading... Processing input file\n")

    triplet_dates = all_relations.groupby('Triplet')['Date'].apply(list).reset_index(name='Date')
    all_test_set = all_relations[all_relations['Date'] >= cutoff_date]
    all_test_set = all_test_set[(all_test_set['Entity_Name1'] != '-') & (all_test_set['Entity_Name2'] != '-')]

    if filter_duplicate_triplets:
        triplet_dates = triplet_dates.explode('Date')
        triplets_to_exclude = triplet_dates[triplet_dates['Date'] < cutoff_date]['Triplet'].unique()
        all_test_set = all_test_set[~all_test_set['Triplet'].isin(triplets_to_exclude)]

    if discard_associate_relations:
        all_test_set = all_test_set[all_test_set['Relation'] != 'associate']


    for disease in diseases:

        all_triplet_pmids = pd.read_csv('./../data/pmid_list.csv', sep='\t', dtype=str)

        filtered_entities = filter_entities()

        all_test_set = all_test_set[all_test_set['Entity1'].str.contains('MESH') | all_test_set['Entity2'].str.contains('MESH')]
        all_mesh_triplets = all_test_set.copy()
        all_mesh_triplets.loc[:, 'Entity1_mesh_id'] = all_mesh_triplets['Entity1'].str.extract(r'MESH:\s*(\S+)', expand=False)
        all_mesh_triplets.loc[:, 'Entity2_mesh_id'] = all_mesh_triplets['Entity2'].str.extract(r'MESH:\s*(\S+)', expand=False)

        test_set = all_mesh_triplets[all_mesh_triplets['Entity1_mesh_id'].isin(filtered_entities) | all_mesh_triplets['Entity2_mesh_id'].isin(filtered_entities)]
        

        # NOTE: Drop all triplets without a ground truth abstract
        # unncessary, but can check if hypothesis even aligns with the abstract in the first place
        filtered_pmids = all_articles[(all_articles['Abstract'].notna()) | (all_articles['Abstract'] != 'nan')]['PMID']
        test_set = test_set[test_set['PMID'].isin(filtered_pmids)]

        test_set = test_set.copy()

        pmid_list_count = all_triplet_pmids.set_index('Triplet')['PMID_List_Count']
        test_set['Triplet_Count'] = test_set['Triplet'].map(pmid_list_count)

#        test_set = test_set.sort_values(by=['Triplet_Count', 'Triplet', 'Date'], ascending=[False, True, True])
#        test_set = test_set.drop_duplicates(subset='Triplet', keep='first')
#        test_set.drop(["Entity1_mesh_id", "Entity2_mesh_id"], axis=1, inplace=True)

        # NOTE:--- load journal→IF mapping ---

        if os.path.exists(if_file):
            if_df = pd.read_csv(if_file, sep='\t')
        else:
            print("No IF file found; downloading SciMago SJR data…")
            url = "https://www.scimagojr.com/journalrank.php?out=xls"
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/115.0.0.0 Safari/537.36"
                )
            }
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            raw = resp.content

            # 1) Try semicolon-delimited CSV first
            try:
                text = raw.decode("utf-8")
                csv_df = pd.read_csv(StringIO(text), sep=";")
                # ensure it has the columns we need
                if {"Title", "SJR"}.issubset(csv_df.columns):
                    if_df = csv_df[["Title", "SJR"]].rename(
                        columns={"Title": "Journal", "SJR": "ImpactFactor"}
                    )
                else:
                    raise ValueError("Missing Title/SJR in CSV")
            except Exception:
                # 2) Fallback to real Excel, inspect magic bytes
                sig = raw[:2]
                bio = BytesIO(raw)
                if sig == b"PK":
                    # XLSX
                    excel_df = pd.read_excel(bio, engine="openpyxl")
                else:
                    # legacy XLS
                    excel_df = pd.read_excel(bio, engine="xlrd")
                if_df = excel_df[["Title", "SJR"]].rename(
                    columns={"Title": "Journal", "SJR": "ImpactFactor"}
                )

            # 3) Cache a clean CSV for next run, ensuring proper dtypes
            #    - Journal → str
            #    - ImpactFactor → int (non-numeric → 0, rounded)
            if_df['Journal'] = if_df['Journal'].astype(str)
            nums = pd.to_numeric(
                if_df['ImpactFactor'].astype(str).str.replace(',', '', regex=False),
                errors='coerce'
            )

            # fill NaNs with 0 and convert to int
            if_df['ImpactFactor'] = nums.fillna(0).astype(int)
            if_df.to_csv(if_file, sep='\t', index=False)

            print(f"Stored Cached SJR CSV to {if_file!r}")



# ——— 1) Load IF lookup table ———
        journal_if_map = {
            normalize_journal(r["Journal"]): float(r["ImpactFactor"])
            for _, r in if_df.dropna(subset=["ImpactFactor"]).iterrows()
        }
        possible_keys = list(journal_if_map.keys())


# ——— Batch fetch PMIDs → journal_key → IF ———
        def chunks(lst, n=200):
            for i in range(0, len(lst), n):
                yield lst[i : i + n]

        unique_pmids = test_set["PMID"].astype(str).unique()
        pmid_to_if          = {}
        pmid_to_journal_key = {}

        for batch in chunks(unique_pmids, 200):
            handle  = Entrez.esummary(db="pubmed", id=",".join(batch))
            records = Entrez.read(handle)
            for rec in records:
                pmid = rec["Id"]
                journal = rec.get("FullJournalName", "") or rec.get("Source", "")
                jk = normalize_journal(journal)
                pmid_to_if[pmid]              = journal_if_map.get(jk, 0.0)
                pmid_to_journal_key[pmid]     = jk
            time.sleep(0.4)

        test_set["ImpactFactor"] = test_set["PMID"].map(pmid_to_if).fillna(0.0)
        test_set["Journal"] = test_set["PMID"].map(pmid_to_journal_key).fillna("-")


# ——— 2) Zero‐IF handling: substring → fuzzy longest → drop if none ———
        zero_mask   = test_set["ImpactFactor"] == 0.0
        zero_indices = []

        for idx in test_set[zero_mask].index:
            pmid = str(test_set.at[idx, "PMID"])
            jk   = pmid_to_journal_key.get(pmid, "")

            # 2a) substring matches
            substr_matches = [
                k for k in possible_keys
                if jk and (jk in k or k in jk)
            ]
            if substr_matches:
                best = max(substr_matches, key=len)
                test_set.at[idx, "ImpactFactor"] = journal_if_map[best]
                test_set.at[idx, "Journal"] = best
                continue

            # 2b) fuzzy matches
            fuzzy = difflib.get_close_matches(jk, possible_keys, n=2, cutoff=0.8)
            if fuzzy:
                best = max(fuzzy, key=len)
                test_set.at[idx, "ImpactFactor"] = journal_if_map[best]
                test_set.at[idx, "Journal"] = best
            else:
                zero_indices.append(idx)

# optionally write failures
        if zero_indices:
            test_set.loc[zero_indices].to_csv(
                "../data/if_zero.csv", sep="\t", index=False
            )

# drop any still-zero
        test_set = test_set[test_set['ImpactFactor'] != 0.0]

        # 3) initial sort: ImpactFactor, Triplet_Count, Triplet, Date)
        test_set = test_set.sort_values(
            by=['ImpactFactor','Triplet_Count', 'Triplet', 'Date'],
            ascending=[False, False, True, True]
        )
    
        # 4) now dedupe exactly as before: keep first row per Triplet
        test_set = test_set.drop_duplicates(subset='Triplet', keep='first').reset_index(drop=True)
    
        # 5) (optional) final global sort if you want strongest‐IF examples on top
        test_set = test_set.sort_values(by='ImpactFactor', ascending=False)
        test_set.drop(["Entity1_mesh_id", "Entity2_mesh_id"], axis=1, inplace=True)



        # NOTE: discard all (s,r,o) if (o,r,s) exists in history
        all_past_triplets = all_relations[all_relations['Date'] < '2024-01-01']
        all_past_triplets = set(zip(all_past_triplets['Entity1'], all_past_triplets['Entity2'], all_past_triplets['Relation']))
        new_test_set = pd.DataFrame()

        for ind, row in test_set.iterrows():
            entity1, entity2, relation = row['Entity1'], row['Entity2'], row['Relation']
            reverse_triplet = (entity2, entity1, relation)
            if reverse_triplet not in all_past_triplets:
                new_test_set = pd.concat([new_test_set, pd.DataFrame([row])], ignore_index=True)

        # NOTE: Drop all triplets with multiple ground truth relations
        new_test_set['Subject-Object'] = new_test_set['Entity1'] + "&&" + new_test_set['Entity2']
        
        relation_dict = {query['Subject-Object']: query for idx, query in new_test_set.iterrows()}
        relation_list = new_test_set.groupby('Subject-Object')['Relation'].apply(list).reset_index(name='Relation_List')
        relation_dict = relation_list.set_index('Subject-Object')['Relation_List'].to_dict()
        new_test_set['Relation_List'] = new_test_set['Subject-Object'].map(relation_dict)

        new_test_set = new_test_set[new_test_set["Relation_List"].apply(lambda x: len(x) == 1)]
        new_test_set.drop(["Subject-Object", "Relation_List"], axis=1, inplace=True)


        test_set = new_test_set.copy()


        print("finished processing...\n")
        out_file = os.path.join(out_path, f'{disease}_test_set.csv')
        stat_file = os.path.join(out_path, f'{disease}_test_set_stat.txt')
        extract_statistics(new_test_set, stat_file)
        print(f"writing {disease} test set to:", out_file, '\n')
        test_set.to_csv(out_file, sep='\t', index=False)

if __name__ == "__main__":
    args = getargs()
    create_test_set(args.in_file, args.out_path, args.if_file)
    diabetes_test_set = "./../data/diabetes_test_set.csv"

    topk_test_set(diabetes_test_set, args.out_path)
