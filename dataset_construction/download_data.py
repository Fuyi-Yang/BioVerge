import os
import sys
import argparse
import xml.etree.ElementTree as ET
import bz2
import pandas as pd
from tqdm import tqdm
import tarfile
import urllib.request

download_choice = ['cellline2pubtator3.gz', 'chemical2pubtator3.gz', 'disease2pubtator3.gz',
                   'gene2pubtator3.gz','mutation2pubtator3.gz','species2pubtator3.gz']

mesh_files = ['desc2024.xml', 'pa2024.xml', 'qual2024.xml', 'supp2024.xml']

def download_mesh(dir, filename):
    mesh_link = "https://nlmpubs.nlm.nih.gov/projects/mesh/2024/xmlmesh/"

    print(f" downloading file: {filename}")
    os.system("wget -P " + dir + f" {mesh_link}/{filename}")

def download_pubtator(dir, filename):
    print("downloading pubtator")
    pubtator_api = "https://ftp.ncbi.nlm.nih.gov/pub/lu/PubTator3"

    print(f"downloading file: {filename}")
    os.system("wget -P " + dir + f" {pubtator_api}/{filename}")
    print("finished downloading...\nUnzipping file...")
    os.system(f"gunzip -df {dir}/{filename}")
    # for gz in *.gz; do gunzip $gz; done
    print("finished unzipping...\n")

def download_variant(dir):
    dbsnp_api = "https://ftp.ncbi.nih.gov/snp/latest_release/JSON"
    
    json_files = [f"refsnp-chr{chr_num}.json.bz2" for chr_num in range(1, 23)] + ["refsnp-chrX.json.bz2", "refsnp-chrY.json.bz2", "refsnp-chrMT.json.bz2"]
    for variant_file in json_files:
        os.system(f"wget -P {dir} {dbsnp_api}/{variant_file}")

def download_gene(dir):
    gene_link = "https://ftp.ncbi.nih.gov/gene/DATA"
    filename = "gene_info.gz"

    print(f"downloading file:", filename)
    os.system("wget -P " + dir + f" {gene_link}/{filename}")
    print("finished downloading...\nUnzipping file...")
    os.system(f"gunzip -df {dir}/{filename}")
    print("finished unzipping...\n")


def download_species(dir):
    species_link = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz"

    os.makedirs(dir, exist_ok=True)

    archive_path = os.path.join(dir, "taxdump.tar.gz")
    target_file = "names.dmp"
    output_path = os.path.join(dir, target_file)

    # Download the archive
    print("Downloading taxdump...")
    urllib.request.urlretrieve(species_link, archive_path)
    print("Download complete.")

    # Extract only names.dmp into dir
    print(f"Extracting {target_file}...")
    with tarfile.open(archive_path, "r:gz") as tar:
        member = tar.getmember(target_file)
        member.name = os.path.basename(member.name)  # avoid nested paths
        tar.extract(member, path=dir)
    print(f"Saved {target_file} to {dir}")

    # Remove the archive (optional, to keep dir clean)
    os.remove(archive_path)
    print("Removed archive.")


def download_pubmed(dir):
    base_link = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"
    update_link = "https://ftp.ncbi.nlm.nih.gov/pubmed/updatefiles/"


    for idx, i in tqdm(enumerate(range(1, 1275))):
        four_digit_str = "0" * (4-len(str(i))) + str(i)
        link = f"{base_link}pubmed25n{four_digit_str}.xml.gz"
        os.system("wget -P " + dir + ' ' + link)


    os.system(f"gunzip -df {dir}/*.gz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", '-f', type=str, default='all', choices=['all', 'relation', 'entities', 'pubmed', 'mesh', 'variant', 'gene', 'species'], help="The file(s) to download")
    parser.add_argument('--download-path', type=str, default='../data', help="The directory to download the file(s) to")

    args = parser.parse_args()
    args.download_path = os.path.abspath(args.download_path)

    if not os.path.exists(args.download_path):
        print("creating directory...")
        os.makedirs(args.download_path, exist_ok=True)
        print("finished creating directory...\n")

    if args.files in ['relation', 'all']:
        download_pubtator(args.download_path, "relation2pubtator3.gz")

    if args.files in ['entities', 'all']:
        for file in download_choice:
            download_pubtator(args.download_path, file)

    if args.files in ['mesh', 'all']:
        download_folder = os.path.join(args.download_path, "mesh")
        os.makedirs(download_folder, exist_ok=True)

        for file in mesh_files:
            download_mesh(download_folder, file)

    if args.files in ['gene', 'all']:
        download_gene(args.download_path)

    if args.files in ['species', 'all']:
        download_species(args.download_path)

    if args.files in ['pubmed', 'all']:
        download_folder = os.path.join(args.download_path, "PubMed")
        os.makedirs(download_folder, exist_ok=True)

        download_pubmed(download_folder)
#        download_pubmed('/local2/fyyang/PubMed/')

    if args.files in ['variant', 'all']:
        pass
        #download_variant('../data/variant/')

if __name__ == "__main__":
    main()
