import pandas as pd
import json
import os

def csv_to_json_per_row(csv_file: str, output_dir: str):
    """
    Converts each row of a CSV file into a separate JSON file with renamed fields and nested objects.

    :param csv_file: Path to the input CSV file.
    :param output_dir: Directory where the JSON files will be saved.
    """
    # Read the CSV file
    df = pd.read_csv(csv_file)

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Mapping CSV columns to JSON fields
    column_mapping = {
        "PMID": "PMID",
        "Entity_Name1": "Entity_Name1",
        "Entity_Name2": "Entity_Name2",
        "Relation": "gt_answer"
    }

    # Iterate through each row and convert to JSON
    for index, row in df.iterrows():
        json_data = {}

        # Map and rename the selected columns
        for csv_col, json_field in column_mapping.items():
            json_data[json_field] = row[csv_col]

        # Create the nested 'location' object
        json_data["answer"] = {
            "Relation": row["relation_pred"],
            "Hypothesis Description": row["hypothesis_description_pred"]
        }

        # Define the output JSON file name based on the user_id
        output_file = os.path.join(output_dir, f"{index}.json")

        # Write JSON to file
        with open(output_file, "w") as f:
            json.dump(json_data, f, indent=4)

        print(f"✅ Saved: {output_file}")

csv_to_json_per_row("baselines/results/result_chain_of_thought_gpt.csv", "baselines/results/result_chain_of_thought_gpt_json")
csv_to_json_per_row("baselines/results/result_triplet_RAG_gpt.csv", "baselines/results/result_triplet_gpt_RAG")
csv_to_json_per_row("baselines/results/result_triplet_RAG_neighbors_only_gpt.csv", "baselines/results/result_triplet_neighbor_only_gpt_RAG")
csv_to_json_per_row("baselines/results/result_article_RAG_gpt.csv", "baselines/results/result_article_gpt_RAG")
