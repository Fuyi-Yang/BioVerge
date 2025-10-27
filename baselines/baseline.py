import pandas as pd
from abc import ABC, abstractmethod
from typing import Any
from baselines.openai_client import call_chatgpt, call_mistral, call_llama
from pathlib import Path
import json
import re
import os
from datetime import datetime
from baselines.helper.API_interface import fetch_triplet, fetch_article_list, filter_triplets_with_entity_path


class Baseline(ABC):
    """Abstract class for different hypothesis generation baselines."""

    def __init__(self, name: str, test_set_df: pd.DataFrame, sys_prompt: Any, query_prompt: Any, model_name: str = "gpt-4o-mini"):
        """
        Initialize the baseline with system and query prompts.
        
        :param sys_prompt: The system prompt template (LangChain PromptTemplate)
        :param query_prompt: The query prompt template (LangChain PromptTemplate)
        """
        self.name = name
        self.sys_prompt = sys_prompt
        self.query_prompt = query_prompt
        self.test_set_df = test_set_df
        self.model_name = model_name
        self.results = None
        self.final_df = None    # DataFrame with results
        self.logstring = ""


    @abstractmethod
    def generate_prompt(self, row: pd.Series) -> tuple[str, str]:
        """
        Generate a prompt based on a single row of test_set_df.
        Must be implemented by subclasses.

        :param row: A Pandas Series representing a row in the test DataFrame.
        :return: A formatted prompt string.
        """
        pass

    def query_model(self) -> list[str]:
        """
        Iterates through each row in test_set_df and calls OpenAI API.

        :return: List of string representing all responses from the API.
        """
        results = []


        for i, row in self.test_set_df.iterrows():
            formatted_sys, formatted_query = self.generate_prompt(row)

            # Add to the beginning of logstring

            if self.model_name == "gpt-4o-mini":
                response_json_str = call_chatgpt(formatted_sys, formatted_query)
            elif self.model_name == "mistral":
                response_json_str = call_mistral(formatted_sys, formatted_query)
            elif self.model_name == "llama":
                response_json_str = call_llama(formatted_sys, formatted_query)
            else:
                raise ValueError("Invalid model name")
            results.append(response_json_str)

            self.logstring += f"Prompt {i}: {datetime.now()}\n\nSYSTEM PROMPT:\n {formatted_sys}\n\nQUERY PROMPT:\n{formatted_query}\n\nRESPONSE:\n{response_json_str}\n\n\n\n"

            
        self.results = results

        return results

    def construct_results_df(self) -> pd.DataFrame:
        """
        Constructs a DataFrame from the results of the baseline.

        :return: DataFrame with generated responses.
        """

        pass

    def save_results_as_csv(self) -> None:
        """
        Saves the results DataFrame to a CSV file.

        :return: None
        """
        PATH_PREFIX = Path(__file__).resolve().parent
        os.makedirs(f"{PATH_PREFIX}/results", exist_ok=True)
        self.final_df.to_csv(f"{PATH_PREFIX}/results/result_{self.name}.csv", index=False)
        with open(f"{PATH_PREFIX}/results/log_{self.name}.txt", "w") as log:
            log.write(self.logstring)
        


class CoTBaseline(Baseline):
    """Baseline implementation for chain-of-though baseline hypothesis generation."""

    def generate_prompt(self, row: pd.Series) -> tuple[str, str]:
        """
        Generates a query prompt based on the row data.

        :param row: A Pandas Series representing a row in the test DataFrame.
        :return: A formatted prompt string.
        """
        return self.sys_prompt.template, self.query_prompt.format(
            entity1_name=row["Entity_Name1"],
            entity1_type=row["Entity1"],
            entity2_name=row["Entity_Name2"],
            entity2_type=row["Entity2"],
            scratchpad=row.get("scratchpad", "")  # Defaults to empty string if missing
        )

    def construct_results_df(self) -> pd.DataFrame:
        results_df_list = []
        for i in range(len(self.results)):

            try:
                # Parse the response JSON

                json_string = self.results[i]

                # Check for JSON within markdown code block (```json ... ```)
                match = re.search(r"```json\s*(.*?)\s*```", json_string, flags=re.DOTALL)

                if match:
                    # Extract JSON inside the code block
                    cleaned_json = match.group(1)
                else:
                    # If no code block, assume the entire string is raw JSON
                    cleaned_json = json_string.strip()

                response_dict = json.loads(cleaned_json)

                # Extract fields
                relation_pred = response_dict.get("Relation", "N/A")  # Default to "N/A" if missing
                hypothesis_description_pred = response_dict.get("Hypothesis Description", "N/A")

            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON for row {i}, entry: {self.results[i]}")
                relation_pred, hypothesis_description_pred = "Error", "Error"

            # Store results in a dictionary
            results_df_list.append({
                "relation_pred": relation_pred,
                "hypothesis_description_pred": hypothesis_description_pred
            })

        # Convert results list to DataFrame
        results_df = pd.DataFrame(results_df_list)

        # Set index to match original DataFrame for easy concat
        results_df.index = self.test_set_df.index

        # Concat results with the original DataFrame (preserving all original columns)
        self.final_df = pd.concat([self.test_set_df, results_df], axis=1)
        return self.final_df



class TripletRAGBaseline(Baseline):
    """Baseline implementation for triplet RAG hypothesis generation."""

    def __init__(self, name: str, test_set_df: pd.DataFrame, sys_prompt: Any, query_prompt: Any, model_name: str = "gpt-4o-mini", neighbors_only: bool = False):
        super().__init__(name, test_set_df, sys_prompt, query_prompt, model_name)
        self.neighbors_only = neighbors_only
        self.cache: dict[str, str] = {} # Caches each search result to returned triplets in string format

    def fetch_triplet_stringify(self, e_name: str, e_type: str, stringify: bool = True) -> str | list[object]:
        """
        Fetches the triplets for a given entity and returns them as a string.

        # NOTE: The return type should be list[Triplet], but I want to avoid an import to speed up the code
        """
        if (e_name, e_type) in self.cache:
            return self.cache[(e_name, e_type)]
        else:
            h_list, t_list = fetch_triplet(e_name, e_type)
            # Altered code here to allow return of raw triplet list
            result = str(h_list + t_list) if stringify else h_list + t_list
            self.cache[(e_name, e_type)] = result
            return result

    def generate_prompt(self, row: pd.Series) -> tuple[str, str]:
        """
        Generates a query prompt based on the row data.

        :param row: A Pandas Series representing a row in the test DataFrame.
        :return: A formatted prompt string.
        """
        e_name_1 = row["Entity_Name1"]
        e_type_1 = row["Entity1"]
        e_name_2 = row["Entity_Name2"]
        e_type_2 = row["Entity2"]

        if self.neighbors_only:
            rag_kb_triplet_list = self.fetch_triplet_stringify(e_name_1, e_type_1, stringify=False) + self.fetch_triplet_stringify(e_name_2, e_type_2, stringify=False)
            rag_kb_triplet_list_filtered = filter_triplets_with_entity_path(rag_kb_triplet_list, e_name_1, e_type_1, e_name_2, e_type_2)
            rag_kb_str = str(rag_kb_triplet_list_filtered)


        else:
            rag_kb_str = self.fetch_triplet_stringify(e_name_1, e_type_1) + self.fetch_triplet_stringify(e_name_2, e_type_2)

        formatted_sys_prompt = self.sys_prompt.format(RAG_KB=rag_kb_str)

        formatted_query_prompt = self.query_prompt.format(
            entity1_name=row["Entity_Name1"],
            entity1_type=row["Entity1"],
            entity2_name=row["Entity_Name2"],
            entity2_type=row["Entity2"],
            scratchpad=row.get("scratchpad", "")  # Defaults to empty string if missing
        )
        return formatted_sys_prompt, formatted_query_prompt

    def construct_results_df(self) -> pd.DataFrame:
        results_df_list = []
        for i in range(len(self.results)):

            try:
                # Parse the response JSON

                json_string = self.results[i]

                # Check for JSON within markdown code block (```json ... ```)
                match = re.search(r"```json\s*(.*?)\s*```", json_string, flags=re.DOTALL)

                if match:
                    # Extract JSON inside the code block
                    cleaned_json = match.group(1)
                else:
                    # If no code block, assume the entire string is raw JSON
                    cleaned_json = json_string.strip()

                response_dict = json.loads(cleaned_json)

                # Extract fields
                relation_pred = response_dict.get("Relation", "N/A")  # Default to "N/A" if missing
                hypothesis_description_pred = response_dict.get("Hypothesis Description", "N/A")

            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON for row {i}, entry: {self.results[i]}")
                relation_pred, hypothesis_description_pred = "Error", "Error"

            # Store results in a dictionary
            results_df_list.append({
                "relation_pred": relation_pred,
                "hypothesis_description_pred": hypothesis_description_pred
            })

        # Convert results list to DataFrame
        results_df = pd.DataFrame(results_df_list)

        # Set index to match original DataFrame for easy concat
        results_df.index = self.test_set_df.index

        # Concat results with the original DataFrame (preserving all original columns)
        self.final_df = pd.concat([self.test_set_df, results_df], axis=1)
        return self.final_df

class ArticleRAGBaseline(Baseline):
    """Baseline implementation for triplet RAG hypothesis generation."""

    def __init__(self, name: str, test_set_df: pd.DataFrame, sys_prompt: Any, query_prompt: Any, model_name: str = "gpt-4o-mini"):
        super().__init__(name, test_set_df, sys_prompt, query_prompt, model_name)
        self.cache: dict[str, str] = {} # Caches each search result to returned triplets in string format

    def fetch_article_stringify(self, e_name: str, e_type: str) -> str:
        """
        Fetches the triplets for a given entity and returns them as a string.
        """
        if (e_name, e_type) in self.cache:
            return self.cache[(e_name, e_type)]
        else:
            h_list, t_list = fetch_article_list(e_name, e_type)
            result = ""
            for a in (h_list + t_list):
                result += f"Title: {a.title}\nAbstract: {a.abstract}\n\n"
            self.cache[(e_name, e_type)] = result
            return result

    def generate_prompt(self, row: pd.Series) -> tuple[str, str]:
        """
        Generates a query prompt based on the row data.

        :param row: A Pandas Series representing a row in the test DataFrame.
        :return: A formatted prompt string.
        """
        rag_kb_str = self.fetch_article_stringify(row["Entity_Name1"], row["Entity1"]) + self.fetch_article_stringify(row["Entity_Name2"], row["Entity2"])

        formatted_sys_prompt = self.sys_prompt.format(RAG_KB=rag_kb_str)

        formatted_query_prompt = self.query_prompt.format(
            entity1_name=row["Entity_Name1"],
            entity1_type=row["Entity1"],
            entity2_name=row["Entity_Name2"],
            entity2_type=row["Entity2"],
            scratchpad=row.get("scratchpad", "")  # Defaults to empty string if missing
        )
        return formatted_sys_prompt, formatted_query_prompt

    def construct_results_df(self) -> pd.DataFrame:
        results_df_list = []
        for i in range(len(self.results)):

            try:
                # Parse the response JSON

                json_string = self.results[i]

                # Check for JSON within markdown code block (```json ... ```)
                match = re.search(r"```json\s*(.*?)\s*```", json_string, flags=re.DOTALL)

                if match:
                    # Extract JSON inside the code block
                    cleaned_json = match.group(1)
                else:
                    # If no code block, assume the entire string is raw JSON
                    cleaned_json = json_string.strip()

                response_dict = json.loads(cleaned_json)

                # Extract fields
                relation_pred = response_dict.get("Relation", "N/A")  # Default to "N/A" if missing
                hypothesis_description_pred = response_dict.get("Hypothesis Description", "N/A")

            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON for row {i}, entry: {self.results[i]}")
                relation_pred, hypothesis_description_pred = "Error", "Error"

            # Store results in a dictionary
            results_df_list.append({
                "relation_pred": relation_pred,
                "hypothesis_description_pred": hypothesis_description_pred
            })

        # Convert results list to DataFrame
        results_df = pd.DataFrame(results_df_list)

        # Set index to match original DataFrame for easy concat
        results_df.index = self.test_set_df.index

        # Concat results with the original DataFrame (preserving all original columns)
        self.final_df = pd.concat([self.test_set_df, results_df], axis=1)
        return self.final_df

