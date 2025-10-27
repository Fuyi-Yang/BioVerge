import os
from baselines.openai_client import call_chatgpt
from baselines.test_set_import import import_test_set
from agent_prompts import baseline_chain_of_thought_prompt, baseline_rag_triplets_prompt, baseline_rag_article_prompt
from baselines.baseline import CoTBaseline, TripletRAGBaseline, ArticleRAGBaseline
import pandas as pd

def run_baseline():
    test_set_df = import_test_set()
    test_set_df = test_set_df[["PMID", "Entity1", "Entity2", "Entity_Name1", "Entity_Name2", "Relation"]]

    # pre-processes columns by removing items after bar

    test_set_df[["Entity1", "Entity2"]] = test_set_df[["Entity1", "Entity2"]].apply(lambda col: col.str.split("|").str[0])

    print(test_set_df[["Entity_Name1", "Entity_Name2"]].head())

    
    baseline_cot = CoTBaseline("chain_of_thought_gpt", test_set_df, baseline_chain_of_thought_prompt.sys_prompt, baseline_chain_of_thought_prompt.query_prompt)
    baseline_cot.query_model()
    baseline_cot.construct_results_df()
    baseline_cot.save_results_as_csv()


    baseline_trag = TripletRAGBaseline("triplet_RAG_gpt", test_set_df, baseline_rag_triplets_prompt.sys_prompt, baseline_rag_triplets_prompt.query_prompt)
    baseline_trag.query_model()
    baseline_trag.construct_results_df()
    baseline_trag.save_results_as_csv()


    baseline_trag = TripletRAGBaseline("triplet_RAG_neighbors_only_gpt", test_set_df, baseline_rag_triplets_prompt.sys_prompt, baseline_rag_triplets_prompt.query_prompt, neighbors_only=True)
    baseline_trag.query_model()
    baseline_trag.construct_results_df()
    baseline_trag.save_results_as_csv()


    baseline_arag = ArticleRAGBaseline("article_RAG_gpt", test_set_df, baseline_rag_triplets_prompt.sys_prompt, baseline_rag_triplets_prompt.query_prompt)
    baseline_arag.query_model()
    baseline_arag.construct_results_df()
    baseline_arag.save_results_as_csv()

run_baseline()
