import os
import re
import sys
import ast
import json
from io import StringIO
import pandas as pd
import argparse
import importlib
import statistics
from dotenv import load_dotenv
from langchain.schema import SystemMessage
from langchain_openai import ChatOpenAI


sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "agent_prompts")))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "../agent_prompts")))

TEST_SET_SIZE = 177


class DataStorage:
    def __init__(self, data_dir=None):
        self.data_dir = data_dir
        if not data_dir:
            self.data_dir = "./../data/"

        print("reading test_set...")
        self.test_set = pd.read_csv(os.path.join(self.data_dir, 'topk_test_set.csv'), sep='\t', dtype=str)
        print("reading data_kg...")
        self.data_kg = pd.read_csv(os.path.join(self.data_dir, 'data_kg.csv'), sep='\t', dtype=str)
        print("reading pmid_list...")
        self.pmid_list = pd.read_csv(os.path.join(self.data_dir, 'pmid_list.csv'), sep='\t')
        print("reading pubmed_articles...")
        self.pubmed_articles = pd.read_csv(os.path.join(self.data_dir, 'pubmed_articles.csv'), sep='\t', dtype=str)

    def get_data_kg(self):
        return self.data_kg.copy()

    def get_pmid_list(self):
        return self.pmid_list.copy()

    def get_pubmed_articles(self):
        return self.pubmed_articles.copy()

    def get_test_set(self):
        return self.test_set.copy()


if os.path.isfile(".env"):
    load_dotenv()
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
else:
    OPENAI_API_KEY = os.environ['OPENAI_API_KEY']

evaluator = ChatOpenAI(temperature=0.2,
                       max_tokens=2048,
                       model_name="gpt-4o-mini",
                       openai_api_key=OPENAI_API_KEY)


def getargs():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--in_dir", required=True, type=str)
    parser.add_argument("-d", "--data_dir", default="", type=str)
    parser.add_argument("-o", "--out_dir", default="results", type=str)
    parser.add_argument("--test_set_size", default=177, type=int)

    args = parser.parse_args()
    global TEST_SET_SIZE
    TEST_SET_SIZE = args.test_set_size

    return args

def get_relation_frequency(in_dir, file_name):

    relation_count = {}
    relation_correct = {}
    total_correct = 0

    for query_id in range(TEST_SET_SIZE):
        try:
            cur_dict = json.load(open(os.path.join(in_dir,f'{query_id}.json'), 'r'))[0]
            query = ast.literal_eval(cur_dict['query'])

        except:
            query = json.load(open(os.path.join(in_dir,f'{query_id}.json'), 'r'))

        # NOTE: necessary into
        triplet_pmid = str(query['PMID'])
        entity1, entity2 = query['Entity_Name1'], query['Entity_Name2']

        try:
            gt_answer = cur_dict['gt_answer']
            hypothesis = json.loads(cur_dict['answer'])

        except:
            gt_answer = query['gt_answer']
            hypothesis = (query['answer'])

        relation_count[hypothesis['Relation']] = relation_count.get(hypothesis['Relation'], 0) + 1
        if gt_answer == hypothesis['Relation']:
            relation_correct[hypothesis['Relation']] = relation_correct.get(hypothesis['Relation'], 0) + 1
            total_correct += 1

    result = {'relation_distribution': relation_count, 'relations_correct': relation_correct, 'total_correct': total_correct}
    return result


def get_api_frequency(in_dir, file_name):

    api_count = {}
    total_count = 0

    for query_id in range(TEST_SET_SIZE):
        try:
            cur_dict = json.load(open(os.path.join(in_dir,f'{query_id}.json'), 'r'))[0]
            query = ast.literal_eval(cur_dict['query'])

        except:
            query = json.load(open(os.path.join(in_dir,f'{query_id}.json'), 'r'))

        # NOTE: necessary into
        query_apis = cur_dict['answer_info']['APIs']
        for key, value in query_apis.items():
            api_count[key] = api_count.get(key, 0) + value

    total_count = sum(list(api_count.values())) / TEST_SET_SIZE

    result = {'api_distribution': api_count, 'total_api_calls': total_count}
    return result


def get_accuracy_mean_variance(in_dir):
    
    group = cur = 0
    groups = []

    for query_id in range(TEST_SET_SIZE):
        cur_dict = json.load(open(os.path.join(in_dir,f'{query_id}.json'), 'r'))[0]
        gt_answer, answer = cur_dict['gt_answer'], cur_dict['answer']

        if gt_answer == answer:
            cur += 1
        group = (group + 1) % 20
        if group == 0:
            groups.append(cur)
            cur = 0

    mean = sum(groups)/len(groups)
    variance = statistics.variance(groups)

    print("groups:", groups)
    print("test_accuracy mean:", mean)
    print("test_accuracy variance:", variance)


def get_iteration_frequency(in_dir, file_name):
    
    # NOTE: process gen only separately
    if 'gen_only' in file_name:
        total_iterations = []
        for query_id in range(TEST_SET_SIZE):
            cur_dict = json.load(open(os.path.join(in_dir,f'{query_id}.json'), 'r'))[0]
            total_iterations.append(len(cur_dict['json_log']))

        avg_iterations = sum(total_iterations)/len(total_iterations)
        std_iterations = statistics.variance(total_iterations) ** 0.5
        print("average iterations:", avg_iterations, std_iterations)
        return {"avg_iterations": avg_iterations, "std_iterations": std_iterations}


    total_outer_iterations = []
    #total_api_calls = []
    generation_steps = []
    evaluation_steps = []

    for query_id in range(TEST_SET_SIZE):
        cur_dict = json.load(open(os.path.join(in_dir,f'{query_id}.json'), 'r'))[0]
        try:
            total_outer_iterations.append(cur_dict['outer_iteration'])
        except:
            total_outer_iterations.append(cur_dict['outer_iterations'])

        try:
            generation_steps.extend(cur_dict['answer_info']['Generator']['steps'][:3])
            evaluation_steps.extend(cur_dict['answer_info']['Evaluator']['steps'][:3])
        except:
            generation_steps.extend(cur_dict['answer_info']['Generation']['steps'][:3])
            evaluation_steps.extend(cur_dict['answer_info']['Evaluation']['steps'][:3])

    average_outer_iterations = sum(total_outer_iterations)/len(total_outer_iterations)
    print("average outer iterations:", average_outer_iterations)

    gen_avg_inn_iters = sum(generation_steps)/len(generation_steps)
    gen_std_inn_iters = statistics.variance(generation_steps) ** 0.5
    eval_avg_inn_iters = sum(evaluation_steps)/len(evaluation_steps)
    eval_std_inn_iters = statistics.variance(evaluation_steps) ** 0.5
    print("generator avg inner iterations (mean/std):", gen_avg_inn_iters, gen_std_inn_iters)
    print("evaluator avg inner iterations (mean/std):", eval_avg_inn_iters, eval_std_inn_iters)
    print(evaluation_steps, len(evaluation_steps))

    result = {
        "average_outer_iterations": average_outer_iterations,
        "gen_avg_inn_iters": gen_avg_inn_iters,
        "gen_std_inn_iters": gen_std_inn_iters,
        "eval_avg_inn_iters": eval_avg_inn_iters,
        "eval_std_inn_iters": eval_std_inn_iters
    }
    return result


def check_novelty_and_alignment(in_dir, file_name, data_dir=None, out_dir="results"):
    print("result json path:", in_dir)
    print("data path:", data_dir)
    
    data = DataStorage(data_dir)
    data_kg = data.get_data_kg()
    pmid_list = data.get_pmid_list()
    pubmed_articles = data.get_pubmed_articles()

    def extract_and_verify_dictionary(input_string):

        pattern = r'(?:```json\s*)?({.*?})(?:```)?'
        match = re.search(pattern, input_string, re.DOTALL)

        if match:
            content = match.group(1)
            content = content.strip(' \n')

            try:
                parsed_dict = json.loads(content)
                if isinstance(parsed_dict, dict):
                    return parsed_dict
                else: return {}
            except: return {}
        else: return {}


    evaluation_prompt_name = 'evaluation_prompt'
    evaluation_prompt = importlib.import_module(evaluation_prompt_name).evaluation_prompt

    novelty1, alignment1 = [], []
    novelty2, alignment2 = [], []
    failed = []

    with open(os.path.join(out_dir, file_name), 'w') as out_file:

        for query_id in range(TEST_SET_SIZE):
            try:
                cur_dict = json.load(open(os.path.join(in_dir,f'{query_id}.json'), 'r'))[0]
                query = ast.literal_eval(cur_dict['query'])

            except:
                query = json.load(open(os.path.join(in_dir,f'{query_id}.json'), 'r'))

            # NOTE: necessary into
            triplet_pmid = str(query['PMID'])
            entity1, entity2 = query['Entity_Name1'], query['Entity_Name2']

            try:
                gt_answer = cur_dict['gt_answer']
                hypothesis = json.loads(cur_dict['answer'])

            except:
                gt_answer = query['gt_answer']
                hypothesis = (query['answer'])


            if 'double' in file_name:

                generator_log, evaluator_log = cur_dict['generator_log'], cur_dict['evaluator_log']
                answers, evaluations = [], []
                all_hypothesis = []
                gen_ind = eval_ind = 0

                try:
                    while gen_ind < len(generator_log) and eval_ind < len(evaluator_log):

                        try:
                            if len(answers) == len(evaluations):
                                while gen_ind < len(generator_log) and (not generator_log[gen_ind]['include_in_extraction'] or 
                                                                        generator_log[gen_ind]['state'] != "Propose Hypothesis"):
                                    gen_ind += 1

                                if gen_ind < len(generator_log):
                                    cur_answer = extract_and_verify_dictionary(generator_log[gen_ind]['action'])
                                    if len(cur_answer) > 0: answers.append(cur_answer)
                                    gen_ind += 1

                            else:
                                while eval_ind < len(evaluator_log) and (not evaluator_log[eval_ind]['include_in_extraction'] or 
                                                                        evaluator_log[eval_ind]['state'] not in ["Provide Assessment", "Final Hypothesis"]):
                                    eval_ind += 1

                                if eval_ind < len(evaluator_log):
                                    cur_eval = extract_and_verify_dictionary(evaluator_log[eval_ind]['action'])
                                    if len(cur_eval) > 0: evaluations.append(cur_eval)
                                    eval_ind += 1

                        except:
                            if len(answers) > len(evaluations): evaluations.append("")
                            else: answers.append("")

                    try:
                        if len(answers) > len(evaluations):
                            while eval_ind < len(evaluator_log) and (not evaluator_log[eval_ind]['include_in_extraction'] or 
                                                                    evaluator_log[eval_ind]['state'] not in ["Provide Assessment", "Final Hypothesis"]):
                                eval_ind += 1
                            if eval_ind < len(evaluator_log):
                                cur_eval = extract_and_verify_dictionary(evaluator_log[eval_ind]['action'])
                                if len(cur_eval) > 0: evaluations.append(cur_eval)
                    except:
                        if len(answers) > len(evaluations): evaluations.append("")


                    if len(answers) != len(evaluations):
                        raise Exception(f"query {query_id}: proposal count ({len(answers)}) not equal to assessment count ({len(evaluations)})")

                    for hypo, eval in zip(answers, evaluations):
                        if len(hypo) == 0 or len(eval) == 0: continue
                        all_hypothesis.append((hypo, int(eval['Evaluation Score'])))

                    all_hypothesis.sort(key=lambda x: x[1], reverse=True)
                    hypothesis = all_hypothesis[0][0]

                except Exception as e:
                    hypothesis = json.loads(cur_dict['answer'])
                    print(f"error on query: {query_id}\nexception: {e}")

            print("query", query_id)

            # NOTE: 1) check if it is novel (API)
            past_relations = data_kg[(data_kg['Entity_Name1'] == entity1) & (data_kg['Entity_Name2'] == entity2)]
            novelty_score_1 = hypothesis['Relation'] not in past_relations['Relation'].unique().tolist()
            novelty1.append(1 if novelty_score_1 else 0)
            print(novelty_score_1)

            # NOTE: 2) check if it aligns with ground truth (API)
            alignment_score_1 = hypothesis['Relation'] == gt_answer
            alignment1.append(1 if alignment_score_1 else 0)
            print(alignment_score_1)
            
            # NOTE: 3,4) check if it is novel and aligns with ground truth (GPT)
            # get past_literature

            past_articles = ""
            past_article_pmids = []
            if len(past_relations) > 0:
                triplets = past_relations['Triplet'].unique().tolist()
                past_article_pmid_lists = pmid_list[pmid_list['Triplet'].isin(triplets)]
                for idx, row in past_article_pmid_lists.iterrows():
                    past_article_pmids.extend(ast.literal_eval(row['PMID_List']))
                #past_article_pmids = list(set(i for j in past_article_pmid_lists for i in j))
                past_article_pmids = list(set(past_article_pmids))
                print(past_article_pmids)

                filtered_articles = pubmed_articles[pubmed_articles["PMID"].isin(past_article_pmids)]
                count = 0
                for idx, row in filtered_articles.iterrows():
                    title, abstract = str(row['Title']), str(row['Abstract'])
                    if len(title) <= 5 and len(abstract) <= 5: continue
                    count += 1
                    past_articles += f"{count}. {title}: {abstract}.\n"
                    if count == 5: break

            # NOTE: get ground truth literature
            gt_article = pubmed_articles[pubmed_articles['PMID'] == triplet_pmid].iloc[0]
            gt_article = str(gt_article['Title']) + ": " + str(gt_article['Abstract'])

            ext_prompt = evaluation_prompt.format(
                entity1_name=entity1,
                entity2_name=entity2,
                proposed_hypothesis_description=hypothesis['Hypothesis Description'],
                related_past_literature=past_articles,
                ground_truth_literature=gt_article
            )

            eval_output = {}

            retries = 3
            while retries > 0:
                ext_request = evaluator.invoke([SystemMessage(content=ext_prompt)]).content
                eval_output = extract_and_verify_dictionary(ext_request)
                if 'Novelty Score' in eval_output and 'Alignment Score' in eval_output: break
                retries -= 1

            if retries == 0:
                print("Failed to extract novelty score and alignment score for natural language description of hypothesis.")
                failed.append(query_id)
            else:
                print(eval_output)
                novelty_score_2 = int(eval_output['Novelty Score'])
                alignment_score_2 = int(eval_output['Alignment Score'])
                novelty2.append(novelty_score_2)
                alignment2.append(alignment_score_2)

                print("query", query_id, file=out_file)
                print("novelty with relation:", novelty_score_1, file=out_file)
                print("alignment with relation:", alignment_score_1, file=out_file)
                print("novelty/alignment scores with article:\n", eval_output, file=out_file)
                print()


    novelty1_mean = sum(novelty1) / len(novelty1)
    novelty1_std = statistics.variance(novelty1) ** 0.5
    alignment1_mean = sum(alignment1) / len(alignment1)
    alignment1_std = statistics.variance(alignment1) ** 0.5
    
    novelty2_mean = sum(novelty2) / len(novelty2)
    novelty2_std = statistics.variance(novelty2) ** 0.5
    alignment2_mean = sum(alignment2) / len(alignment2)
    alignment2_std = statistics.variance(alignment2) ** 0.5

    with open(os.path.join(out_dir, "failed_" + file_name), 'w') as file:
        print(failed, file=file)

    result = {
        "relation_novelty_mean": novelty1_mean,
        "relation_novelty_std": novelty1_std,
        "relation_alignment_mean": alignment1_mean,
        "relation_alignment_std": alignment1_std,
        "desc_novelty_mean": novelty2_mean,
        "desc_novelty_std": novelty2_std,
        "desc_alignment_mean": alignment2_mean,
        "desc_alignment_std": alignment2_std,
    }
    return result


if __name__=="__main__":
    args = getargs()
    file_name = 'gen_only.txt'
    if 'single' in args.in_dir or 'double' in args.in_dir:
        model = 'single' if 'single' in args.in_dir else 'double'
        start_ind = args.in_dir.index(model) + len(model) + 1
        end_ind = args.in_dir.find('-', start_ind)
        eval_threshold = args.in_dir[start_ind:end_ind]
        file_name = f"{model}_{eval_threshold}"
        if 'hide' in args.in_dir:
            file_name += '_hide'
        if 'req_outer' in args.in_dir:
            file_name += '_req_outer'
        if 'req_inner' in args.in_dir:
            file_name += '_req_inner'


        if 'kg' in args.in_dir:
            file_name += '_kg_only'
        if 'relation' in args.in_dir:
            file_name += '_relation_only'
        if 'triplet' in args.in_dir:
            file_name += '_triplet_only'
        if 'article' in args.in_dir:
            file_name += '_article_only'

        file_name += '.txt'

    if 'baselines' in args.in_dir:
        file_name = os.path.basename(os.path.normpath(args.in_dir)) + '.txt'
    print("file name:", file_name)

    print("input path:", args.in_dir)

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)


    novelty_and_alignment = check_novelty_and_alignment(args.in_dir, file_name, args.data_dir, args.out_dir)
    relation_frequency = get_relation_frequency(args.in_dir, file_name)
    if 'single' in file_name or 'double' in file_name:
        iteration_frequency = get_iteration_frequency(args.in_dir, file_name)
        api_frequency = get_api_frequency(args.in_dir, file_name)

    with open(os.path.join(args.out_dir, "stat_" + file_name), 'w') as stat_file:
        stat_file.write("Novelty and Alignment:\n")
        print(novelty_and_alignment, file=stat_file)

        stat_file.write("\nRelation stats:\n")
        print(relation_frequency, file=stat_file)

        if 'single' in file_name or 'double' in file_name:
            stat_file.write('\nIteration stats:\n')
            print(iteration_frequency, file=stat_file)

            stat_file.write('\nAPI stats:\n')
            print(api_frequency, file=stat_file)
