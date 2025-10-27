import warnings

from langchain._api import LangChainDeprecationWarning
warnings.simplefilter("ignore", category=LangChainDeprecationWarning)

import tiktoken
from langchain.schema import (HumanMessage, SystemMessage)

from langchain_openai import ChatOpenAI
import re
import os
import io
import sys
import json
import openai
import time
import pandas as pd
import numpy as np
import datetime
import argparse
from tqdm import tqdm
import importlib
from vllm import LLM, SamplingParams
import torch

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "agent_prompts")))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "../agent_prompts")))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "APIs")))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "../APIs")))

print("added directory paths")

import APIs.api_implementation as api
from APIs.api_implementation import (PMID, Entity, Entity_Type,
                Relation, possible_triplets, Triplet, Article, get_relation_description, get_entity_description, get_entity_type, get_entities,
                get_relations, get_triplets, get_articles, browse_articles, get_shortest_entity_paths, get_mesh_parents,
                get_mesh_children, get_mesh_siblings)

print('loaded api_implementation')

OPENAI_API_KEY = os.environ['OPENAI_API_KEY']

pd.options.display.max_info_columns = 200

os.environ['TIKTOKEN_CACHE_DIR'] = './../tmp'

# Set the maximum allowed execution time in seconds
max_execution_time = 15 * 60  # 15 minutes

# Record the start time
code_start_time = time.time()


# catch timeout for each execution
import signal

# Define the exception to be raised on timeout
class TimeoutError(Exception):
    pass

# Define the signal handler
def handle_timeout(signum, frame):
    raise TimeoutError("Execution time exceeded 300 seconds")

# Set the signal alarm
signal.signal(signal.SIGALRM, handle_timeout)


def getargs():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="test_subset", choices=["test", "test_subset", "demo"])

    parser.add_argument("--model_name", type=str, default="gpt-4o-mini",
                        choices=["gpt-4o-mini", "gpt-3.5-turbo-0125", "Mistral-7B-Instruct-v0.2", 
                                 "Meta-Llama-3.1-8B-Instruct"])
    parser.add_argument("--temperature", type=float, default=0.7, help="temperature of the model")
    parser.add_argument("--rounds", type=int, default=1, help="number of rounds")
    parser.add_argument("--evaluation_threshold", type=int, default=50)

    parser.add_argument("--plan", type=str, default="single", choices=["single"], help="agent framework")
    parser.add_argument("--action", type=str, default="normal", choices=["normal", "hide_threshold", "req_outer_loop", "req_inner_loop"], help="action type")
    parser.add_argument("--ablation", type=str, default="full", choices=["full", "kg", "relation", "triplet", "article", "entity"], help="ablation experiment")
    parser.add_argument("--max_inner_iterations", type=int, default=10, help="maximum inner iteration steps")
    parser.add_argument("--max_outer_iterations", type=int, default=3, help="maximum outer iteration steps")
    parser.add_argument("--max_retries", type=int, default=3, help="maximum retries of invalid actions")

    parser.add_argument("--output_dir", type=str, default="./../output")
    parser.add_argument("--data_dir", type=str, default="./../data/")
    parser.add_argument("--api_dir", type=str, default="./../APIs/")

    parser.add_argument("--alias", type=str, default="", help="alias for the output file")

    args = parser.parse_args()
    return args


# color print
def red(msg):
    return "\033[91m" + msg + "\033[0m"

def green(msg):
    return "\033[92m" + msg + "\033[0m"

def cyan(msg):
    return "\033[96m" + msg + "\033[0m"

def yellow(msg):
    return "\033[93m" + msg + "\033[0m"

def blue(msg):
    return "\033[94m" + msg + "\033[0m"

def orange(msg):
    return "\033[38;5;208m" + msg + "\033[0m"

def purple(msg):
    return "\033[95m" + msg + "\033[0m"


# catch openai api error
def catch_openai_api_error():
    error = sys.exc_info()[0]
    if error == openai.error.APIConnectionError:
        print(red("APIConnectionError"))
    elif error == openai.error.RateLimitError:
        print(red("RateLimitError"))
        time.sleep(30)
    elif error == openai.error.APIError:
        print(red("APIError"))
    elif error == openai.error.AuthenticationError:
        print(red("AuthenticationError"))
    elif error == openai.error.InvalidRequestError:
        print(red("InvalidRequestError"))
    else:
        print(red("API error:", error))


class ReactAgent:
    def __init__(self, action_type: str, api_description: str, prompt_module, generation_extraction_prompt, evaluation_extraction_prompt, max_inner_iterations: int, max_outer_iterations: int,
                 max_retries: int = 3, max_execution_time: int = 15 * 60, react_llm_name: str = "gpt-4o-mini", temperature: float = 0.4, evaluation_threshold: int = 8, **kwargs) -> None:
        self.action_type = action_type
        if self.action_type == 'func':
            self.api_error_note = 'Please make sure your action is a valid and executable API call with correct arguments and no variable assignment, based on the API description, or JSON format with correct key-value pair(s) and no additional explanations.'
        elif self.action_type == 'block':
            self.api_error_note = "If you are collecting data with code, please make sure your action is a valid and executable block of code with correct syntax based on the API description, and use print() for outputs; If you are making the final forecast, please start the action immediately with 'Final Answer:' without enclosing within triple backticks, for example, 'Action: Final Answer: {}'"
        elif self.action_type == 'blocklib':
            self.api_error_note = "If you are collecting data with code, please make sure your action is a valid and executable block of code with correct syntax based on the API description and Python libraries, and use print() for outputs; If you are making the final forecast, please start the action immediately with 'Final Answer:' without enclosing within triple backticks, for example, 'Action: Final Answer: {}'"

        self.local_vars = {}

        self.api_description = api_description
        self.current_answer = {}
        self.scratchpad = ''
        self.end_state = ''
        self.json_log = []
        self.finished = False
        
        self.total_inner_iterations = 1
        self.inner_iteration = 1
        self.outer_iteration = 1

        self.in_generation = True
        self.max_inner_iterations = max_inner_iterations
        self.max_outer_iterations = max_outer_iterations
        self.n_retries = 0
        self.max_retries = max_retries
        self.max_execution_time = max_execution_time

        self.react_name = react_llm_name 
        self.prompt_module = prompt_module
        self.generation_extraction_prompt = generation_extraction_prompt
        self.evaluation_extraction_prompt = evaluation_extraction_prompt
        self.evaluation_threshold = evaluation_threshold
        #self.evaluation_score = None

        self.sys_prompt = prompt_module.sys_prompt
        self.agent_prompt = prompt_module.query_prompt
        self.performed_actions = {}
        self.notebook = {}
        
        self.current_observation = ''
        self.temperature = temperature
        self.extract_current = False

        self.stop_list = ['Thought:', 'Observation:', 'Action:']
        
        # NOTE: process req_outer_loop
        self.req_outer_loop = 0
        if 'req_outer_loop' in kwargs:
            self.req_outer_loop = kwargs['req_outer_loop']


        if 'gpt' in react_llm_name:
            self.max_token_length = 15000
            if 'gpt-4o-mini' in react_llm_name:
                self.max_token_length = 120000
            self.llm = ChatOpenAI(temperature=self.temperature, max_tokens=2048,
                                  model_name=react_llm_name, openai_api_key=OPENAI_API_KEY,
                                  stop=self.stop_list)

        elif 'mistral' in react_llm_name.lower():
            llm_name = 'mistralai/Mistral-7B-Instruct-v0.2'
            self.max_token_length = 8000
            self.llm = LLM(model=llm_name,
                           download_dir="/data1/fyyang/models/",
                           tensor_parallel_size=1,
                           dtype=torch.float16,
                           gpu_memory_utilization=0.7,
                           disable_log_stats=True)
            self.sample_params = SamplingParams(temperature=self.temperature,
                                                max_tokens=2048,
                                                stop=self.stop_list,
                                                include_stop_str_in_output=False)

        elif 'llama' in react_llm_name.lower():
            llm_name = 'meta-llama/Meta-Llama-3.1-8B-Instruct'
            self.max_token_length = 32000
            self.llm = LLM(model=llm_name,
                           download_dir="/data1/fyyang/models/",
                           tensor_parallel_size=1,
                           dtype=torch.float16,
                           gpu_memory_utilization=0.9,
                           disable_log_stats=True)
            self.sample_params = SamplingParams(temperature=self.temperature,
                                                max_tokens=2048,
                                                stop=self.stop_list,
                                                include_stop_str_in_output=False)
 

        self.enc = tiktoken.encoding_for_model("gpt-4o-mini")

        self.answer_extractor = ChatOpenAI(temperature=0.2,
                     max_tokens=2048,
                     model_name="gpt-4o-mini",
                     openai_api_key=OPENAI_API_KEY)

        self.__reset_agent()


    def run(self, query_info, reset=True):

        if reset:
            self.__reset_agent()

        self.query_info = query_info

        sys_prompt = self._build_sys_prompt()
        code_start_time = time.time()

        while True:
            if not self.finished:
                code_elapsed_time = time.time() - code_start_time

                if code_elapsed_time > self.max_execution_time:
                    self.finished = True
                    self.outer_iteration += 1
                    self.end_state = 'Execution Time Exceeded'

                # NOTE: Here instead, we just update the step for the generation step
                if self.inner_iteration > self.max_inner_iterations:
                    if not self.in_generation:
                        self.in_generation = True
                        self.outer_iteration += 1
                    else:
                        self.in_generation = (not self.in_generation)

                    self.extract_current = True

                if self.outer_iteration > self.max_outer_iterations:
                    self.finished = True
                    self.end_state = 'Max Outer Steps Exceeded'

                # NOTE: Here instead, we truncate the beginning of scratchpad to fit within 120K tokens
                if len(self.enc.encode(sys_prompt + self._build_agent_prompt())) > self.max_token_length:
                    self.__truncate_scratchpad()

            if not self.finished:
                self.step()

            if self.extract_current:
                self.extract_answer()

            if self.finished:
                answer, ext_prompt, ext_request = self.extract_answer(finished=True)
                answer_info = self.extract_final_statistics()
                break


        return self.end_state, self.outer_iteration-1, self.total_inner_iterations-1, answer, answer_info, ext_prompt, ext_request, self.scratchpad, self.json_log, sys_prompt

    def extract_final_statistics(self):

        # NOTE: Collect Execution Details

        final_info = {'APIs': {}, 'Generation': {}, 'Evaluation': {}}

        generation_count, evaluation_count = 0, 0
        generation_steps, evaluation_steps = [], []
        counting_generation = True
        for step in range(len(self.json_log)):
            cur_process = self.json_log[step]['process']
            if self.json_log[step]['include_in_extraction']:
                if cur_process == "Generation":
                    if counting_generation: generation_count += 1
                    else: 
                        counting_generation = True
                        evaluation_steps.append(evaluation_count)
                        generation_count, evaluation_count = 1, 0
                else:
                    if counting_generation:
                        counting_generation = False
                        generation_steps.append(generation_count)
                        generation_count, evaluation_count = 0, 1
                    else: evaluation_count += 1

                if self.json_log[step]['state'] == 'Valid Action':
                    cur_action = self.json_log[step]['action']
                    start_idx = cur_action.find("get_") if "get_" in cur_action else cur_action.find("browse_")
                    if start_idx == -1: raise Exception("there is a bug here. I cannot get the correct starting index for API calls")
                    end_idx = cur_action.find("(", start_idx)
                    api_choice = cur_action[start_idx:end_idx]
                    final_info['APIs'][api_choice] = final_info['APIs'].get(api_choice, 0) + 1
                    api_used = final_info[cur_process].get('api_used', {})
                    api_used.setdefault(api_choice, {})
                    api_used[api_choice]['count'] = api_used[api_choice].get('count', 0) + 1
                    process_iter = self.json_log[step]['process'].lower() + ' ' + str(self.json_log[step]['outer_iteration'])
                    api_used[api_choice].setdefault('process', []).append(process_iter)
                    final_info[cur_process]['api_used'] = api_used

        if generation_count != 0: generation_steps.append(generation_count)
        else: evaluation_steps.append(evaluation_count)

        final_info['Generation'].update({'total': sum(generation_steps), 'steps': generation_steps, 'mean': float(np.mean(generation_steps)) if generation_steps else None, 'std': float(np.std(generation_steps)) if generation_steps else None})
        final_info['Evaluation'].update({'total': sum(evaluation_steps), 'steps': evaluation_steps, 'mean': float(np.mean(evaluation_steps)) if evaluation_steps else None, 'std': float(np.std(evaluation_steps)) if evaluation_steps else None})

        return final_info

    def extract_answer(self, finished=False):

        cur_process = 'Generation' if not self.in_generation else 'Evaluation'
        if finished:
            cur_process = 'Final'
        print(orange(f"\n===\nExtracting {cur_process} answer..."))

        self.extract_current = False

        # NOTE: Answer Extractor
        if len(self.enc.encode(self._build_sys_prompt() + self._build_agent_prompt())) > self.max_token_length:
            self.__truncate_scratchpad()


        entity_type1 = get_entity_type(self.query_info['Entity1'])
        entity_type2 = get_entity_type(self.query_info['Entity2'])
        #entity_type1 = "disease"
        #entity_type2 = "snp"

        # NOTE: just finished critique:
        extraction_prompt = None
        if finished:
            extraction_prompt = self.generation_extraction_prompt
        elif not self.in_generation:
            extraction_prompt = self.generation_extraction_prompt
        else:
            extraction_prompt = self.evaluation_extraction_prompt

        ext_prompt = extraction_prompt.format(
            entity1_name=self.query_info['Entity_Name1'],
            entity1_type=entity_type1,
            entity2_name=self.query_info['Entity_Name2'],
            entity2_type=entity_type2,
            extracted_info=self.scratchpad,
            proposed_hypothesis=self.current_answer
        )


        retries = 3
        answer = ''
        while retries > 0:
            ext_request = self.answer_extractor.invoke([SystemMessage(content=ext_prompt)]).content
            print(orange('\nExtraction request:\n' + ext_request))
            answer = self.extract_and_verify_dictionary(ext_request)
            if len(answer) > 0: break
            retries -= 1

        answer = answer if retries > 0 else 'No Answer Extracted.'
        print(orange('\nExtracted Answer/Evaluation:\n' + answer))
        self.scratchpad += f'\nExtracted Answer/Evaluation:' + answer + '\n'

        if retries == 0:
            answer = json.dumps({"Relation": "No Answer Extracted.", "Hypothesis Description": "No Answer Extracted."})

        self.current_answer = answer

        return answer, ext_prompt, ext_request


    def extract_and_verify_dictionary(self, input_string):

        # NOTE: Regular expression to find content inside <answer> tags
        pattern = r'(?:```json\s*)?({.*?})(?:```)?'

        # Search for the pattern
        match = re.search(pattern, input_string, re.DOTALL)

        # Check if a match was found
        if match:
            # Extract the content between the tags
            content = match.group(1)
            content = content.strip(' \n')

            try:
                parsed_dict = json.loads(content)
                if isinstance(parsed_dict, dict):
                    return json.dumps(parsed_dict)
                else:
                    return ''
            except:
                return ''
        else:
            return ''



    def _build_sys_prompt(self):
        return self.sys_prompt.format(
            api_description = self.api_description,
            evaluation_threshold = self.evaluation_threshold,
            max_inner_iterations = self.max_inner_iterations,
            max_outer_iterations = self.max_outer_iterations,
            max_retries = self.max_retries
        )


    def _build_agent_prompt(self):
        entity_type1 = get_entity_type(self.query_info['Entity1'])
        entity_type2 = get_entity_type(self.query_info['Entity2'])
        #entity_type1 = "disease"
        #entity_type2 = "snp"

        if ('llama' in self.react_name.lower()) or ('mistral' in self.react_name.lower()):
            return self.agent_prompt.format(
                entity1_name=self.query_info['Entity_Name1'],
                entity1_type=entity_type1,
                entity2_name=self.query_info['Entity_Name2'],
                entity2_type=entity_type2,
            )
        else:
            return self.agent_prompt.format(
                entity1_name=self.query_info['Entity_Name1'],
                entity1_type=entity_type1,
                entity2_name=self.query_info['Entity_Name2'],
                entity2_type=entity_type2,
                scratchpad = self.scratchpad
            )


    def prompt_agent(self):
        trial = 0
        sys_prompt = self._build_sys_prompt()
        prompt = self._build_agent_prompt()
        if 'gpt' in self.react_name:
            messages = [SystemMessage(content=sys_prompt),
                        HumanMessage(content=prompt)]
            while trial < 3:
                try:
                    request = self.llm.invoke(messages).content
                    # print(request)
                    return prompt, request.strip(' \n')
                except Exception as e:
                    print(red(f"Error: {e}"))
                    print(red('prompt len:' + str(len(self.enc.encode(sys_prompt + prompt)))))
                    time.sleep(5)
                    trial += 1
                    err = str(e)
            return '', err

        elif 'llama' in self.react_name.lower():
            instruct_prompt = self.generate_llama3_1_instruct_prompt(sys_prompt, prompt, self.scratchpad)
            try:
                response = self.llm.generate(instruct_prompt, self.sample_params)[0].outputs[0].text
                return prompt, response.strip(' \n')
            except Exception as e:
                print(red(f"Error: {e}"))
                return '', str(e)

        elif 'mistral' in self.react_name.lower():
            instruct_prompt = self.generate_mistral_instruct_prompt(sys_prompt, prompt, self.scratchpad)
            try:
                response = self.llm.generate(instruct_prompt, self.sample_params)[0].outputs[0].text
                return prompt, response.strip(' \n')
            except Exception as e:
                print(red(f"Error: {e}"))
                return '', str(e)


    def __reset_agent(self) -> None:
        self.inner_iteration = 1
        self.total_inner_iterations = 1
        self.outer_iteration = 1
        self.n_retries = 0
        self.finished = False
        self.end_state = ''
        self.current_answer = {}
        self.scratchpad = ''
        self.json_log = []
        self.current_observation = ''
        self.performed_actions = {}
        self.notebook = {}
        self.local_vars = {}
        self.in_generation = True
        self.extract_current = False
        self.query_info = None


    def generate_llama3_1_instruct_prompt(self, sys_prompt, user_prompt, assistant_prompt):
        instruct_prompt = '<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'
        instruct_prompt += sys_prompt.strip(' \n') + '<|eot_id|>'
        instruct_prompt += '<|start_header_id|>user<|end_header_id|>\n\n'
        instruct_prompt += user_prompt.strip(' \n') + '<|eot_id|>'
        instruct_prompt += '<|start_header_id|>assistant<|end_header_id|>\n\n'
        instruct_prompt += assistant_prompt.strip(' \n')
        return instruct_prompt

    def generate_mistral_instruct_prompt(self, sys_prompt, user_prompt, assistant_prompt):
        instruct_prompt = '<s>[INST] '
        instruct_prompt += sys_prompt.strip(' \n') + '\n\n' + user_prompt.strip(' \n')
        instruct_prompt += ' </INST> '
        instruct_prompt += assistant_prompt.strip(' \n')
        return instruct_prompt


    def extract_content(self, data):
        # Pattern matches optional ``` followed by optional language spec and newline, then captures all content until optional ```
        #pattern = r'```(?:\w+\n)?(.*?)```|(.+)'
        pattern = r"```(\w*)\n(.*)\n```"
        match = re.search(pattern, data, re.DOTALL)
        if match:
            return match.group(2)
        return data

    def __truncate_scratchpad(self):

        if len(self.enc.encode(self._build_sys_prompt() + self._build_agent_prompt())) > self.max_token_length:

            system_prompt_tokens = len(self.enc.encode(self._build_sys_prompt()))
            scratchpad_tokens = self.enc.encode(self.scratchpad)

            excess_tokens = (system_prompt_tokens + len(scratchpad_tokens)) - self.max_token_length + 400
            truncated_scratchpad_tokens = scratchpad_tokens[excess_tokens:]

            self.scratchpad = self.enc.decode(truncated_scratchpad_tokens)


    def step(self) -> None:

        self.json_log.append({"inner_iteration": self.inner_iteration,
                              "outer_iteration": self.outer_iteration,
                              "process": "Generation" if self.in_generation else "Evaluation",
                              "thought": "",
                              "action": "",
                              "observation": "",
                              "state":"",
                              "include_in_extraction": False})

        self.scratchpad += f'\nThought:'
        thought = ''
        retry = 0
        # ensure thought is not empty
        while len(thought) == 0:
            retry += 1
            if retry > self.max_retries:
                break
            prompt, thought = self.prompt_agent()
            # to handle openai error
            if len(prompt) == 0:
                error_message = thought
                self.finished = True
                self.end_state = f'OpenAI Error: {error_message}'
                self.total_inner_iterations += 1
                self.inner_iteration += 1
                self.outer_iteration += 1
                return
        # self.json_log[-1]['thought_prompt'] = prompt
        self.scratchpad += ' ' + thought

        print(f'\n============\nIteration {self.inner_iteration}:')
        print(green(f'\nThought: ' + thought))
        self.json_log[-1]['thought'] = thought


        # Act
        self.scratchpad += f'\nAction:'
        prompt, action = self.prompt_agent()
        # to handle openai error
        if len(prompt) == 0:
            error_message = action
            self.finished = True
            self.end_state = f'OpenAI Error: {error_message}'
            self.total_inner_iterations += 1
            self.inner_iteration += 1
            self.outer_iteration += 1
            return
        # self.json_log[-1]['action_prompt'] = prompt

        # process null action
        if action == None or action == '' or action == '\n':
            self.scratchpad += " Your action is filtered due to empty content. Please make sure your action content does not start with ['Thought', 'Action', 'Observation'] and assume all the actions are permitted in this environment and take the action again."

            # observe
            print(red(f'\nObservation: ' + "No feedback from the environment due to the null action."))
            self.json_log[-1]['observation'] = "No feedback from the environment due to the null action."
            self.json_log[-1]['state'] = 'Null Action'
            self.json_log[-1]['include_in_extraction'] = False
            self.scratchpad += f'\nObservation: '
            self.current_observation = "No feedback from the environment due to the null action."
            self.scratchpad += self.current_observation + '\n'
            self.total_inner_iterations += 1
            self.inner_iteration += 1
            return
        else:
            self.scratchpad += ' ' + action


        # add action into json_log
        print(yellow(f"\nAction: " + action))
        self.json_log[-1]['action'] = action

        self.scratchpad += '\nObservation:'
        cur_action = self.extract_content(action)
        cur_action = cur_action.strip(" \n")

        try:
            cur_output = eval(cur_action)

            if(type(cur_output) == dict):
                if len(cur_output) == 2 and 'Relation' in cur_output:

                    if not self.in_generation:
                        raise Exception("The action 'Propose Hypothesis' should not occur during 'Evaluation' process. Try a different action: either collect data with valid and executable code using API calls, or generate evaluation score and corresponding feedback to evaluate and refine the proposed hypothesis, in specified JSON format.")

                    self.current_observation = str(cur_output)

                    print(yellow(f"\nObservation: " + self.current_observation))
                    self.scratchpad += self.current_observation + '\n'
                    self.json_log[-1]['observation'] = self.current_observation
                    self.json_log[-1]['include_in_extraction'] = True
                    self.json_log[-1]['state'] = 'Propose Hypothesis'
                    self.n_retries = 0
                    self.total_inner_iterations += 1
                    self.inner_iteration = 1
                    self.extract_current = True

                    self.in_generation = False
                    return

                elif len(cur_output) == 3 and 'Evaluation Score' in cur_output and 'Is New' in cur_output and 'Feedback' in cur_output:

                    if self.in_generation:
                        raise Exception("The action 'Provide Assessment' should not occur during 'Generation' process. Try a different action: either collect data with valid and executable code using API calls, or propose a hypothesis, in specified JSON format.")

                    if cur_output['Is New'].lower() == 'false':
                        self.current_observation = "The proposed hypothesis has existed in the historical dataset. Please propose a new hypothesis in 'Generation' and evaluate in 'Evaluation'."
                        print(red("\nObservation: " + self.current_observation))
                        self.json_log[-1]['observation'] = self.current_observation
                        self.json_log[-1]['state'] = 'Existed Hypothesis'
                        self.json_log[-1]['include_in_extraction'] = True
                        self.scratchpad += self.current_observation + '\n'
                        self.total_inner_iterations += 1
                        self.inner_iteration = 1
                        self.outer_iteration += 1
                        self.in_generation = True
                        self.extract_current = True
                        return

                    elif cur_output['Is New'].lower() not in ['true', 'false']:
                        raise Exception("The value of key 'Is New' must be 'True' or 'False'. Please provide the correct JSON format output and evaluate the hypothesis")

                    current_evaluation_score = int(cur_output['Evaluation Score'])
                    if (self.req_outer_loop == 0 or self.outer_iteration == self.max_outer_iterations) and current_evaluation_score >= self.evaluation_threshold:
                        self.json_log[-1]['state'] = 'Final Hypothesis'
                        self.finished = True
                        self.end_state = 'Final Hypothesis'
                    else: 
                        self.json_log[-1]['state'] = 'Provide Assessment'


                    self.in_generation = True
                    self.current_observation = str(cur_output)
                    print(yellow(f"\nObservation: " + self.current_observation))
                    self.scratchpad += self.current_observation + '\n'
                    self.json_log[-1]['observation'] = self.current_observation
                    self.json_log[-1]['include_in_extraction'] = True
                    self.n_retries = 0
                    self.total_inner_iterations += 1
                    self.inner_iteration = 1
                    self.outer_iteration += 1
                    self.extract_current = True

                    return

                else:
                    raise Exception("The action does not follow the correct format for 'Propose Hypothesis' nor 'Provide Assessment'. Please make sure the action contains the correct JSON dictionary, without any additional code, comment, or explanation.")

            else:

                self.performed_actions[action] = self.performed_actions.get(action, 0) + 1


                if self.performed_actions[action] > self.max_retries:
                    print(red(f"\nObservation: The same action has been executed over {self.max_retries} times. Early stop due to repeated actions."))
                    self.json_log[-1]['state'] = f'Early stop due to repeated actions.'
                    self.current_observation = f"The same action has been executed over {self.max_retries} times. Early stop due to repeated actions."
                    self.json_log[-1]['observation'] = self.current_observation
                    self.json_log[-1]['include_in_extraction'] = False
                    self.scratchpad += self.current_observation + '\n'
                    self.finished = True
                    self.outer_iteration += 1
                    self.end_state = 'Repeated Actions'
                    self.total_inner_iterations += 1
                    self.inner_iteration += 1
                    return

                if len(cur_output) == 0:
                    self.current_observation = "Empty output from the function call."
                    print(red(f'\nObservation: ' + self.current_observation))

                else:
                    self.current_observation = str(cur_output)
                    print(cyan(f'\nObservation: ' + self.current_observation))
                self.scratchpad += self.current_observation + '\n'
                self.json_log[-1]['observation'] = self.current_observation
                self.json_log[-1]['state'] = 'Valid Action'
                self.json_log[-1]['include_in_extraction'] = True
                self.n_retries = 0
                self.total_inner_iterations += 1
                self.inner_iteration += 1
                return

        except Exception as e:
            self.n_retries += 1
            if self.n_retries >= self.max_retries:
                print(red(f"\nObservation: Illegal action: {e}. Early stop due to consecutive {self.max_retries} invalid actions."))
                self.json_log[-1]['state'] = f'Early stop due to consecutive {self.max_retries} invalid actions.'
                self.current_observation = f"Illegal action: {e}. Early stop due to consecutive {self.max_retries} invalid actions."
                self.json_log[-1]['observation'] = self.current_observation
                self.json_log[-1]['include_in_extraction'] = False
                self.scratchpad += self.current_observation + '\n'
                self.finished = True
                self.extract_current = True
                self.end_state = 'Invalid Action'
                self.total_inner_iterations += 1
                self.inner_iteration += 1
                self.outer_iteration += 1
                return
            else:
                print(red(f"\nObservation: Illegal action: {e}. {self.api_error_note}"))
                self.json_log[-1]['state'] = f'Invalid action: {e}'
                self.current_observation = f"Invalid action: {e}. {self.api_error_note}"
                self.json_log[-1]['observation'] = self.current_observation
                self.json_log[-1]['include_in_extraction'] = False
                self.scratchpad += self.current_observation + '\n'
                self.total_inner_iterations += 1
                self.inner_iteration += 1
                return


if __name__ == '__main__':
    args = getargs()
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    setting_output_dir = os.path.join(args.output_dir, args.dataset, args.model_name, "maxinner{}-maxouter{}-{}-{}-{}-temp{}".format(args.max_inner_iterations, args.max_outer_iterations, args.plan, args.evaluation_threshold, args.ablation, args.temperature))
    if args.action == "hide_threshold":
        setting_output_dir = setting_output_dir + "-" + "hide"
    elif args.action == "req_outer_loop":
        setting_output_dir = setting_output_dir + "-" + "req_outer"
    elif args.action == "req_inner_loop":
        setting_output_dir = setting_output_dir + "-" + "req_inner"
    print(setting_output_dir)

    if args.alias != "":
        setting_output_dir = setting_output_dir + '-' + args.alias
    timestamp = datetime.datetime.now().strftime("%m%d")
    timestamp2 = datetime.datetime.now().strftime("%H-%M-%S")
    setting_output_dir = os.path.join(setting_output_dir, timestamp, timestamp2)


    prompt_module_name = 'single_agent_prompt'
    if args.action == "hide_threshold":
        prompt_module_name = 'single_agent_no_threshold_prompt'
    elif args.action == "req_outer_loop":
        prompt_module_name = 'single_agent_req_outer_loop_prompt'
    elif args.action == "req_inner_loop":
        prompt_module_name = 'single_agent_req_inner_loop_prompt'

    if args.ablation != "full":
        prompt_module_name = f'{args.ablation}_only_prompt'


    if ('llama' in args.model_name.lower()) or ('mistral' in args.model_name.lower()):
        prompt_module_name += '_open'

    print(prompt_module_name)
    prompt_module = importlib.import_module(prompt_module_name)

    generation_extraction_prompt_name = 'generation_extraction_prompt'
    evaluation_extraction_prompt_name = 'evaluation_extraction_prompt'
    generation_extraction_prompt = importlib.import_module(generation_extraction_prompt_name).extraction_prompt
    evaluation_extraction_prompt = importlib.import_module(evaluation_extraction_prompt_name).extraction_prompt

    api_dir = args.api_dir
    if args.ablation != 'full':
        api_description = open(os.path.join(api_dir, f"{args.ablation}_api_description.py"), 'r').read()
    else:
        api_description = open(os.path.join(api_dir, "api_description.py"), 'r').read()

    kwargs = {}
    if args.action == "req_outer_loop":
        kwargs = {'req_outer_loop': args.max_outer_iterations}

    agent = ReactAgent(action_type="func", max_inner_iterations=args.max_inner_iterations, max_outer_iterations = args.max_outer_iterations, max_retries = args.max_retries,
                       prompt_module=prompt_module, generation_extraction_prompt=generation_extraction_prompt, evaluation_extraction_prompt=evaluation_extraction_prompt, 
                       api_description=api_description, react_llm_name=args.model_name, temperature=args.temperature, evaluation_threshold = args.evaluation_threshold,
                       kwargs=kwargs)


    data_query = pd.read_csv(os.path.join(args.data_dir, 'topk_test_set.csv'), sep='\t', dtype=str)

#    data_query = data_query[data_query['Entity_Name1'] == 'Amino Acids']
#    query = data_query[data_query['Entity_Name2'] == 'Hypoglycemia']
#    query.drop(['Relation'], axis=1).reset_index()
#    query = query.iloc[0]
#    print(query)
#    gt_answer = 'treat'

#    data_query = data_query[data_query['Entity_Name1'] == 'Antimony']
#    query = data_query[data_query['Entity_Name2'] == 'Diabetic Retinopathy']
#    query.drop(['Relation'], axis=1).reset_index()
#    query = query.iloc[0]
#    print(query)
#    gt_answer = 'cause'

    all_answers = {}
    correct_answers = []
    total_correct = 0
    correct_per_round = []

    for curr_round in range(args.rounds):
        print(f"Round {curr_round + 1}")
        # make output directory
        curr_round_output_dir = os.path.join(setting_output_dir, f"round{curr_round + 1}")
        if not os.path.exists(curr_round_output_dir):
            os.makedirs(curr_round_output_dir)

        count_current = 0
        # run the agent
        for query_id, row in tqdm(data_query.iterrows(), total=len(data_query)):

            # check if the output file directory exists
            output_file_dir = os.path.join(curr_round_output_dir, f'{query_id}.json')
            result = [{}]


            gt_answer = row['Relation']

            query = row.drop(['Relation'])
            print(query)
            end_state, outer_iterations, inner_iterations, answer, answer_info, ext_prompt, ext_request, scratchpad, json_log, sys_prompt = agent.run(query)

            tmp_answer = ''
            parsed_dict = json.loads(answer)
            tmp_answer = parsed_dict['Relation']

            if tmp_answer == gt_answer:
                count_current += 1
                correct_answers.append(query_id)
            all_answers.setdefault(query_id, []).append(answer)

            result[-1]['query'] = query.to_json()
            result[-1]['answer'] = answer
            result[-1]['gt_answer'] = gt_answer
            result[-1]['end_state'] = end_state
            #result[-1]['evaluation_score'] = evaluation_score
            result[-1]['outer_iterations'] = outer_iterations
            result[-1]['inner_iterations'] = inner_iterations
            result[-1]['answer_info'] = answer_info
            result[-1]['json_log'] = json_log
            result[-1]['sys_prompt'] = sys_prompt
            result[-1]['ext_prompt'] = ext_prompt
            result[-1]['ext_request'] = ext_request
            result[-1]['scratchpad'] = scratchpad

            # write to json file
            with open(output_file_dir, 'w') as f:
                json.dump(result, f, indent=4)


        total_correct += count_current
        correct_per_round.append(count_current)
