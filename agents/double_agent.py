import warnings

from langchain._api import LangChainDeprecationWarning
warnings.simplefilter("ignore", category=LangChainDeprecationWarning)

import tiktoken
from langchain.schema import (HumanMessage, SystemMessage)

from langchain_openai import ChatOpenAI
from openai import OpenAI
import requests
import re
import os
import io
import sys
import json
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

    parser.add_argument("--plan", type=str, default="double", choices=["double"], help="agent framework")
    parser.add_argument("--action", type=str, default="func", choices=["normal", "hide_threshold"], help="action type")
    parser.add_argument("--req_inner_loop", action="store_true", help="require number of inner iterations")
    parser.add_argument("--api", type=str, default="full", choices=["full", "kg", "articles"], help="api type")
    parser.add_argument("--max_inner_iterations", type=int, default=10, help="maximum inner iteration steps")
    parser.add_argument("--max_outer_iterations", type=int, default=10, help="maximum outer iteration steps")
    parser.add_argument("--max_retries", type=int, default=3, help="maximum retries of invalid actions")

    parser.add_argument("--output_dir", type=str, default="./../output")
    parser.add_argument("--data_dir", type=str, default="./../data/")
    parser.add_argument("--api_dir", type=str, default="./../APIs/")

    parser.add_argument("--alias", type=str, default="", help="alias for the output file")
    parser.add_argument('--server_port', type=str, default="http://localhost:3000/v1", help="vllm server port")

    args = parser.parse_args()
    if "http" not in args.server_port:
        args.server_port = f"http://localhost:{args.server_port}/v1/completions"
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
    def __init__(self, action_type: str, api_description: str, prompt_module, answer_extraction_prompt, max_inner_iterations: int, max_outer_iterations: int, max_retries: int, server_port: str,
                 process: str, max_execution_time: int = 15 * 60, react_llm_name: str = "gpt-4o-mini", temperature: float = 0.4, evaluation_threshold: int = 50) -> None:
        self.action_type = action_type
        if self.action_type == 'func':
            self.api_error_note = 'Please make sure your action is a valid and executable API call with correct arguments and no variable assignment, based on the API description, or JSON format with correct key-value pair(s) and no additional explanations.'
        elif self.action_type == 'block':
            self.api_error_note = "If you are collecting data with code, please make sure your action is a valid and executable block of code with correct syntax based on the API description, and use print() for outputs; If you are making the final forecast, please start the action immediately with 'Final Answer:' without enclosing within triple backticks, for example, 'Action: Final Answer: {}'"
        elif self.action_type == 'blocklib':
            self.api_error_note = "If you are collecting data with code, please make sure your action is a valid and executable block of code with correct syntax based on the API description and Python libraries, and use print() for outputs; If you are making the final forecast, please start the action immediately with 'Final Answer:' without enclosing within triple backticks, for example, 'Action: Final Answer: {}'"


        self.api_description = api_description
        self.scratchpad = ''
        self.end_state = ''
        self.json_log = []
        self.finished = False
        self.current_response = ''

        self.process = process
        self.evaluation_threshold = evaluation_threshold
        self.max_inner_iterations = max_inner_iterations
        self.max_outer_iterations = max_outer_iterations
        self.inner_iteration = 1
        self.outer_iteration = 1
        self.total_inner_iterations = 1
        self.n_retries = 0
        self.max_retries = max_retries
        self.max_execution_time = max_execution_time
        self.server_port = server_port

        self.llm_name = react_llm_name 
        self.prompt_module = prompt_module

        self.sys_prompt = prompt_module.sys_prompt
        self.agent_prompt = prompt_module.query_prompt
        self.extraction_prompt = answer_extraction_prompt
        self.performed_actions = {}
        
        self.current_observation = ''
        self.temperature = temperature

        self.stop_list = ['Thought:', 'Observation:', 'Action:']

        if 'gpt' in react_llm_name:
            self.max_token_length = 15000
            if 'gpt-4o-mini' in react_llm_name:
                self.max_token_length = 120000
            self.llm = ChatOpenAI(temperature=self.temperature, max_tokens=2048,
                                  model_name=react_llm_name, openai_api_key=OPENAI_API_KEY,
                                  stop=self.stop_list)

        elif 'mistral' in react_llm_name.lower():
            self.llm_name = 'mistralai/Mistral-7B-Instruct-v0.2'
            self.max_token_length = 8000
            self.gpu_memory_utilization = 0.7
            client = OpenAI(
                base_url=args.server_port
            )

            self.llm = client.chat.completions.create

            self.sample_params = { "temperature":self.temperature,
                                                "max_tokens":2048,
                                                "stop":self.stop_list,
                                                "include_stop_str_in_output":False}

        elif 'llama' in react_llm_name.lower():
            self.llm_name = 'meta-llama/Meta-Llama-3.1-8B-Instruct'
            self.max_token_length = 32000
            self.gpu_memory_utilization = 0.9

            client = OpenAI(
                base_url=args.server_port
            )

            self.llm = client.chat.completions.create
            self.sample_params = { "temperature":self.temperature,
                                                "max_tokens":2048,
                                                "stop":self.stop_list,
                                                "include_stop_str_in_output":False}
 

        self.enc = tiktoken.encoding_for_model("gpt-4o-mini")

        self.answer_extractor = ChatOpenAI(temperature=0.2,
                     max_tokens=2048,
                     model_name="gpt-4o-mini",
                     openai_api_key=OPENAI_API_KEY)

        self.reset_agent()


    def run(self, query_info, code_start_time):
        self.query_info = query_info

        sys_prompt = self._build_sys_prompt()

        while True:
            if not self.finished:
                code_elapsed_time = time.time() - code_start_time

                if code_elapsed_time > self.max_execution_time:
                    self.finished = True
                    self.end_state = 'Execution Time Exceeded'
                    if self.process == 'Evaluation':
                        self.outer_iteration += 1

                if self.inner_iteration > self.max_inner_iterations:
                    self.finished = True
                    self.end_state = 'Max Inner Iterations Exceeded'
                    if self.process == 'Evaluation':
                        self.outer_iteration += 1

                if self.outer_iteration > self.max_outer_iterations:
                    self.finished = True
                    self.end_state = 'Max Outer Iterations Exceeded'

                if len(self.enc.encode(sys_prompt + self._build_agent_prompt())) > self.max_token_length:
                    self.truncate_scratchpad()
        
            if not self.finished:
                self.step()
            else:
                self.extract_answer()
                current_output = {}
                current_output['current_response'] = self.current_response
                current_output['total_inner_iterations'] = self.total_inner_iterations
                current_output['outer_iteration'] = self.outer_iteration
                current_output['end_state'] = self.end_state
                return current_output

    def extract_answer(self):

        print(orange(f'\n===\nExtracting {self.process} answer...'))

        if len(self.enc.encode(self._build_sys_prompt() + self._build_agent_prompt())) > self.max_token_length:
            self.truncate_scratchpad()

        entity_type1 = get_entity_type(self.query_info['Entity1'])
        entity_type2 = get_entity_type(self.query_info['Entity2'])
#        entity_type1 = "disease"
#        entity_type2 = "snp"

        ext_prompt = self.extraction_prompt.format(
            entity1_name=self.query_info['Entity_Name1'],
            entity1_type=entity_type1,
            entity2_name=self.query_info['Entity_Name2'],
            entity2_type=entity_type2,
            extracted_info=self.scratchpad,
            proposed_hypothesis=self.current_response
        )

        retries = 3
        answer = ''
        while retries > 0:
            ext_request = self.answer_extractor.invoke([SystemMessage(content=ext_prompt)]).content
            print(orange('\nExtraction request:\n' + ext_request))
            answer = extract_and_verify_dictionary(ext_request)
            if len(answer) > 0: break
            retries -= 1

        print(orange('\nExtracted Answer/Evaluation:\n' + (answer if len(answer) > 0 else 'No Answer Extracted.')))
        if retries == 0:
            answer = {"Relation": "No Answer Extracted.", "Hypothesis Description": "No Answer Extracted."}

        self.current_response = answer


    def _build_sys_prompt(self):
        return self.sys_prompt.format(
            api_description = self.api_description,
            evaluation_threshold = self.evaluation_threshold,
            max_inner_iterations = self.max_inner_iterations,
            max_outer_iterations = self.max_outer_iterations,
            max_retries=self.max_retries
        )


    def _build_agent_prompt(self):
        entity_type1 = get_entity_type(self.query_info['Entity1'])
        entity_type2 = get_entity_type(self.query_info['Entity2'])
#        entity_type1 = "disease"
#        entity_type2 = "snp"
        
        return self.agent_prompt.format(
            entity1_name=self.query_info['Entity_Name1'],
            entity1_type=entity_type1,
            entity2_name=self.query_info['Entity_Name2'],
            entity2_type=entity_type2,
            current_proposal=self.current_response,
            scratchpad=self.scratchpad
        )


    def prompt_agent(self):
        trial = 0
        sys_prompt = self._build_sys_prompt()
        prompt = self._build_agent_prompt()
        if 'gpt' in self.llm_name:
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

        elif 'llama' in self.llm_name.lower() or 'mistral' in self.llm_name.lower():
            try:
                response = self.llm(model=self.llm_name,
                                    messages=[
                                    {"role": "system", "content": sys_prompt.strip(" \n")},
                                    {"role": "user", "content": prompt.strip(" \n")},
                                    {"role": "assistant", "content": self.scratchpad.strip(" \n")}
                                    ],
                                    temperature=self.sample_params['temperature'],
                                    max_tokens=self.sample_params['max_tokens'],
                                    stop=self.stop_list)
                return prompt, response.choices[0].message.content.strip(' \n')
            except Exception as e:
                print(red(f"Error: {e}"))
                return '', str(e)


    def update_agent(self, current_output):
        self.total_inner_iterations = current_output['total_inner_iterations']
        self.inner_iteration = 1
        self.outer_iteration = current_output['outer_iteration']
        self.finished = False
        self.end_state = ''

        self.current_response = current_output['current_response']
        self.current_observation = str(self.current_response)
#        print(yellow(f"\nObservation: " + self.current_observation))
        self.scratchpad += self.current_observation + '\n'
        if self.outer_iteration > 2:
            self.json_log[-1]['observation'] = self.current_observation


    def reset_agent(self) -> None:
        self.inner_iteration = 1
        self.outer_iteration = 1
        self.total_inner_iterations = 1
        self.n_retries = 0
        self.finished = False
        self.end_state = ''
        self.current_response = ''
        self.scratchpad = ''
        self.json_log = []
        self.current_observation = ''
        self.performed_actions = {}
        self.query_info = None


    def _extract_content(self, data):

        pattern = r"```(\w*)\n(.*)\n```"
        match = re.search(pattern, data, re.DOTALL)
        if match:
            return match.group(2)
        return data


    def truncate_scratchpad(self):

        if len(self.enc.encode(self._build_sys_prompt() + self._build_agent_prompt())) > self.max_token_length:

            system_prompt_tokens = len(self.enc.encode(self._build_sys_prompt()))
            scratchpad_tokens = self.enc.encode(self.scratchpad)
            
            excess_tokens = (system_prompt_tokens + len(scratchpad_tokens)) - self.max_token_length + 400
            truncated_scratchpad_tokens = scratchpad_tokens[excess_tokens:]
                
            self.scratchpad = self.enc.decode(truncated_scratchpad_tokens)


    def step(self) -> None:

        self.json_log.append({"inner_iteration": self.inner_iteration,
                              "outer_iteration": self.outer_iteration,
                              "process": self.process,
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
                if self.process == 'Evaluation':
                    self.outer_iteration += 1
                return
        # self.json_log[-1]['thought_prompt'] = prompt
        self.scratchpad += ' ' + thought

        print(f'\n============\nStep {self.inner_iteration}:')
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
            if self.process == 'Evaluation':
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
            self.inner_iteration += 1
            self.total_inner_iterations += 1
            return
        else:
            self.scratchpad += ' ' + action


        # add action into json_log
        print(yellow(f"\nAction: " + action))
        self.json_log[-1]['action'] = action

        self.scratchpad += '\nObservation:'
        cur_action = self._extract_content(action)
        cur_action = cur_action.strip(" \n")

        try:
            cur_output = eval(cur_action)

            if(type(cur_output) == dict):
                if self.process == 'Generation':
                    if len(cur_output) == 2 and 'Relation' in cur_output and 'Hypothesis Description' in cur_output:

                        self.json_log[-1]['include_in_extraction'] = True
                        self.json_log[-1]['state'] = 'Propose Hypothesis'
                        self.n_retries = 0
                        self.inner_iteration += 1
                        self.total_inner_iterations += 1
                        self.end_state = 'Propose Hypothesis'
                        self.finished = True
                        return
                    else:
                        # this is bad action
                        raise Exception("The action does not follow the correct format for 'Propose Hypothesis'. Please make sure the action contains the correct JSON dictionary, without any additional code, comment, or explanation.")

                else:
                    if len(cur_output) == 3 and 'Evaluation Score' in cur_output and 'Is New' in cur_output and 'Feedback' in cur_output:


                        if cur_output['Is New'].lower() not in ['true', 'false']:
                            raise Exception("The value of key 'Is New' must be 'True' or 'False'. Please provide the correct JSON format output and assess the hypothesis")

                        if cur_output['Is New'].lower() == 'false':
                            cur_output['Feedback'] = "The proposed hypothesis has existed in the historical dataset. Please propose a new hypothesis in 'Generation' and evaluate in 'Evaluation'."
                            self.json_log[-1]['state'] = 'Existed Hypothesis'
                            self.end_state = 'Existed Hypothesis'

                        elif int(cur_output['Evaluation Score']) >= self.evaluation_threshold:
                            self.current_observation = str(cur_output)
                            print(yellow(f"\nObservation: " + self.current_observation))
                            self.scratchpad += self.current_observation + '\n'
                            self.json_log[-1]['observation'] = self.current_observation
                            self.json_log[-1]['state'] = 'Final Hypothesis'
                            self.end_state = 'Final Hypothesis'

                        else: 
                            self.json_log[-1]['state'] = 'Provide Assessment'

                        self.json_log[-1]['include_in_extraction'] = True
                        self.n_retries = 0
                        self.inner_iteration += 1
                        self.outer_iteration += 1
                        self.total_inner_iterations += 1
                        self.finished = True
                        return

                    else:
                        # this is bad action
                        raise Exception("The action does not follow the correct format for 'Provide Assessment'. Please make sure the action contains the correct JSON dictionary, without any additional code, comment, or explanation.")

            else:
                
                self.performed_actions[action] = self.performed_actions.get(action, 0) + 1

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
                self.end_state = 'Invalid Action'
                if self.process == 'Evaluation':
                    self.outer_iteration += 1
                self.inner_iteration += 1
                self.total_inner_iterations += 1
                return
            else:
                print(red(f"\nObservation: Illegal action: {e}. {self.api_error_note}"))
                self.json_log[-1]['state'] = f'Invalid action: {e}'
                self.current_observation = f"Invalid action: {e}. {self.api_error_note}"
                self.json_log[-1]['observation'] = self.current_observation
                self.json_log[-1]['include_in_extraction'] = False
                self.scratchpad += self.current_observation + '\n'
                self.inner_iteration += 1
                self.total_inner_iterations += 1
                return

def extract_final_answer(generator, extractor, extraction_prompt):

    print(orange('\n===\nExtracting final answer...'))

    # NOTE: will just extract based on the generator history 

    generator.truncate_scratchpad()

    entity_type1 = get_entity_type(generator.query_info['Entity1'])
    entity_type2 = get_entity_type(generator.query_info['Entity2'])
#    entity_type1 = "disease"
#    entity_type2 = "snp"

    query_info = generator.query_info
    ext_prompt = extraction_prompt.format(
        entity1_name=query_info['Entity_Name1'],
        entity1_type=entity_type1,
        entity2_name=query_info['Entity_Name2'],
        entity2_type=entity_type2,
        extracted_info=generator.scratchpad,
        evaluation_threshold=generator.evaluation_threshold
    )

    retries = 3
    while retries > 0:
        ext_request = extractor.invoke([SystemMessage(content=ext_prompt)]).content
        print(orange('\nExtraction request:\n' + ext_request))
        answer = extract_and_verify_dictionary(ext_request)
        if len(answer) > 0: break
        retries -= 1

    print(orange('\nFinal Answer:\n' + (answer if len(answer) > 0 else 'No Answer Extracted.')))
    if retries == 0:
        answer = {"Relation": "No Answer Extracted.", "Hypothesis Description": "No Answer Extracted."}
            

    return answer, ext_prompt, ext_request


def extract_final_statistics(generator, evaluator):

    # NOTE: Collect Generation Info
    final_info = {'APIs': {}, 'Generation': {}, 'Evaluation': {}}

    generator_log, evaluator_log = generator.json_log, evaluator.json_log

    generation_steps, evaluation_steps = [], []
    counting_generation = True
    outer_iteration = 1

    generation_count = 0
    for step in range(len(generator_log)):
        if generator_log[step]['include_in_extraction']:
            if outer_iteration != generator_log[step]['outer_iteration']:
                generation_steps.append(generation_count)
                generation_count = 0
                outer_iteration += 1
            generation_count += 1

            if generator_log[step]['state'] == 'Valid Action':
                cur_action = generator_log[step]['action']
                start_idx = cur_action.find("get_") if "get_" in cur_action else cur_action.find("browse_")
                if start_idx == -1: raise Exception("there is a bug here. I cannot get the correct starting index for API calls")
                end_idx = cur_action.find("(", start_idx)
                api_choice = cur_action[start_idx:end_idx]
                final_info['APIs'][api_choice] = final_info['APIs'].get(api_choice, 0) + 1
                api_used = final_info['Generation'].get('api_used', {})
                api_used.setdefault(api_choice, {})
                api_used[api_choice]['count'] = api_used[api_choice].get('count', 0) + 1
                process_iter = 'Generation ' + str(generator_log[step]['outer_iteration'])
                api_used[api_choice].setdefault('process', []).append(process_iter)
                final_info['Generation']['api_used'] = api_used

    
    evaluation_count = 0
    outer_iteration = 1
    for step in range(len(evaluator_log)):
        if evaluator_log[step]['include_in_extraction']:
            if outer_iteration != evaluator_log[step]['outer_iteration']:
                evaluation_steps.append(evaluation_count)
                evaluation_count = 0
                outer_iteration += 1
            evaluation_count += 1

            if evaluator_log[step]['state'] == 'Valid Action':
                cur_action = evaluator_log[step]['action']
                start_idx = cur_action.find("get_") if "get_" in cur_action else cur_action.find("browse_")
                if start_idx == -1: raise Exception("there is a bug here. I cannot get the correct starting index for API calls")
                end_idx = cur_action.find("(", start_idx)
                api_choice = cur_action[start_idx:end_idx]
                final_info['APIs'][api_choice] = final_info['APIs'].get(api_choice, 0) + 1
                api_used = final_info['Evaluation'].get('api_used', {})
                api_used.setdefault(api_choice, {})
                api_used[api_choice]['count'] = api_used[api_choice].get('count', 0) + 1
                process_iter = 'Evaluation ' + str(evaluator_log[step]['outer_iteration'])
                api_used[api_choice].setdefault('process', []).append(process_iter)
                final_info['Evaluation']['api_used'] = api_used

    if generation_count != 0: generation_steps.append(generation_count)
    if evaluation_count != 0: evaluation_steps.append(evaluation_count)

    final_info['Generation'].update({'total': sum(generation_steps), 'steps': generation_steps, 'mean': float(np.mean(generation_steps)) if generation_steps else None, 'std': float(np.std(generation_steps)) if generation_steps else None})
    final_info['Evaluation'].update({'total': sum(evaluation_steps), 'steps': evaluation_steps, 'mean': float(np.mean(evaluation_steps)) if evaluation_steps else None, 'std': float(np.std(evaluation_steps)) if evaluation_steps else None})

    return final_info


def extract_and_verify_dictionary(input_string):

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


def run_agent(generator, evaluator, extractor, extraction_prompt, query_info):

    generator.reset_agent()
    evaluator.reset_agent()

    in_generation = True
    code_start_time = time.time()

    while True:

        if in_generation: 
            current_output = generator.run(query_info, code_start_time)
            in_generation = False
            evaluator.update_agent(current_output) 

        else:
            current_output = evaluator.run(query_info, code_start_time)
            in_generation = True
            generator.update_agent(current_output)

        if current_output['end_state'] in ['Final Hypothesis', 'Max Outer Iterations Exceeded', 'Execution Time Exceeded'] or 'OpenAI Error' in current_output['end_state']:
            break
        print(orange(f"\n==========\n\nSwitching To {'Generator' if in_generation else 'Evaluator'}..."))


    answer, ext_prompt, ext_request = extract_final_answer(generator, extractor, extraction_prompt)
    final_info = extract_final_statistics(generator, evaluator)

    answer_dict = {}

    answer_dict['query'] = ''
    answer_dict['answer'] = answer
    answer_dict['gt_answer'] = ''
    answer_dict['end_state'] = evaluator.end_state
    #answer_dict['evaluation_score'] = evaluator.evaluation_score
    answer_dict['inner_iterations'] = evaluator.total_inner_iterations - 1
    answer_dict['outer_iterations'] = evaluator.outer_iteration - 1
    answer_dict['answer_info'] = final_info
    answer_dict['generator_log'] = generator.json_log
    answer_dict['generator_scratchpad'] = generator.scratchpad
    answer_dict['evaluator_log'] = evaluator.json_log
    answer_dict['evaluator_scratchpad'] = evaluator.scratchpad
    answer_dict['ext_prompt'] = ext_prompt
    answer_dict['ext_request'] = ext_request

    return answer_dict


if __name__ == '__main__':
    args = getargs()
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    setting_output_dir = os.path.join(args.output_dir, args.dataset, args.model_name, "maxinner{}-maxouter{}-{}-{}-{}-temp{}".format(args.max_inner_iterations, args.max_outer_iterations, args.plan, args.evaluation_threshold, args.api, args.temperature))
    if args.action == "hide_threshold":
        setting_output_dir = setting_output_dir + "-" + "hide"
    print(setting_output_dir)

    if args.alias != "":
        setting_output_dir = setting_output_dir + '-' + args.alias
    timestamp = datetime.datetime.now().strftime("%m%d")
    timestamp2 = datetime.datetime.now().strftime("%H-%M-%S")
    setting_output_dir = os.path.join(setting_output_dir, timestamp, timestamp2)

    if args.action == "hide_threshold":
        generator_prompt_module_name = 'generator_agent_no_threshold_prompt'
        evaluator_prompt_module_name = 'evaluator_agent_no_threshold_prompt'
    else:
        generator_prompt_module_name = 'generator_agent_prompt'
        evaluator_prompt_module_name = 'evaluator_agent_prompt'

    if args.req_inner_loop:
        generator_prompt_module_name = 'generator_agent_req_inner_loop_prompt'

    if ('llama' in args.model_name.lower()) or ('mistral' in args.model_name.lower()):
        generator_prompt_module_name += '_open'
        evaluator_prompt_module_name += '_open'
    print(generator_prompt_module_name)
    print(evaluator_prompt_module_name)
    generator_prompt_module = importlib.import_module(generator_prompt_module_name)
    evaluator_prompt_module = importlib.import_module(evaluator_prompt_module_name)

    generation_extraction_prompt_name = 'generation_extraction_prompt'
    evaluation_extraction_prompt_name = 'evaluation_extraction_prompt'
    generation_extraction_prompt = importlib.import_module(generation_extraction_prompt_name).extraction_prompt
    evaluation_extraction_prompt = importlib.import_module(evaluation_extraction_prompt_name).extraction_prompt

    api_dir = args.api_dir

    api_description = open(os.path.join(api_dir, "api_description.py"), 'r').read()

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

    
    generator = ReactAgent(action_type='func', api_description=api_description, prompt_module=generator_prompt_module, answer_extraction_prompt=generation_extraction_prompt, max_inner_iterations=args.max_inner_iterations, max_outer_iterations=args.max_outer_iterations,
                           max_retries=args.max_retries, process='Generation', max_execution_time=max_execution_time, react_llm_name=args.model_name, temperature=args.temperature, evaluation_threshold=args.evaluation_threshold, server_port=args.server_port)

    evaluator = ReactAgent(action_type='func', api_description=api_description, prompt_module=evaluator_prompt_module, answer_extraction_prompt=evaluation_extraction_prompt, max_inner_iterations=args.max_inner_iterations, max_outer_iterations=args.max_outer_iterations,
                           max_retries=args.max_retries, process='Evaluation', max_execution_time=max_execution_time, react_llm_name=args.model_name, temperature=args.temperature, evaluation_threshold=args.evaluation_threshold, server_port=args.server_port)

    extractor = ChatOpenAI(temperature=0.2, max_tokens=2048, model_name="gpt-4o-mini", openai_api_key=OPENAI_API_KEY)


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

            query_answer_dict = run_agent(generator=generator, evaluator=evaluator, extractor=extractor, extraction_prompt=generation_extraction_prompt, query_info=query)

            answer = json.loads(query_answer_dict['answer'])['Relation']
            if answer == gt_answer:
                count_current += 1
                correct_answers.append(query_id)
            all_answers.setdefault(query_id, []).append(answer)

            query_answer_dict['query'] = query.to_json()
            query_answer_dict['gt_answer'] = gt_answer
            result[-1] = query_answer_dict

            # write to json file
            with open(output_file_dir, 'w') as f:
                json.dump(result, f, indent=4)


        total_correct += count_current
        correct_per_round.append(count_current)
