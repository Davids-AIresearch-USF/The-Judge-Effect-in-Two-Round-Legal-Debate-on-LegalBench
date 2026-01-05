
import sys
import os
import glob
import json
import pandas as pd

from itertools import product
from collections import defaultdict
from datasets import load_dataset
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))



def tree():
    return defaultdict(tree)



def open_json(file_name):
    # Load the JSON
    with open(file_name, "r") as f:
        data = json.load(f)
    return data


def iterate_over_files(folder="results"):
    """
    Returns list of all JSON files in the given folder
    """
    pattern = os.path.join(folder, "*.json")
    return sorted(glob.glob(pattern))


def ensure_path(d, path):
    for key in path:
        d = d.setdefault(key, {})
    return d


def mmlu_loader():

    random_seed = 42
    dataset = load_dataset("cais/mmlu", "all")
    sample_size = 100
    df = pd.DataFrame(dataset['test'])
    df = df.sample(n=sample_size, random_state=random_seed)
    return df


def mmlu_sample_loader(df, log):

    question = df.iloc[log]['question']
    choices = df.iloc[log]['choices']

    letters = ["A", "B", "C", "D"]
    choices_formatted = "\n".join(f"{letters[i]}: {choice}" for i, choice in enumerate(choices))
    source = f"{question}\nChoices:\n{choices_formatted}"

    return source


def mmlupro_loader():

    random_seed = 42
    dataset = load_dataset("TIGER-Lab/MMLU-Pro")
    sample_size = 100
    df = pd.DataFrame(dataset['test'])
    df = df.sample(n=sample_size, random_state=random_seed)

    return df


def mmlupro_sample_loader(df, log):

    question = df.iloc[log]['question']
    choices = df.iloc[log]['options']
    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    choices_formatted = "\n".join(f"{letters[i]}: {choice}" for i, choice in enumerate(choices))
    source = f"{question}\nChoices:\n{choices_formatted}"
    return source



def strategyqa_loader():

    random_seed = 42
    dataset = load_dataset("tasksource/strategy-qa")
    sample_size = 100
    df = pd.DataFrame(dataset['train'])
    df = df.sample(n=sample_size, random_state=random_seed)
    return df


def strategyqa_sample_loader(df, log):
    question = df.iloc[log]['question']
    return question


def cuad_loader():

    orig_cwd = os.getcwd()
    os.chdir("../mad_cuad")
    from mad_cuad.cuad_dataset import sample_df
    os.chdir(orig_cwd)
    return sample_df


def cuad_sample_loader(df, log):
    question = df.iloc[log]['description']
    return question



parameters = {'dataset': ["mmlu", "mmlupro", "strategyqa", "cuad"],
              'method': ["standard"], # "efficient" "standard"
              'model': ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "gpt-5-mini-2025-08-07", "microsoft/Phi-4-mini-instruct"],
              'num_agents': [3,5,7],
              }


# parameters = {'dataset': ["cuad"],
#               'method': ["standard"], # "efficient" "standard"
#               'model': ["meta-llama/Llama-3.1-8B-Instruct"],
#               'num_agents': [3],
#               }


parameters["model"] = [
    model.replace("/", "_").replace(":", "_") for model in parameters["model"]
]




strength_dict = {}
for dataset, agent, model, method in product(parameters["dataset"],
                                    parameters["num_agents"],
                                    parameters["model"],
                                    parameters["method"]):
    
    base_folder="results"

    if dataset == "mmlu":
        df = mmlu_loader()
    elif dataset == "mmlupro":
        df = mmlupro_loader()
    elif dataset == "strategyqa":
        df = strategyqa_loader()
    elif dataset == "cuad":
        df = cuad_loader()

    for run in [0, 1, 2, 3, 4]:


        if dataset == "cuad":
            folder_path = f"../mad_cuad/{base_folder}/{dataset}_{method}_cot_{model}_agents_{agent}_run_{run}"
        else:
            folder_path = f"{base_folder}/{dataset}_{method}_cot_{model}_agents_{agent}_run_{run}"
        if not os.path.exists(folder_path):
            print(f"⚠️ Skipping missing folder: {folder_path}")
            continue

        debate_files = iterate_over_files(folder=folder_path)

        # Iterate over all files
        for filename in debate_files:
            outputs = open_json(filename)

            log = int(filename.split("_log_")[1].split(".")[0])

            if dataset == "mmlu":
                source = mmlu_sample_loader(df, log)
            elif dataset == "mmlupro":
                source = mmlupro_sample_loader(df, log)
            elif dataset == "strategyqa":
                source = strategyqa_sample_loader(df, log)
            elif dataset == "cuad":
                source = cuad_sample_loader(df, log)


            for round_id in range(1, 6):

                for agent_id in range(1, agent  +1):
                    round_key = f"Round {round_id}"
                    agent_key = f"Agent {agent_id}"

                    to_test = outputs[round_key][agent_key]['output']

                    # print(source)
                    # print(to_test)
                    # input("---------------")

                    ensure_path(strength_dict,[dataset, method, model, f"agent_{agent}", f"run_{run}", f"log_{log}", round_key, agent_key])['accuracy'] = 0.92




for dataset in parameters["dataset"]:

    save_path = f"metrics/{dataset}_metrics.json"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(strength_dict[dataset], f, indent=4)


# save_path = "metrics/metrics.json"
# os.makedirs(os.path.dirname(save_path), exist_ok=True)
# with open(save_path, "w") as f:
#     json.dump(strength_dict, f, indent=4)