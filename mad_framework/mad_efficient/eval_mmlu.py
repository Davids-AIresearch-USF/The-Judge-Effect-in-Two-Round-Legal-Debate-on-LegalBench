import json
import glob
import os
import random
import math
import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import accuracy_score
from itertools import product



# GET MEAN CONFIDENCE ONLY CALCULATES LAST ROUND. MAYBE ALL ROUNDS BETTER!!!



random.seed(42)


def open_json(file_name):
    # Load the JSON
    with open(file_name, "r") as f:
        data = json.load(f)
    return data


def check_majority(answers, valid_answers):
    """
    True if a majority exists among valid answers.
    Empty or invalid answers are ignored in the numerator 
    but still count in the denominator.
    """
    total_votes = len(answers)
    filtered = [a for a in answers if a in valid_answers]
    if not filtered:
        return False

    counts = Counter(filtered)
    most_common_count = counts.most_common(1)[0][1]

    return most_common_count > (total_votes / 2)



def check_consensus(answers, valid_answers):
    """
    Returns True if all answers are identical, False otherwise.
    """
    filtered = [a for a in answers if a in valid_answers]

    if not filtered:
        return False
    if len(filtered) != len(answers):
        return False
    
    return len(set(filtered)) == 1


def check_entropy(answers, valid_answers, k):
    """
    Calculate Shannon entropy from categorical responses.
    
    answers: list of categorical answers (e.g., ["A", "B", "A"])
    valid_answers: list of all possible options (e.g., ["A","B","C","D"])
    """
    max_ent = np.log2(len(valid_answers))
    threshold = max_ent * (1 - np.exp(-k * len(answers)))  # scales with agents
    
    agents = []
    for ans in answers:
        onehot = [0] * len(valid_answers)
        if ans in valid_answers:
            onehot[valid_answers.index(ans)] = 1
        agents.append(onehot)

    agents = np.array(agents)
    
    # Compute average probabilities per option
    probs = np.mean(agents, axis=0)
    # Normalize if sum > 0, otherwise treat as uniform
    total = np.sum(probs)
    if total > 0:
        probs = probs / total
    else:
        probs = np.ones(len(probs)) / len(probs)
    # Shannon entropy
    entropy = -np.sum([p * np.log2(p) for p in probs if p > 0])
    
    return entropy < threshold


def likert_to_probs(answers, confidences, valid_answers):
    """
    Convert lists of answers and Likert confidences to probability distributions.
    Confidence 1 → uniform, Confidence 5 → one-hot.
    If answer is not in valid_answers or confidence invalid, treat as None → uniform.
    """
    n = len(valid_answers)
    all_probs = []

    for choice, confidence in zip(answers, confidences):
        # Treat invalid choice or confidence as None
        if (choice not in valid_answers) or (confidence not in [1,2,3,4,5]):
            choice = None
            confidence = None

        # Uniform distribution for None values
        if choice is None or confidence is None:
            probs = np.ones(n) / n
            all_probs.append(probs)
            continue

        # Normalize confidence to [0,1]
        c = (confidence - 1) / 4  # 1→0.0, 5→1.0

        # Uniform distribution
        probs = np.ones(n) / n

        # One-hot for chosen answer
        idx = valid_answers.index(choice)
        one_hot = np.zeros(n)
        one_hot[idx] = 1.0

        # Linear interpolation
        probs = (1 - c) * probs + c * one_hot
        all_probs.append(probs)

    return np.array(all_probs)


def check_neuman_entropy(answers, probs, valid_answers, k):
    """
    Confidence-weighted von Neumann entropy for probabilistic agent responses.
    Each agent provides a probability distribution over options (e.g., [0.7, 0.3]).
    
    Parameters
    ----------
    answers : list of str
        Agents' categorical stances (e.g., ["A", "B", "A"])
    probs : list of list of float
        Each agent's probability distribution (e.g., [[0.7, 0.3], [0.6, 0.4], ...])
    valid_answers : list of str
        All possible options (e.g., ["A", "B"])
    k : float
        Scaling factor for adaptive entropy threshold.
    
    Returns
    -------
    (bool)
        (terminate_flag, entropy, threshold)
    """
    n_agents = len(answers)
    n_options = len(valid_answers)    
    # Max possible entropy for n_options
    max_ent = np.log2(n_options)
    threshold = max_ent * (1 - np.exp(-k * n_agents))
    # Normalize each agent's probabilities to ensure sum=1
    probs = np.array([np.array(p) / np.sum(p) for p in probs])
    # Average "density matrix" (diagonal because purely classical)
    rho = np.diag(np.mean(probs, axis=0))
    # Von Neumann entropy S = -Tr(rho log2 rho)
    eigvals = np.linalg.eigvalsh(rho)
    entropy = -np.sum([v * np.log2(v) for v in eigvals if v > 0])
    
    return entropy < threshold



def check_confidence(results, valid_answers):

    # dictionary to collect confidences for each answer
    conf_tracker = {ans: [] for ans in valid_answers}

    for round_data in results.values():
        for agent_data in round_data.values():
            ans = agent_data.get('Answer')
            conf = agent_data.get('Confidence')
            if ans in conf_tracker and conf is not None:
                conf_tracker[ans].append(conf)

    # compute mean confidence per answer
    mean_conf = {ans: (np.mean(vals) if vals else 0) for ans, vals in conf_tracker.items()}

    max_mean = max(mean_conf.values())

    # candidates with this max mean
    candidates = [k for k, v in mean_conf.items() if v == max_mean]


    # Use only last rounds outputs after termination:
    last_key = list(results.keys())[-1]
    last_round_value = results[last_key]

    if len(candidates) == 0:
        selected_best = random.choice(valid_answers)
    elif len(candidates) == 1:
        selected_best = candidates[0]
    elif len(candidates) > 1:
        selected_best = random.choice(candidates)

    last_round_mean_conf = get_mean_confidence(last_round_value, selected_best)

    return selected_best, max_mean, last_round_mean_conf



def kl_divergence(P, Q, eps=1e-12):
    """Kullback–Leibler divergence"""
    return sum(p * math.log((p+eps)/(q+eps)) for p,q in zip(P,Q) if p > 0)

def js_divergence(P, Q):
    """Jensen–Shannon divergence"""
    M = [(p+q)/2 for p,q in zip(P,Q)]
    return 0.5 * kl_divergence(P, M) + 0.5 * kl_divergence(Q, M)


def check_divergence_threshold(answers, valid_answers, method, threshold):
    """
    Convert answers into a probability distribution, compute KL or JS divergence 
    vs neutral distribution using external functions, and return True if divergence 
    exceeds threshold.

    answers: list of categorical answers (e.g., ["A", "B", "A"])
    valid_answers: list of all possible options (e.g., ["A","B","C","D"])
    method: "kl" or "js"
    threshold: numeric threshold
    """
    counts = [answers.count(option) for option in valid_answers]
    total = sum(counts)
    if total == 0:
        P = [1/len(valid_answers)] * len(valid_answers)
    else:
        P = [c/total for c in counts]
    # Neutral prior:
    Q = [1/len(valid_answers)] * len(valid_answers)
    # Compute divergence:
    if method.lower() == "kl":
        div = kl_divergence(P, Q)
    elif method.lower() == "js":
        div = js_divergence(P, Q)
    else:
        raise ValueError("method must be 'kl' or 'js'")

    return div > threshold



def get_mean_confidence(agent_dict, selected_answer):
    # Get confidences of agents who selected the chosen answer
    confidences = [v['Confidence'] for v in agent_dict.values() if v['Answer'] == selected_answer]
    confidences = [v for v in confidences if v is not None]
    mean_confidence = sum(confidences) / len(confidences) if confidences else 0
    return mean_confidence


def long_final_answer(agent_dict, valid_answers):

    # Count answers
    answers = [v["Answer"] for v in agent_dict.values() if v["Answer"] in valid_answers]

    if answers == []:
        mean_confidence = 0
        return random.choice(valid_answers), mean_confidence
    counts = Counter(answers)
    max_count = max(counts.values())
    # Get candidates with max count
    candidates = [ans for ans, cnt in counts.items() if cnt == max_count]
    if len(candidates) == 1:
        mean_confidence = get_mean_confidence(agent_dict, candidates[0])
        return candidates[0], mean_confidence
    # If tie, pick by highest confidence
    conf_sums = {cand: sum(v["Confidence"] for v in agent_dict.values() if v["Answer"] == cand and v["Confidence"] is not None)
                 for cand in candidates}
    max_conf = max(conf_sums.values())
    best = [ans for ans, conf in conf_sums.items() if conf == max_conf]
    # If still tie, choose random
    selected_best = random.choice(best)
    mean_confidence = get_mean_confidence(agent_dict, selected_best)

    return selected_best, mean_confidence


def parse_with_termination(data, valid_answers, termination="long"):
    
    label = data['label']
    results={}
    gen_token = 0
    for round_name, agents in data.items():

        if round_name == "label":   # skip the label key
            continue

        results[round_name] = {}
        for agent_name, agent_data in agents.items():
            output_text = agent_data["output"]    
            gen_token = gen_token + agent_data["generated_token"] 
            # total toke number already summed up in each query:
            total_token = agent_data["prompt_token"]
            # Extract "Answer" and "Confidence"
            answer = None
            confidence = None

            for part in output_text.split("\n"):
                if "Answer:" in part:
                    answer = part.split("Answer:")[-1].split(";")[0].strip()
                elif "swer:" in part:
                    answer = part.split("swer:")[-1].split(";")[0].strip()

                if "Confidence:" in part:
                    match = re.search(r'Confidence:\s*([1-5]+)', part)
                    if match:
                        confidence = match.group(1)
                    else:
                        confidence = None            

            results[round_name][agent_name] = {
                "Answer": answer,
                "Confidence": int(confidence) if confidence else None
            }

        answers = [vals["Answer"] for agent, vals in results[round_name].items()]
        confis = [vals["Confidence"] for agent, vals in results[round_name].items()]

        if termination == "consensus" and check_consensus(answers, valid_answers=valid_answers):
            break
        elif termination == "majority" and check_majority(answers, valid_answers=valid_answers):
            break
        elif termination == "entropy" and check_entropy(answers, valid_answers=valid_answers, k=0.47):  #check 0.25 and 0.08, 0.35
            break
        elif termination == "neuman":
            answer_probs = likert_to_probs(answers, confis, valid_answers)
            if check_neuman_entropy(answers, answer_probs, valid_answers=valid_answers, k=0.32):
                break


    # Use only last rounds outputs after termination:
    last_key = list(results.keys())[-1]
    last_round_value = results[last_key]

    prediction, mean_conf = long_final_answer(last_round_value, valid_answers=valid_answers)

    if termination == "confidence":
        prediction, overall_mean, mean_conf = check_confidence(results, valid_answers=valid_answers)
    
    last_round = int(last_key.split()[-1])

    return prediction, mean_conf, label, gen_token, total_token, last_round


def iterate_over_files(folder="results"):
    """
    Returns list of all JSON files in the given folder
    """
    pattern = os.path.join(folder, "*.json")
    return sorted(glob.glob(pattern))


def calculate_accuracy(preds, labels):
    return accuracy_score(labels, preds) * 100



def eval_outputs(parameters, valid_answers, base_folder="results"):

    results_list = []
    terminations = ["majority", "entropy", "neuman", "consensus", "long", "confidence"]

    # Iterate over all combinations of parameters
    for dataset, agent, model, method in product(parameters["dataset"],
                                        parameters["num_agents"],
                                        parameters["model"],
                                        parameters["method"]):

        # Automatically pick valid answers for this dataset
        if dataset not in valid_answers_dict:
            print(f"⚠️ Warning: No valid answers defined for dataset '{dataset}' — skipping.")
            continue
        valid_answers = valid_answers_dict[dataset]

        # Store intermediate results for averaging
        aggregated = {term: {"acc": [], "gen": [], "tot": [], "round": [], "conf": []} for term in terminations}

        # Loop through all runs
        for run in [0, 1, 2, 3, 4]:

            if dataset == "cuad":
                folder_path = f"../mad_cuad/{base_folder}/{dataset}_{method}_cot_{model}_agents_{agent}_run_{run}"
            else:
                folder_path = f"{base_folder}/{dataset}_{method}_cot_{model}_agents_{agent}_run_{run}"
            if not os.path.exists(folder_path):
                print(f"⚠️ Skipping missing folder: {folder_path}")
                continue

            debate_files = iterate_over_files(folder=folder_path)

            if not debate_files:
                print(f"⚠️ No JSON files in: {folder_path}")
                continue

            # Initialize storage per termination
            preds, gens, tots, rounds, confs, labels = ({t: [] for t in terminations}, {t: [] for t in terminations}, 
                                                 {t: [] for t in terminations}, {t: [] for t in terminations}, 
                                                 {t: [] for t in terminations}, []
                                                 )

            # Iterate over all files
            for filename in debate_files:
                outputs = open_json(filename)
                for term in terminations:
                    prediction, mean_conf, label, gen_token, total_token, term_round = parse_with_termination(
                        outputs,
                        valid_answers=valid_answers,
                        termination=term,
                    )
                    preds[term].append(prediction)
                    gens[term].append(gen_token)
                    tots[term].append(total_token)
                    rounds[term].append(term_round)
                    confs[term].append(mean_conf)
                labels.append(label)

            # Compute accuracy per termination type
            for term in terminations:
                if len(preds[term]) == 0:
                    continue
                acc = calculate_accuracy(preds[term], labels)
                gen_sum = sum(gens[term])
                tot_sum = sum(tots[term])
                mean_round = sum(rounds[term]) / len(rounds[term])
                mean_all_confs = sum(confs[term]) / len(confs[term])

                aggregated[term]["acc"].append(acc)
                aggregated[term]["gen"].append(gen_sum)
                aggregated[term]["tot"].append(tot_sum)
                aggregated[term]["round"].append(mean_round)
                aggregated[term]["conf"].append(mean_all_confs)


        # Compute mean over all runs
        for term in terminations:
            if len(aggregated[term]["acc"]) == 0:
                continue
            results_list.append({
                "dataset": dataset,
                "method": method,
                "model": model,
                "agent": agent,
                "termination": term,
                "mean_accuracy": sum(aggregated[term]["acc"]) / len(aggregated[term]["acc"]),
                "mean_generated_tokens": sum(aggregated[term]["gen"]) / len(aggregated[term]["gen"]),
                "mean_prompt_tokens": sum(aggregated[term]["tot"]) / len(aggregated[term]["tot"]),
                "mean_rounds": sum(aggregated[term]["round"]) / len(aggregated[term]["round"]),
                "mean_confs": sum(aggregated[term]["conf"]) / len(aggregated[term]["conf"]),
            })

    df_results = pd.DataFrame(results_list)
    return df_results



def parse_with_entropy_termination(data, valid_answers, k, termination):
    """
    Parse multi-agent outputs until entropy termination with a given k threshold.
    
    Returns:
        prediction, label, generated tokens, total tokens, termination_name
    """
    label = data['label']
    results = {}
    gen_token = 0
    total_token = 0
    termination_label = f"entropy_k_{k:.2f}"  # termination name

    for round_name, agents in data.items():
        if round_name == "label":
            continue

        round_results = {}
        for agent_name, agent_data in agents.items():
            output_text = agent_data["output"]
            gen_token += agent_data["generated_token"]
            total_token = agent_data["prompt_token"]

            answer = None
            confidence = None
            for part in output_text.split("\n"):
                if "Answer:" in part:
                    answer = part.split("Answer:")[-1].split(";")[0].strip()
                elif "swer:" in part:
                    answer = part.split("swer:")[-1].split(";")[0].strip()
                if "Confidence:" in part:
                    match = re.search(r'Confidence:\s*([1-5]+)', part)
                    confidence = match.group(1) if match else None

            round_results[agent_name] = {
                "Answer": answer,
                "Confidence": int(confidence) if confidence else None
            }

        results[round_name] = round_results

        # Check entropy termination:
        answers = [vals["Answer"] for vals in round_results.values()]
        if termination=="entropy" and check_entropy(answers, valid_answers, k=k): # best for 0.25
        # if check_divergence_threshold(answers, valid_answers, method="js", threshold=k): #method: 'js'(k=0.0) or 'kl(0.03)'.
            break  # Stop at first round satisfying entropy

        # Check von Neuman entropy termination:
        if termination=="neuman":
            confis = [vals["Answer"] for vals in round_results.values()]
            answer_probs = likert_to_probs(answers, confis, valid_answers)
            if check_neuman_entropy(answers, answer_probs, valid_answers, k=k):
                break


    last_round = results[list(results.keys())[-1]]
    prediction, mean_conf = long_final_answer(last_round, valid_answers)

    return prediction, mean_conf, label, gen_token, total_token, termination_label



def eval_entropy(parameters, valid_answers_dict, termination, entropy_values=None, base_folder="results"):
    """
    Evaluate outputs only for entropy termination with multiple k values.
    Computes mean metrics over 5 runs.
    """
    if entropy_values is None:
        entropy_values = [round(x * 0.01, 2) for x in range(0, 61)]


    results_list = []

    for dataset, agent, model, method in product(
        parameters["dataset"],
        parameters["num_agents"],
        parameters["model"],
        parameters["method"]
    ):

        if dataset not in valid_answers_dict:
            print(f"⚠️ Warning: No valid answers defined for dataset '{dataset}' — skipping.")
            continue
        valid_answers = valid_answers_dict[dataset]

        # Aggregate over runs for each k
        aggregated = {k: {"acc": [], "gen": [], "tot": []} for k in entropy_values}

        for run in [0,1,2,3,4]:
            model_filename = model.replace("/", "_").replace(":", "_")

            if dataset == "cuad":
                folder_path = f"../mad_cuad/{base_folder}/{dataset}_{method}_cot_{model_filename}_agents_{agent}_run_{run}"
            else:
                folder_path = f"{base_folder}/{dataset}_{method}_cot_{model_filename}_agents_{agent}_run_{run}"
            if not os.path.exists(folder_path):
                print(f"⚠️ Skipping missing folder: {folder_path}")
                continue

            debate_files = iterate_over_files(folder=folder_path)
            if not debate_files:
                print(f"⚠️ No JSON files in: {folder_path}")
                continue

            for k in entropy_values:
                preds, gens, tots, labels = [], [], [], []

                for filename in debate_files:
                    outputs = open_json(filename)
                    prediction, mean_conf, label, gen_token, total_token, term_label = parse_with_entropy_termination(
                        outputs,
                        valid_answers=valid_answers,
                        k=k,
                        termination=termination,
                    )
                    preds.append(prediction)
                    gens.append(gen_token)
                    tots.append(total_token)
                    labels.append(label)

                if preds:
                    acc = accuracy_score(labels, preds) * 100
                    aggregated[k]["acc"].append(acc)
                    aggregated[k]["gen"].append(sum(gens))
                    aggregated[k]["tot"].append(sum(tots))

        # Compute mean over runs
        for k in entropy_values:
            if len(aggregated[k]["acc"]) == 0:
                continue
            results_list.append({
                "dataset": dataset,
                "method": method,
                "model": model,
                "agent": agent,
                "termination": f"entropy_k_{k:.2f}",
                "mean_accuracy": sum(aggregated[k]["acc"]) / len(aggregated[k]["acc"]),
                "mean_generated_tokens": sum(aggregated[k]["gen"]) / len(aggregated[k]["gen"]),
                "mean_prompt_tokens": sum(aggregated[k]["tot"]) / len(aggregated[k]["tot"]),
            })

    df_results = pd.DataFrame(results_list)
    return df_results



def get_best_threshold(df_results, order="mean_accuracy"):
    # Extract k value from 'termination' column (e.g., "entropy_k_0.15" → 0.15)
    df_results = df_results.copy()
    df_results["k"] = df_results["termination"].str.extract(r"entropy_k_(\d+\.\d+)").astype(float)
    # Compute mean metrics grouped by k
    grouped = (
        df_results.groupby("k", as_index=False)
        .agg({
            "mean_accuracy": "mean",
            "mean_generated_tokens": "mean",
            "mean_prompt_tokens": "mean"
        })
    )
    # Sort by mean_accuracy descending
    grouped = grouped.sort_values(by=order, ascending=False).reset_index(drop=True)

    return grouped



def agent_num_mean_accuracy_df(df):
    """
    Create a dictionary of DataFrames showing mean accuracy across 3, 5, and 7 agents
    for each (dataset, model, method, termination) combination.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain columns: ['dataset', 'model', 'method', 'termination', 'agent', 'mean_accuracy']

    Returns
    -------
    dict[str, pandas.DataFrame]
        A dictionary where each key is a dataset name and each value is a DataFrame with columns:
        ['dataset', 'model', 'method', 'termination', 'acc_3', 'acc_5', 'acc_7', 'mean_accuracy_3_5_7']
    """
    # Keep only 3, 5, and 7 agent rows
    df_subset = df[df["agent"].isin([3, 5, 7])]

    # Pivot to wide format
    pivot = df_subset.pivot_table(
        index=["dataset", "model", "method", "termination"],
        columns="agent",
        values="mean_accuracy",
    ).reset_index()

    # Clean column names
    pivot.columns.name = None
    pivot = pivot.rename(columns={3: "acc_3", 5: "acc_5", 7: "acc_7"})

    # Compute mean accuracy across 3, 5, and 7 agents
    pivot["mean_accuracy_3_5_7"] = pivot[["acc_3", "acc_5", "acc_7"]].mean(axis=1)

    # Sort by mean accuracy (descending)
    pivot = pivot.sort_values(by="mean_accuracy_3_5_7", ascending=False).reset_index(drop=True)

    # Split by dataset — return a dictionary of DataFrames
    dataset_dfs = {
        dataset: subset_df.reset_index(drop=True)
        for dataset, subset_df in pivot.groupby("dataset")
    }

    return dataset_dfs




valid_answers_dict = {'mmlu': ["A","B","C","D"],
                      'strategyqa': ["Yes", "No"],
                      'mmlupro': ["A","B","C","D","E","F","G","H","I","J"],
                      'cuad': ["Yes", "No"],}



parameters = {'dataset': ["mmlu", "mmlupro", "strategyqa", "cuad"],
              'method': ["standard",], # "efficient" "standard"
              'model': ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "gpt-5-mini-2025-08-07", "microsoft/Phi-4-mini-instruct"],
              'num_agents': [3,5,7],
              }


parameters["model"] = [
    model.replace("/", "_").replace(":", "_") for model in parameters["model"]
]

# Pandas options:
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.expand_frame_repr', False)


df = eval_outputs(parameters, valid_answers_dict)
print(df)


# print("### Entropy ###")
# df_entropy = eval_entropy(parameters, valid_answers_dict, termination="entropy")
# print(df_entropy)
# df_best_thresholds = get_best_threshold(df_entropy, order="mean_accuracy")
# print(df_best_thresholds.head())

# print("### Neuman ###")
# df_entropy = eval_entropy(parameters, valid_answers_dict, termination="neuman")
# print(df_entropy)
# df_best_thresholds = get_best_threshold(df_entropy, order="mean_accuracy")
# print(df_best_thresholds.head())



mean_agent_df = agent_num_mean_accuracy_df(df)
print(mean_agent_df["mmlu"])
print(mean_agent_df["strategyqa"])
print(mean_agent_df["mmlupro"])
print(mean_agent_df["cuad"])




# Get best threshold for Neuman