import sys
import os
import argparse
import json
import pandas as pd
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from datasets import load_dataset
from mad_framework.const import confidence_scale
from mad_framework.huggingface_lib import load_model, get_output
from mad_framework.openai_lib import get_gpt_output


argparser = argparse.ArgumentParser()

argparser.add_argument(
    "--model",
    type=str,
    default="meta-llama/Llama-3.2-1B-Instruct",
    help="Model name. Can be any ollama model.",
)

argparser.add_argument(
    "--dataset",
    type=str,
    help="Dataset name. Can be any of [mmlu, mmlupro, strategyqa, cuad]",
)

argparser.add_argument(
    "--run",
    type=int,
    default=1,
    help="Number of tests.",
)

argparser.add_argument(
    "--prompt_method",
    type=str,
    default="cot",
    help="Prompting method. Can be any of [cot, reflection].",
)


args = argparser.parse_args()
print(args)
assert args.prompt_method in ["cot"]
assert args.dataset in ["mmlu", "mmlupro", "cuad", "strategyqa"]



def get_prompting_method(method="cot"):
    if method == "cot":
        method_text = "Let's think step by step."
    elif method == "reflection":
        method_text = "Reflect on your reasoning and identify possible errors."
    return method_text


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

    system_text = f"""{confidence_scale}\nProvide a concise analysis explaining your reasoning in determining the correct answer. \
Finalize your answer with the choice you believe is most appropriate (A, B, C, or D) and provide your confidence level. Provide your decision in the following format:\n\
Answer: <A/B/C/D>; Confidence: <N>"""

    return df, system_text


def mmlu_sample_loader(df, log):

    sample = df.iloc[log]
    question = sample['question']
    subject = sample['subject']
    choices = sample['choices']
    answer = sample['answer']

    letters = ["A", "B", "C", "D"]
    choices_formatted = "\n".join(f"{letters[i]}: {choice}" for i, choice in enumerate(choices))
    correct_answer = letters[answer]

    subject = subject.replace("_"," ")

    prompting_method = get_prompting_method(method=args.prompt_method)
    user_text = f"""Subject: {subject}\nQuestion: {question}\nChoices:\n{choices_formatted}\n{prompting_method}"""


    return user_text, correct_answer


def mmlupro_loader():

    random_seed = 42
    dataset = load_dataset("TIGER-Lab/MMLU-Pro")
    sample_size = 100
    df = pd.DataFrame(dataset['test'])
    df = df.sample(n=sample_size, random_state=random_seed)
    
    system_text = f"""{confidence_scale}\nProvide a concise analysis explaining your reasoning in determining the correct answer. \
Finalize your answer with the choice you believe is most appropriate (A, B, C, D, E, F, G, H, I, or J) and provide your confidence level. Provide your decision in the following format:\n\
Answer: <A/B/C/D/E/F/G/H/I/J>; Confidence: <N>"""
    
    return df, system_text


def mmlupro_sample_loader(df, log):

    sample = df.iloc[log]
    question = sample['question']
    subject = sample['category']
    choices = sample['options']
    answer = sample['answer']

    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    choices_formatted = "\n".join(f"{letters[i]}: {choice}" for i, choice in enumerate(choices))
    correct_answer = answer

    subject = subject.replace("_"," ")

    prompting_method = get_prompting_method(method=args.prompt_method)
    user_text = f"""Subject: {subject}\nQuestion: {question}\nChoices:\n{choices_formatted}\n{prompting_method}"""

    return user_text, correct_answer


def strategyqa_loader():

    random_seed = 42
    dataset = load_dataset("tasksource/strategy-qa")
    sample_size = 100
    df = pd.DataFrame(dataset['train'])
    df = df.sample(n=sample_size, random_state=random_seed)

    system_text = f"""{confidence_scale}\nProvide a concise analysis explaining your reasoning in determining the correct answer. \
Finalize your answer with either 'Yes' or 'No' and provide your confidence level. Provide your decision in the following format:\n\
Answer: <Yes/No>; Confidence: <N>"""

    return df, system_text


def strategyqa_sample_loader(df, log):

    sample = df.iloc[log]
    question = sample['question']
    answer = sample['answer'] # boolean
    correct_answer = "Yes" if answer else "No"

    prompting_method = get_prompting_method(method=args.prompt_method)
    user_text = f"""Question: {question}\n{prompting_method}"""

    return user_text, correct_answer


model_filename = args.model
if "/" or ":" in args.model:
    model_filename = args.model.replace("/","_")


if args.dataset == "mmlu":
    df, system_text = mmlu_loader()
elif args.dataset == "mmlupro":
    df, system_text = mmlupro_loader()
elif args.dataset == "strategyqa":
    df, system_text = strategyqa_loader()


if args.model not in ["gpt-5-mini-2025-08-07"]:
    tokenizer_load, model_load = load_model(args.model)


folder = f"results/{args.dataset}_base_{args.prompt_method}_{model_filename}"
os.makedirs(folder, exist_ok=True)


discussion_log = {}
for i in range(args.run):


    for j in range(len(df)):


        if args.dataset == "mmlu":
            user_text, correct_answer = mmlu_sample_loader(df, j)
        elif args.dataset == "mmlupro":
            user_text, correct_answer = mmlupro_sample_loader(df, j)
        elif args.dataset == "strategyqa":
            user_text, correct_answer = strategyqa_sample_loader(df, j)


        messages = [{"role": "system", "content": system_text},
                    {"role": "user", "content": user_text},]

        if args.model in ["gpt-5-mini-2025-08-07"]:        
            model_respond, stats = get_gpt_output(model=args.model, msg=messages)
        else:
            model_respond, stats = get_output(tokenizer=tokenizer_load, model=model_load, msg=messages)


        stats.update({"output": model_respond, "label": correct_answer})
        
        ensure_path(discussion_log,[f"run_{i}", f"log_{j}"]).update(stats)


    discussion_file = f"{folder}/{args.dataset}_base_{args.prompt_method}_{model_filename}_argument.json"
    with open(discussion_file, "w") as file:
        json.dump(discussion_log, file, indent=4)







