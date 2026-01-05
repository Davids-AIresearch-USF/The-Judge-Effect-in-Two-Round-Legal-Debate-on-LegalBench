import sys
import os
import argparse
import json
import pandas as pd
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from datasets import load_dataset
from mad_framework import team
from mad_framework.const import confidence_scale



argparser = argparse.ArgumentParser()

argparser.add_argument(
    "--model",
    type=str,
    default="meta-llama/Llama-3.2-1B-Instruct",
    help="Model name. Can be any ollama model.",
)

argparser.add_argument(
    "--run",
    type=int,
    default=1,
    help="Number of tests.",
)

argparser.add_argument(
    "--num_agents",
    type=int,
    default=3,
    help="Number of agents in the debate.",
)

argparser.add_argument(
    "--round",
    type=int,
    default=1,
    help="Number of rounds in discussion.",
)

argparser.add_argument(
    "--prompt_method",
    type=str,
    default="cot",
    help="Prompting method. Can be any of [cot, reflection].",
)

argparser.add_argument(
    "--strategy",
    type=str,
    default="standard",
    help="Can be any of [standard, efficient]",
)

args = argparser.parse_args()
print(args)
assert args.prompt_method in ["cot", "reflection"]
assert args.strategy in ["standard", "efficient"]


model_filename = args.model
if "/" or ":" in args.model:
    model_filename = args.model.replace("/","_")


random_seed = 42
dataset = load_dataset("TIGER-Lab/MMLU-Pro")

sample_size = 100
df = pd.DataFrame(dataset['test'])
df = df.sample(n=sample_size, random_state=random_seed)


def get_prompting_method(method="cot"):
    if method == "cot":
        method_text = "Let's think step by step."
    elif method == "reflection":
        method_text = "Reflect on your reasoning and identify possible errors."
    return method_text


system_text = f"""{confidence_scale}\nEngage critically in an active debate to determine the correct answer. Contribute your reasoning in no more than five sentences. \
Finalize your answer with the choice you believe is most appropriate (A, B, C, D, E, F, G, H, I, or J) and provide your confidence level. Provide your decision in the following format:\n\
Answer: <A/B/C/D/E/F/G/H/I/J>; Confidence: <N>"""


for i in range(args.run):

    folder = f"results/mmlupro_{args.strategy}_{args.prompt_method}_{model_filename}_agents_{args.num_agents}_run_{i}"
    os.makedirs(folder, exist_ok=True)

    for j in range(len(df)):

        sample = df.iloc[j]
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


        # DEFINE AGENTS:
        participants = []
        for k in range(args.num_agents):
            participants.append(
                team.Agent(
                    name=f"Agent {k+1}",
                    persona="",
                    beliefs=[],
                    model=args.model
                )
            )


        # START THE DISCUSSION:
        speaking_pattern = list(range(args.num_agents))
        
        team_instance = team.Team(participants, speaking_pattern, strategy=args.strategy)

        discussion_file = f"{folder}/mmlupro_{args.strategy}_{args.prompt_method}_{model_filename}_agents_{args.num_agents}_run_{i}_discussion_log_{j}.json"
        # Runs the debate
        discussion_log, belief_change_log = team_instance.kickoff(system_text, user_text, rounds=args.round)
        discussion_log['label'] = correct_answer

        with open(discussion_file, "w") as file:
            json.dump(discussion_log, file, indent=4)








