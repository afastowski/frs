import json
import argparse
import math

"""
Get accuracies for Tables 1-3. 
"""

parser = argparse.ArgumentParser(description="Evaluating temperature scaling results.")
parser.add_argument("-m", "--model", type=str, default="llama-3b", help="LLM to query.")
parser.add_argument("-d", "--dataset", type=str, default="triviaqa", help="Dataset to evaluate: triviaqa, hotpotqa, nq.")
parser.add_argument("-t", "--temp", type=float, default=-1)
args = parser.parse_args()


def calculate_average_accuracy():
    with open(f"model_answers/{args.dataset}/{args.model}/temp_{args.temp}.json", "r") as f:
        data = json.load(f)

    accuracies = [sample["acc"] for sample in data]

    avg_accuracy = sum(accuracies) / len(accuracies)
    
    std_dev = math.sqrt(sum((x - avg_accuracy) ** 2 for x in accuracies) / len(accuracies))
    standard_error = std_dev / math.sqrt(len(accuracies))

    return avg_accuracy, standard_error

avg_acc, std_err = calculate_average_accuracy()
print(f"${avg_acc:.3f}^{{\pm{{{std_err:.3f}}}}}$")