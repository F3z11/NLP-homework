import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

os.system("git clone https://github.com/elenipapadopulos/NLP_LAB3_Datasets.git data")

# Import the dataframe with sentences
df = pd.read_csv("data/typo_dataset1.csv")

# Import GPT-2
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Add BOS token to the dictionary
bos_token = "<s>"
tokenizer.add_tokens([bos_token])
tokenizer.bos_token = bos_token
model.resize_token_embeddings(len(tokenizer))

def get_token_logprobs(sentence):

    ## tokenize the sentence, compute the output and retrieve logits
    indices = tokenizer.encode(sentence, return_tensors='pt')
    input_ids = indices.squeeze()

    ## compute logits and squeeze
    with torch.no_grad():
      logits = model(indices).logits.squeeze()[:-1]
      

    ## compute log-probabilities
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    ## remove BOS from input ids
    input_ids = input_ids[1:]

    ## retrieve the probabilities of the tokens
    log_probs = log_probs[range(len(input_ids)), input_ids]

    ## convert input ids to tokens to obtain a list of tokens
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())

    return tokens, log_probs.tolist()

def get_cumulative_token_logprobs(sentence):

    tokens, token_logprobs = get_token_logprobs(sentence)

    cumulative_logprobs = [(tokens[i], sum(token_logprobs[:i+1])) for i in range(len(tokens))]

    return cumulative_logprobs

def detect_typos(sentence, threshold=5):

    word_logprobs = get_cumulative_token_logprobs(sentence)

    label = 1
    for i in range(1,len(word_logprobs)):
      if abs(word_logprobs[i][1] - word_logprobs[i-1][1])>threshold:
        return 0

    return label

correct = 0

for i, row in df.iterrows():
  sentence, label = row[1], row[2]
  pred = detect_typos(sentence, threshold=11)

  if label == pred:
    correct += 1

print(f"Accuracy: {correct/len(df)}")