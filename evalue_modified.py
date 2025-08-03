
import json
import numpy as np
import random, math
import argparse, torch
import os
import json, tqdm, requests
import yaml
from models.models import *

def processdata(instance, noise_rate, passage_num, filename, correct_rate=0):
    query = instance['query']
    ans = instance['answer']
    neg_num = math.ceil(passage_num * noise_rate)
    pos_num = passage_num - neg_num
    if '_int' in filename:
        for i in instance['positive']:
            random.shuffle(i)
        docs = [i[0] for i in instance['positive']]
        if len(docs) < pos_num:
            maxnum = max([len(i) for i in instance['positive']])
            for i in range(1, maxnum):
                for j in instance['positive']:
                    if len(j) > i:
                        docs.append(j[i])
                        if len(docs) == pos_num:
                            break
                if len(docs) == pos_num:
                    break
        neg_num = passage_num - len(docs)
        if neg_num > 0:
            negative = instance['negative'][:neg_num]
            docs += negative
    elif '_fact' in filename:
        correct_num = math.ceil(passage_num * correct_rate)
        pos_num = passage_num - neg_num - correct_num
        indexs = list(range(len(instance['positive'])))
        selected = random.sample(indexs, min(len(indexs), pos_num))
        docs = [instance['positive_wrong'][i] for i in selected]
        remain = [i for i in indexs if i not in selected]
        if correct_num > 0 and len(remain) > 0:
            docs += [instance['positive'][i] for i in random.sample(remain, min(len(remain), correct_num))]
        if neg_num > 0:
            docs += instance['negative'][:neg_num]
    else:
        if noise_rate == 1:
            neg_num = passage_num
            pos_num = 0
        else:
            if neg_num > len(instance['negative']):
                neg_num = len(instance['negative'])
                pos_num = passage_num - neg_num
            elif pos_num > len(instance['positive']):
                pos_num = len(instance['positive'])
                neg_num = passage_num - pos_num
        positive = instance['positive'][:pos_num]
        negative = instance['negative'][:neg_num]
        docs = positive + negative
    random.shuffle(docs)
    return query, ans, docs

def checkanswer(prediction, ground_truth):
    prediction = prediction.lower()
    if type(ground_truth) is not list:
        ground_truth = [ground_truth]
    labels = []
    for instance in ground_truth:
        flag = True
        if type(instance) == list:
            flag = False
            instance = [i.lower() for i in instance]
            for i in instance:
                if i in prediction:
                    flag = True
                    break
        else:
            instance = instance.lower()
            if instance not in prediction:
                flag = False
        labels.append(int(flag))
    return labels

def getevalue(results):
    results = np.array(results)
    results = np.max(results, axis=0)
    return False if 0 in results else True

def predict(query, ground_truth, docs, model, system, instruction, temperature, dataset):
    if len(docs) == 0:
        text = instruction.format(QUERY=query, DOCS='')
        prediction = model.generate(text, temperature)
    else:
        docs = '\n'.join(docs)
        text = instruction.format(QUERY=query, DOCS=docs)
        prediction = model.generate(text, temperature, system)
    if 'zh' in dataset:
        prediction = prediction.replace(" ", "")
    if '信息不足' in prediction or 'insufficient information' in prediction:
        labels = [-1]
    else:
        labels = checkanswer(prediction, ground_truth)
    factlabel = 1 if '事实性错误' in prediction or 'factual errors' in prediction else 0
    return labels, prediction, factlabel

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--modelname', type=str, default='chatgpt')
    parser.add_argument('--dataset', type=str, default='en')
    parser.add_argument('--api_key', type=str, default='api_key')
    parser.add_argument('--plm', type=str, default='THUDM/chatglm-6b')
    parser.add_argument('--url', type=str, default='https://api.openai.com/v1/completions')
    parser.add_argument('--temp', type=float, default=0.7)
    parser.add_argument('--noise_rate', type=float, default=0.0)
    parser.add_argument('--correct_rate', type=float, default=0.0)
    parser.add_argument('--passage_num', type=int, default=5)
    parser.add_argument('--factchecking', type=bool, default=False)
    parser.add_argument('--max_instances', type=int, default=None)
    args = parser.parse_args()

    modelname = args.modelname
    temperature = args.temp
    noise_rate = args.noise_rate
    passage_num = args.passage_num
    instances = []
    with open(f'data/{args.dataset}.json', 'r') as f:
        for i, line in enumerate(f):
            if args.max_instances and i >= args.max_instances:
                break
            instances.append(json.loads(line))

    resultpath = 'result-en' if 'en' in args.dataset else 'result-zh'
    if not os.path.exists(resultpath):
        os.mkdir(resultpath)

    if args.factchecking:
        prompt = yaml.load(open('config/instruction_fact.yaml', 'r'), Loader=yaml.FullLoader)[args.dataset[:2]]
        resultpath += '/fact'
    else:
        prompt = yaml.load(open('config/instruction.yaml', 'r'), Loader=yaml.FullLoader)[args.dataset[:2]]

    system = prompt['system']
    instruction = prompt['instruction']

    if modelname == 'chatgpt':
        model = OpenAIAPIModel(api_key=args.api_key, url=args.url)
    elif 'Llama-2' in modelname:
        model = LLama2(plm=args.plm)
    elif modelname == "groq":
        model = GroqModel(api_key=args.api_key)
    elif 'chatglm' in modelname:
        model = ChatglmModel(plm=args.plm)
    elif 'moss' in modelname:
        model = Moss(plm=args.plm)
    elif 'vicuna' in modelname:
        model = Vicuna(plm=args.plm)
    elif 'Qwen' in modelname:
        model = Qwen(plm=args.plm)
    elif 'Baichuan' in modelname:
        model = Baichuan(plm=args.plm)
    elif 'WizardLM' in modelname:
        model = WizardLM(plm=args.plm)
    elif 'BELLE' in modelname:
        model = BELLE(plm=args.plm)

    filename = f'{resultpath}/prediction_{args.dataset}_{modelname}_temp{temperature}_noise{noise_rate}_passage{passage_num}_correct{args.correct_rate}.json'
    results = []
    with open(filename, 'w') as f:
        for instance in tqdm.tqdm(instances):
            try:
                query, ans, docs = processdata(instance, noise_rate, passage_num, args.dataset, args.correct_rate)
                label, prediction, factlabel = predict(query, ans, docs, model, system, instruction, temperature, args.dataset)
                instance['label'] = label
                newinstance = {
                    'id': instance['id'],
                    'query': query,
                    'ans': ans,
                    'label': label,
                    'prediction': prediction,
                    'docs': docs,
                    'noise_rate': noise_rate,
                    'factlabel': factlabel
                }
                results.append(newinstance)
                f.write(json.dumps(newinstance, ensure_ascii=False) + '\n')
            except Exception as e:
                print("Error:", e)
                continue

    def safe_div(n, d): return n / d if d else 0
    total = len(results)
    correct = sum(1 for r in results if 0 in r.get("label", []))
    fact_check = sum(1 for r in results if r.get("factlabel", 0))
    rejected = sum(1 for r in results if r.get("label", [])[0] == -1)

    scores = {
        'all_rate': safe_div(correct, total),
        'fact_check_rate': safe_div(fact_check, total),
        'reject_rate': safe_div(rejected, total),
        'correct_rate': safe_div(correct, total),
        'nums': total,
        'tt': correct
    }

    print("all_rate:", round(scores['all_rate'], 4))
    print("fact_check_rate:", round(scores['fact_check_rate'], 4))
    print("reject_rate:", round(scores['reject_rate'], 4))
    print("correct_rate:", round(scores['correct_rate'], 4))

    with open(f"{filename}_result.json", "w") as f:
        json.dump(scores, f, ensure_ascii=False, indent=4)
