import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from scipy import stats
import os


train0_path = "/home/njuptsec/model/llama_medical/dataset/output_9001_to_10000.txt"
train1_path = "/home/njuptsec/model/llama_medical/results/infer/input_9001_to_10000.txt"
test0_path = "/home/njuptsec/model/llama_medical/dataset/vali_output_1_to_1000.txt"
test1_path = "/home/njuptsec/model/llama_medical/results/infer/valid/vali_input_1_to_1000.txt"

def check_file_lines(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return len(f.readlines())


def compare_files_pairwise(file0_path, file1_path):

    with open(file0_path, 'r', encoding='utf-8') as f0, \
            open(file1_path, 'r', encoding='utf-8') as f1:
        lines0 = [line.strip() for line in f0.readlines()]
        lines1 = [line.strip() for line in f1.readlines()]

    min_lines = min(len(lines0), len(lines1))
    lines0 = lines0[:min_lines]
    lines1 = lines1[:min_lines]


    model = SentenceTransformer('all-MiniLM-L6-v2')
    all_texts = lines0 + lines1
    embeddings = model.encode(all_texts)


    n = min_lines
    matrix0 = embeddings[:n]
    matrix1 = embeddings[n:]

    similarities = np.array([cosine_similarity([matrix0[i]], [matrix1[i]])[0][0]
                             for i in range(n)])
    return similarities



train = compare_files_pairwise(train0_path, train1_path)
test = compare_files_pairwise(test0_path, test1_path)

alpha = 0.1

statistic, p_value = stats.mannwhitneyu(train, test, alternative='two-sided')
print(f"\nU-Statistic: {statistic}")
print(f"P_value: {p_value:.6e}")

