def stat(tsv_file, sample_rate=16000):
    print(tsv_file)
    with open(tsv_file, 'r') as f:
        lines = f.readlines()
        lens = [int(line.strip().split()[1])/sample_rate for line in lines[1:]]
        print("num of uttrs", len(lens))
        print("avg duration", sum(lens) / len(lens))
        print("med duration", sorted(lens)[len(lens)//2])
        print("max duration", max(lens))
        print("min duration", min(lens))

if __name__ == '__main__':
    tsv_file = '/data/lmeng/workspaces/overlapASR/egs_wav2vec/data/CALLHOME/train_clean.tsv'
    stat(tsv_file)