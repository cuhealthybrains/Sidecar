import jsonlines
import soundfile as sf
import glob
import numpy as np

def generate_jsonl_from_fairseq_datafile(data_dir):
    splits = ['test', 'dev', 'train']
    
    for split in splits:
        tsv =  data_dir + split + '_clean.tsv'
        if 'Libri3Mix' in data_dir:
            tsv_s = [data_dir + split + '_s' + i +'.tsv' for i in ['1', '2', '3']]
        elif 'Libri2Mix' in data_dir:
            tsv_s = [data_dir + split + '_s' + i +'.tsv' for i in ['1', '2']]
        
        jsonl = data_dir + split + '_clean.jsonl'
        with open(tsv, 'r') as f:
            root = f.readline().strip()
            tsv = f.readlines()
            mixed_wav = [line.strip().split('\t')[0] for line in tsv]
            ids = [idd.split('.wav')[0] for idd in mixed_wav]
            speakers = [[idd.split('/')[-1].split('_')[i].split('-')[0] for i in range(len(tsv_s))] for idd in ids]
            durations = []
            wavs = []
            for s in tsv_s:
                durations_s = []
                with open(s, 'r') as f:
                    f.readline()
                    tsv = f.readlines()
                    wav_files = [line.strip().split('\t')[0] for line in tsv]
                    count = 0
                    for w in wav_files:
                        count += 1 
                        w = root + '/' + w
                        print(count, w)
                        wav, sr = sf.read(w)
                        durations_s.append(len(wav)/float(sr))
                wavs.append(wav_files)
                durations.append(durations_s)
            wavs = np.array(wavs).T.tolist()
            durations = np.array(durations).T.tolist()
            delays = np.zeros_like(durations).tolist()

        with jsonlines.open(jsonl, 'a') as writer:
            for i in range(len(ids)):
                jsonl_dict = {}
                jsonl_dict['id'] = ids[i]
                jsonl_dict['mixed_wav'] = mixed_wav[i]
                jsonl_dict['wavs'] = wavs[i]
                jsonl_dict['speakers'] = speakers[i]
                jsonl_dict['delays'] = delays[i]
                jsonl_dict['durations'] = durations[i]
                writer.write(jsonl_dict)

if __name__ == '__main__':    
    data_dir = '/mnt/users/hccl.local/lmeng/workspaces/overlapASR/egs_wav2vec/data/Libri2Mix_wav16k_max/'
    generate_jsonl_from_fairseq_datafile(data_dir)
