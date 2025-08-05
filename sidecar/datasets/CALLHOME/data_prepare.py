import jsonlines
import soundfile as sf
import glob

def generate_jsonl_from_rttm(rttm_file, jsonl_file):
    with open(rttm_file, 'r') as f:
        rttm = f.readlines()
        delays = [float(line.strip().split()[3]) for line in rttm]
        durations = [float(line.strip().split()[4]) for line in rttm]
        ids = [line.strip().split()[1] for line in rttm]    # wav name
        mixed_wav = [id.split('.')[0] + '.wav' for id in ids]  # id.wav
        speakers = [line.strip().split()[7] for line in rttm]   
        
        idid = 0
        for i in range(len(rttm)):
            idid_last = idid
            idid = ids[i]
            if idid != idid_last:
                if i != 0:
                    with jsonlines.open(jsonl_file, 'a') as writer:
                        writer.write(jsonl_dict)
                jsonl_dict = {}
                jsonl_dict['id'] = ids[i]
                jsonl_dict['mixed_wav'] = mixed_wav[i]
                jsonl_dict['speakers'] = [speakers[i]]
                jsonl_dict['delays'] = [delays[i]]
                jsonl_dict['durations'] = [durations[i]]
            else:
                jsonl_dict['speakers'].append(speakers[i])
                jsonl_dict['delays'].append(delays[i])
                jsonl_dict['durations'].append(durations[i])
        with jsonlines.open(jsonl_file, 'a') as writer:
            writer.write(jsonl_dict)


def generate_fairseq_datafile_from_jsonl(data_dir, jsonl_file):
    tsv_file = jsonl_file.replace('jsonl', 'tsv')
    wrd_file = jsonl_file.replace('jsonl', 'wrd')
    ltr_file = jsonl_file.replace('jsonl', 'ltr')
    
    with jsonlines.open(jsonl_file, 'r') as reader:   
        with open(tsv_file, 'w') as f:
            with open(wrd_file, 'w') as w:
                with open(ltr_file, 'w') as l:
                    f.write(data_dir + '\n')
                    for obj in reader:
                        wav_file = data_dir + '/' + obj['mixed_wav']
                        wav_len = str(len(sf.read(wav_file)[0]))
                        f.write(obj['mixed_wav']+ '\t' + wav_len + '\n')
                
                        # 没有transcription
                        w.write('\n')
                        l.write('\n')

if __name__ == '__main__':
    # rttm_files = glob.glob('data/lmeng/workspaces/overlapASR/data/CALLHOME/meta/*/*rttm')
    # for rttm_file in rttm_files:
    #     jsonl_file = rttm_file.replace('rttm', 'jsonl')
    #     generate_jsonl_from_rttm(rttm_file, jsonl_file)
    
    data_dir = '/data/lmeng/workspaces/overlapASR/data/CALLHOME/wav16k'
    jsonl_files = glob.glob('./meta/*/*jsonl')
    for jsonl_file in jsonl_files:
        generate_fairseq_datafile_from_jsonl(data_dir, jsonl_file)
