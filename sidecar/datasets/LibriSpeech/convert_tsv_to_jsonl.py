#!/usr/bin/env python3
"""
Convert TSV file to JSONL format for LibriSpeech data.
"""

import json
import os
import re


def extract_speaker_id(filename):
    """Extract speaker ID from filename like 8455-210777-0039.flac"""
    # Extract the first part before the first dash
    basename = os.path.basename(filename)
    speaker_id = basename.split('-')[0]
    return speaker_id


def extract_id_from_path(file_path):
    """Extract ID from path by removing .flac extension"""
    # Remove .flac extension
    return file_path.replace('.flac', '')


def convert_tsv_to_jsonl(input_tsv, output_jsonl, sample_rate=16000):
    """
    Convert TSV file to JSONL format.
    
    Args:
        input_tsv: Path to input TSV file
        output_jsonl: Path to output JSONL file
        sample_rate: Sample rate for duration calculation (default: 16000)
    """
    with open(input_tsv, 'r') as f_in, open(output_jsonl, 'w') as f_out:
        lines = f_in.readlines()
        
        # Skip the header line (first line with path)
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
                
            # Split by tab
            parts = line.split('\t')
            if len(parts) != 2:
                print(f"Warning: Skipping malformed line: {line}")
                continue
                
            file_path, duration_samples = parts
            duration_samples = int(duration_samples)
            
            # Calculate duration in seconds
            duration_seconds = round(duration_samples / sample_rate, 2)
            
            # Extract components
            id_str = extract_id_from_path(file_path)
            speaker_id = extract_speaker_id(file_path)
            
            # Create JSON object
            json_obj = {
                "id": id_str,
                "mixed_wav": file_path,
                "wavs": [file_path],
                "speakers": [speaker_id],
                "delays": [0.0],
                "durations": [duration_seconds]
            }
            
            # Write to output file
            f_out.write(json.dumps(json_obj) + '\n')


if __name__ == "__main__":
    input_file = "dev_clean.tsv"
    output_file = "dev_clean.jsonl"
    
    print(f"Converting {input_file} to {output_file}...")
    convert_tsv_to_jsonl(input_file, output_file)
    print("Conversion completed!")
