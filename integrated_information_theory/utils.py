from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
import pandas as pd
import torch.nn.functional as F
import glob
import numpy as np
import math
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from pathlib import Path
import ast
import os

class my_utils(object):
    
    @staticmethod
    def has_add_bos_token(tokenizer):
        if tokenizer is None: 
            return False
        
        if hasattr(tokenizer, 'init_kwargs'):
            return tokenizer.init_kwargs.get('add_bos_token', 'Not found')
        
        return False

    @staticmethod
    def calculate_entropy(logits):
        entropies = []
        for step_logits in logits:
                probs = F.softmax(step_logits, dim=-1)
                entropy = -(probs * torch.log(probs + 1e-12)).sum()
                entropies.append(entropy.item())

        return sum(entropies) / len(entropies)

    @staticmethod
    def calculate_perplexity(loss):
        if loss is None:
            return None

        if isinstance(loss, torch.Tensor):
            return torch.exp(loss).item()

        return math.exp(float(loss))

    @staticmethod
    def tensor_tostring(value):
        if value is None:
            return None
        return str(value.item() if hasattr(value, "item") else value)

    @staticmethod
    def embedding_tostring(value):
        if value is None: 
            return None
        
        return value.shape

    @staticmethod
    def convert_model_into_hugginfacces(base_model_path, peft_model_path):
        base = AutoModelForCausalLM.from_pretrained(base_model_path)
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)

        model = PeftModel.from_pretrained(base, peft_model_path)
        model = model.merge_and_unload()

        # save final model
        peft_model_path_hf = peft_model_path + '-HF'
        model.save_pretrained(peft_model_path_hf)
        tokenizer.save_pretrained(peft_model_path_hf)

    @staticmethod
    def convert_parquet_to_csv(file_full_path):
        df = pd.read_parquet(file_full_path)
        csv_file_full_path = file_full_path.replace('parquet', 'csv')
        df.to_csv(csv_file_full_path, index=False)
        print(f"Conversion completed successfully! : {csv_file_full_path}")        

    @staticmethod
    def split_csv_file(file_full_path: str, num_parts: int) -> None: 
        df = pd.read_csv(file_full_path)
        indices = np.array_split(df.index, num_parts)
        for i, idx in enumerate(indices, start=1):
            chunk = df.loc[idx]
            output_file = file_full_path.replace(".csv", f"_part_{i}.csv")
            chunk.to_csv(output_file, index=False)

    @staticmethod
    def merge_csv_files(directory_full_path: str, file_name: str) -> None: 
        files = sorted(glob.glob(f"{directory_full_path}/*_part_*.csv"))

        if not files:
            print("files not found")
            exit()

        df_list = [pd.read_csv(file) for file in files]
        merged_df = pd.concat(df_list, ignore_index=True)
        merged_df.to_csv(f'{directory_full_path}/{file_name}', index=False)

    @staticmethod
    def csv_to_parquet(csv_path: str, embedding_columns: list[str], chunk_size: int = 1000, embedding_ndim: int = 2) -> None:
        writer = None
        parquet_path = str(Path(csv_path).with_suffix(".parquet"))

        total_size = os.path.getsize(csv_path)
        embedding_type = pa.float32()

        for _ in range(embedding_ndim):
            embedding_type = pa.list_(embedding_type)

        try:
            with open(csv_path, "rb") as file:
                chunks = pd.read_csv(file, chunksize=chunk_size, dtype=str, keep_default_na=False)

                with tqdm(total=total_size, desc="Converting CSV to Parquet", unit="B", unit_scale=True, unit_divisor=1024, dynamic_ncols=True) as progress_bar:
                    processed_rows = 0
                    for chunk in chunks:
                        if writer is None:
                            missing_columns = (set(embedding_columns) - set(chunk.columns))

                            if missing_columns:
                                raise ValueError(
                                    f"Embedding columns not found: "
                                    f"{missing_columns}"
                                )

                            schema = pa.schema([
                                pa.field(
                                    column,
                                    embedding_type
                                    if column in embedding_columns
                                    else pa.string()
                                )
                                for column in chunk.columns
                            ])

                            writer = pq.ParquetWriter(parquet_path, schema, compression="snappy")

                        # Convert embedding strings to numerical arrays
                        for column in embedding_columns:
                            chunk[column] = chunk[column].apply(lambda x: ast.literal_eval(x)if x.strip() else None)

                        table = pa.Table.from_pandas(chunk, schema=writer.schema, preserve_index=False)
                        writer.write_table(table)

                        # Update progress
                        processed_rows += len(chunk)
                        progress_bar.update(file.tell() - progress_bar.n)
                        progress_bar.set_postfix(rows=processed_rows)

        finally:
            if writer is not None:
                writer.close()

