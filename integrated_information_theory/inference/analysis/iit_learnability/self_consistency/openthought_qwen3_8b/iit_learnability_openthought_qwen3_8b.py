from integrated_information_theory.inference.analysis.iit_learnability.self_consistency.iit_learnability_self_consistency import iit_learnability_self_consistency
from integrated_information_theory.datasets.math.open_thoughts_dataset import open_thoughts_dataset
from integrated_information_theory.datasets.dataset_config import dataset_config
from integrated_information_theory.logger.inference.iit_learnability.iit_learnability_logger import iit_learnability_logger
from integrated_information_theory.utils import my_utils

class iit_learnability_openthought_qwen3_8b(iit_learnability_self_consistency): 

    def __init__(self, modelname: str, num_sequences: int) -> None:
        super().__init__(modelname, num_sequences)
        

    def get_dataset(self) -> open_thoughts_dataset:
        if self.dataset is None:
            config = dataset_config(self.modelname)
            config.set_max_test_dataset_size(500)
            self.dataset = open_thoughts_dataset(config)
        return self.dataset

    def get_max_new_tokens(self) -> int:
        return 5000

    def create_logger(self, run_number) -> iit_learnability_logger:
        return iit_learnability_logger(log_file_name = f'logs/iit_learnability/openthought_qwen3_8b/run_{run_number}/iit_learnability_openthought_qwen3_8b.csv')


t = iit_learnability_openthought_qwen3_8b(modelname='Qwen/Qwen3-8B', num_sequences=128)
t.run(from_run_number=2, to_run_number=3)


# my_utils.csv_to_parquet(
#     csv_path="logs/iit_learnability/openthought_qwen3_8b/run_2/iit_learnability_openthought_qwen3_8b.csv",
#     embedding_columns=[
#         "IIT_Completion_Embedding_3",
#         "IIT_Completion_Embedding_4",
#         "IIT_Completion_Embedding_5",
#         "Completion_Mean_Representation"
#     ],
#     chunk_size=100,
#     embedding_ndim=2
# )

