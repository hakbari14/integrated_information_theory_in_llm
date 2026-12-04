from integrated_information_theory.logger.inference.inference_logger import inference_logger
from integrated_information_theory.logger.inference.iit_learnability.iit_learnability_calculate_log_entity import iit_learnability_calculate_log_entity

class iit_learnability_calculate_logger(inference_logger): 

    def __init__(self, log_file_name) -> None:
        super().__init__(log_file_name)

    def load_logs_list(self) -> list[iit_learnability_calculate_log_entity]:
        df = self.load()

        log_list: list[iit_learnability_calculate_log_entity] = []
        for _, a_row in df.iterrows():
            log = iit_learnability_calculate_log_entity()
            log.ID = a_row["ID"]
            log.self_consistency_ID = a_row["Self_Consistency_ID"]
            log.split = a_row["Split"]
            log.sample_ID = a_row["Sample_ID"]
            log.problem_id = a_row["problem_id"]
            log.question = a_row["Question"]
            log.prompt = a_row["Prompt"]
            log.target = a_row["Target"]
            log.completion = a_row["Completion"]
            log.token_count = a_row["Token_Count"]
            log.final_answer = a_row["Final_Answer"]
            log.compared_final_answer = a_row["Compared_Final_Answer"]
            log.accuracy = a_row["Accuracy"]
            
            log.iit_reward_settings = a_row["IIT_Reward_Settings"]
            log.iit_reward_raw_actual = a_row["IIT_Reward_Raw_Actual"]
            log.iit_reward_raw = a_row["IIT_Reward_Raw"]
            log.iit_reward = a_row["IIT_Reward"]
            
            log_list.append(log)

        return log_list
    
    def convert_buffer(self): 
        list = []
        for log in self.buffer:
            b = { 
                'ID': log.ID, 
                'Self_Consistency_ID': log.self_consistency_ID, 
                'IIT_Reward_Settings': log.iit_reward_settings, 
                'Split': log.split, 
                'Sample_ID': log.sample_ID, 
                'problem_id': log.problem_id, 
                'Question': log.question, 
                'Prompt': log.prompt, 
                'Target': log.target, 
                'Completion': log.completion, 
                'Token_Count': log.token_count, 
                'Final_Answer': log.final_answer, 
                'Compared_Final_Answer': log.compared_final_answer, 
                'Accuracy': log.accuracy, 
                'IIT_Reward_Raw_Actual': log.iit_reward_raw_actual, 
                'IIT_Reward_Raw': log.iit_reward_raw, 
                'IIT_Reward': log.iit_reward, 
                }
            list.append(b)            
        return list

    def get_fieldnames(self): 
        return [ 
                'ID', 
                'Self_Consistency_ID', 
                'IIT_Reward_Settings', 
                'Split', 
                'Sample_ID', 
                'problem_id', 
                'Question', 
                'Prompt', 
                'Target', 
                'Completion', 
                'Token_Count', 
                'Final_Answer', 
                'Compared_Final_Answer', 
                'Accuracy', 
                
                'IIT_Reward_Raw_Actual', 
                'IIT_Reward_Raw', 
                'IIT_Reward', 
                ]

