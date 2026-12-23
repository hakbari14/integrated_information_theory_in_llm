
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


class iit_reward_completion_length(object):

    @staticmethod
    def plot_mean_length_iit_reward(models):
        base_dir = 'integrated_information_theory/training/peft/open_thoughts_deepseekr1_qwen_7/logs'

        fig, axes = plt.subplots(
            1, 3,
            figsize=(15, 4),
            sharey=False
        )

        for ax, (model_name, last_training_step, reward_name) in zip(axes, models):

            df = pd.read_csv(
                f'{base_dir}/{model_name}/{model_name}.csv'
            )

            # Check required columns
            required_cols = [
                "Phi_Reward",
                "Completion",
                "Split",
                "Trainer_Global_Step"
            ]

            for col in required_cols:
                if col not in df.columns:
                    raise ValueError(f"Column '{col}' not found in CSV")

            # Filter evaluation data
            df = df[
                (df["Split"] == "eval") &
                (df["Trainer_Global_Step"] == last_training_step)
            ]

            # Drop missing values
            df = df[["Phi_Reward", "Completion"]].dropna().copy()

            # Compute completion length
            df["completion_length"] = df["Completion"].astype(str).apply(len)

            # Compute correlation
            correlation, p_value = pearsonr(
                df["Phi_Reward"],
                df["completion_length"]
            )

            # Scatter plot
            ax.scatter(
                df["completion_length"],
                df["Phi_Reward"],
                alpha=0.6,
                s=12
            )

            ax.set_xlabel("Completion Length")
            ax.set_ylabel("IIT Reward")

            ax.set_title(
                rf"${reward_name}$" + f"\nPearson r = {correlation:.2f}"
            )

            ax.grid(alpha=0.2)

            # Print statistics
            print(f"{model_name}")
            print(f"Pearson correlation: {correlation:.2f}")
            print(f"P-value: {p_value:.6e}")
            print(f"Sample NO: {len(df)}")
            print()

        plt.tight_layout()

        output_path = (
            './integrated_information_theory/training/analysis/'
            'iit_reward_completion_length/all_scatterplots.pdf'
        )

        plt.savefig(
            output_path,
            format='pdf',
            bbox_inches='tight'
        )

        plt.show()
        plt.close()


iit_reward_completion_length.plot_mean_length_iit_reward([
    ('settings_46', 700, r'\mathcal{I}_{\mathrm{int}}'),
    ('settings_64', 500, r'\varphi_s^*'),
    ('settings_65', 1200, r'\Phi')
])
