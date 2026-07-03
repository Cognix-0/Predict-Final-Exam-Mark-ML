import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class EDAVisualizer:
    """Generates premium quality exploratory data analysis charts and saves them to disk.
    
    Adheres to high visual design principles using custom color palettes, grids,
    and typography configuration for publication-ready visual outcomes.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        
        # Configure seaborn style for clean, modern aesthetics
        sns.set_theme(style="whitegrid")
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
        plt.rcParams["figure.dpi"] = 150
        plt.rcParams["axes.grid"] = True
        plt.rcParams["grid.alpha"] = 0.3
        plt.rcParams["axes.edgecolor"] = "#cccccc"
        plt.rcParams["axes.linewidth"] = 0.8
        
        # Harmonious Premium Color Palette
        self.primary_color = "#3b82f6"     # Modern Vibrant Blue (Tailwind Blue 500)
        self.secondary_color = "#10b981"   # Emerald Green (Tailwind Emerald 500)
        self.accent_color = "#8b5cf6"      # Indigo Violet (Tailwind Violet 500)
        self.dark_neutral = "#1f2937"      # Off-black (Tailwind Gray 800)
        self.light_neutral = "#f3f4f6"     # Off-white (Tailwind Gray 100)
        self.heatmap_palette = "coolwarm"

    def plot_numerical_distributions(self, output_path: str):
        """Generates histograms with Kernel Density Estimation (KDE) for numerical columns.
        
        Args:
            output_path (str): File path where the plot image will be saved.
        """
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Exclude Student_ID if it was parsed as numeric, but it's an identifier
        numerical_cols = [c for c in numerical_cols if c != "Student_ID"]
        
        n_features = len(numerical_cols)
        if n_features == 0:
            print("No numerical columns found to plot.")
            return

        fig, axes = plt.subplots(
            nrows=(n_features + 1) // 2, 
            ncols=2, 
            figsize=(14, 4 * ((n_features + 1) // 2)),
            constrained_layout=True
        )
        axes = axes.flatten()

        for idx, col in enumerate(numerical_cols):
            ax = axes[idx]
            
            # Plot histogram and KDE
            sns.histplot(
                data=self.df, 
                x=col, 
                kde=True, 
                ax=ax, 
                color=self.primary_color if idx % 2 == 0 else self.accent_color,
                edgecolor="white",
                linewidth=0.5,
                alpha=0.75
            )
            
            # Enhancing labels and title
            ax.set_title(f"Distribution of {col.replace('_', ' ')}", fontsize=12, fontweight="bold", pad=12, color=self.dark_neutral)
            ax.set_xlabel(col.replace('_', ' '), fontsize=10, color=self.dark_neutral)
            ax.set_ylabel("Count / Density", fontsize=10, color=self.dark_neutral)
            
            # Add mean & median lines
            mean_val = self.df[col].mean()
            median_val = self.df[col].median()
            ax.axvline(mean_val, color="#ef4444", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.1f}")
            ax.axvline(median_val, color="#f59e0b", linestyle="-.", linewidth=1.5, label=f"Median: {median_val:.1f}")
            ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=9)

        # Hide any unused axes
        for idx in range(n_features, len(axes)):
            fig.delaxes(axes[idx])

        fig.suptitle("Feature Distributions (Numerical Columns)", fontsize=16, fontweight="bold", y=1.02, color=self.dark_neutral)
        
        # Save figure
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()
        print(f"Saved numerical distributions plot to: {output_path}")

    def plot_correlation_heatmap(self, output_path: str):
        """Generates a correlation matrix heatmap of numerical columns.
        
        Args:
            output_path (str): File path where the plot image will be saved.
        """
        numerical_df = self.df.select_dtypes(include=[np.number])
        if "Student_ID" in numerical_df.columns:
            numerical_df = numerical_df.drop(columns=["Student_ID"])
            
        corr_matrix = numerical_df.corr()
        
        plt.figure(figsize=(10, 8))
        
        # Create a mask for the upper triangle (optional, but cleaner)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Draw heatmap
        sns.heatmap(
            corr_matrix, 
            annot=True, 
            fmt=".2f", 
            cmap=self.heatmap_palette, 
            mask=mask,
            vmin=-1, 
            vmax=1,
            square=True, 
            linewidths=1.5, 
            cbar_kws={"shrink": 0.8, "label": "Pearson Correlation Coefficient"},
            annot_kws={"size": 10, "weight": "bold"}
        )
        
        plt.title("Correlation Matrix of Numeric Features", fontsize=14, fontweight="bold", pad=20, color=self.dark_neutral)
        plt.xticks(rotation=45, ha="right", fontsize=10)
        plt.yticks(rotation=0, fontsize=10)
        
        # Save figure
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()
        print(f"Saved correlation heatmap to: {output_path}")

    def plot_target_distribution(self, output_path: str, target_col: str = "Final_Exam_Score"):
        """Generates a high-quality visualization focused specifically on the target variable.
        
        Combines a density curve with a box plot to examine variance, outliers, and normality.
        
        Args:
            output_path (str): File path where the plot image will be saved.
            target_col (str): Name of the target column to analyze.
        """
        if target_col not in self.df.columns:
            print(f"Target column '{target_col}' not found in dataframe.")
            return

        fig, (ax_box, ax_hist) = plt.subplots(
            2, 1, 
            figsize=(10, 6), 
            sharex=True, 
            gridspec_kw={"height_ratios": (0.25, 0.75)}
        )
        
        # Plot boxplot at the top
        sns.boxplot(
            data=self.df, 
            x=target_col, 
            ax=ax_box, 
            color=self.secondary_color,
            orient="h",
            width=0.4,
            linewidth=1.2,
            fliersize=5
        )
        ax_box.set(xlabel="") # remove x-label for top boxplot
        ax_box.set_title(f"Target Variable Analysis: {target_col.replace('_', ' ')}", fontsize=14, fontweight="bold", pad=15)
        ax_box.grid(True, alpha=0.3)
        
        # Plot density histogram at the bottom
        sns.histplot(
            data=self.df, 
            x=target_col, 
            kde=True, 
            ax=ax_hist, 
            color=self.secondary_color,
            edgecolor="white",
            linewidth=0.5,
            stat="density",
            alpha=0.7
        )
        
        # Annotate statistical lines on the histogram
        mean_val = self.df[target_col].mean()
        median_val = self.df[target_col].median()
        ax_hist.axvline(mean_val, color="#ef4444", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
        ax_hist.axvline(median_val, color="#8b5cf6", linestyle="-.", linewidth=1.5, label=f"Median: {median_val:.2f}")
        ax_hist.legend(frameon=True, facecolor="white", edgecolor="none")
        ax_hist.grid(True, alpha=0.3)
        
        ax_hist.set_xlabel(target_col.replace('_', ' '), fontsize=11, fontweight="semibold")
        ax_hist.set_ylabel("Probability Density", fontsize=11, fontweight="semibold")
        
        # Remove top/right borders
        sns.despine(ax=ax_box, left=True)
        sns.despine(ax=ax_hist)
        
        # Save figure
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()
        print(f"Saved target distribution analysis plot to: {output_path}")
        
    def generate_all_plots(self, results_dir: str):
        """Helper function to trigger all plots and save them in the results folder."""
        self.plot_numerical_distributions(os.path.join(results_dir, "numerical_distributions.png"))
        self.plot_correlation_heatmap(os.path.join(results_dir, "correlation_heatmap.png"))
        self.plot_target_distribution(os.path.join(results_dir, "target_distribution.png"))
