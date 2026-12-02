import os
import matplotlib.pyplot as plt
import numpy as np
from data_preprocessing.text_worker import add_info_logging

def plot_group_comparison(filter_column, metric_name, group_label_map, data_pd, save_dir: str,
                          label_file_name: str=None):
    os.makedirs(save_dir, exist_ok=True)

    if not label_file_name:
        label_file_name = metric_name

    colors = ["lightgray", "skyblue", "lightgreen", "salmon", "orange", "violet", "gold"]

    data = []
    labels = []
    means = []
    stds = []

    for group_id, group_name in group_label_map.items():
        if group_id == "all":
            # Collect all values of the metric from all groups
            values = data_pd[metric_name].dropna().tolist()
        else:
            # Select one group
            values = data_pd[data_pd[filter_column] == group_id][metric_name].dropna().tolist()

        if values:
            data.append(values)
            labels.append(group_name)
            means.append(np.mean(values))
            stds.append(np.std(values))

    if not data:
        add_info_logging(f"No data found for metric {metric_name}. Skipping plot.", "work_logger")
        return  # skip a metric without data

    plt.figure(figsize=(7, 5))
    bplot = plt.boxplot(data, patch_artist=True)

    # Boxplot colours
    for patch, color in zip(bplot['boxes'], colors[:len(data)]):
        patch.set_facecolor(color)

    # Add scatter values
    for i, values in enumerate(data):
        y = values
        x = np.random.normal(loc=i + 1, scale=0.05, size=len(values))  # so that points do not overlap
        plt.scatter(x, y, alpha=0.6, color='black', s=20)

    # Add mean lines and text annotations
    for i, (mean, std) in enumerate(zip(means, stds)):
        plt.plot([i + 0.8, i + 1.2], [mean, mean], color='red', linestyle='--', linewidth=1.5)

    # Add the legend below the plot
    plt.plot([], [], color='red', linestyle='--', linewidth=1.5, label='Mean')
    plt.scatter([], [], color='black', alpha=0.6, s=20, label='Individual cases')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
               fancybox=True, shadow=False, ncol=2, fontsize=8)

    plt.xticks(ticks=np.arange(1, len(labels) + 1), labels=labels)
    plt.ylabel(label_file_name)
    plt.title(f"{label_file_name} — per-group distribution with mean ± std")

    # Increase the bottom margin for the legend
    plt.subplots_adjust(bottom=0.25)

    plt.savefig(os.path.join(save_dir, f"{label_file_name}.png"), dpi=300)
    plt.close()

def plot_table(data, columns, table_path):
    fig, ax = plt.subplots()
    ax.axis("off")  # hide the axes

    # Create the table
    table = ax.table(
        cellText=data,
        colLabels=columns,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.3, 2.3)

    plt.savefig(table_path, dpi=300, bbox_inches="tight")  # save as PNG