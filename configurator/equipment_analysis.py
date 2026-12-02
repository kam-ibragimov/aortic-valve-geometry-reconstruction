import os
import psutil


def get_free_cpus():
    total_cpus = os.cpu_count() or 1
    used_cpus = psutil.cpu_percent(percpu=True)  # load of each core (%)

    # count "free" cores (load below the threshold)
    free_cpus = sum(1 for usage in used_cpus if usage < 30)

    return max(1, free_cpus)  # at least 1 process

